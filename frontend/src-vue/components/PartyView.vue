<script setup lang="ts">
import { onBeforeUnmount, ref } from "vue";
import Peer, { type DataConnection, type MediaConnection } from "peerjs";
import { api2 } from "../api";

const emit = defineEmits<{ (e: "toast", text: string): void }>();
const nickname = ref(localStorage.getItem("vtool-nick") || "Francy");
const title = ref("VTool Party");
const joinCode = ref("");
const code = ref("");
const role = ref<"" | "host" | "guest">("");
const status = ref("Nessun party attivo. Crea un codice o entra con quello dell'host.");
const members = ref<string[]>([]);
const chatLog = ref<{ nickname: string; text: string }[]>([]);
const chatText = ref("");
const voiceOn = ref(false);
const muted = ref(false);
const lanHost = ref("");
let peer: Peer | null = null;
let connections: DataConnection[] = [];
let calls: MediaConnection[] = [];
let localStream: MediaStream | null = null;
let pollTimer: number | undefined;

function peerOptions() {
  return lanHost.value
    ? { host: lanHost.value, port: 9000, path: "/", secure: false,
        // LAN: host candidates locali, niente STUN esterno richiesto
        config: { iceServers: [] as RTCIceServer[] } }
    : { host: "0.peerjs.com", port: 443, path: "/", secure: true,
        config: { iceServers: [{ urls: "stun:stun.l.google.com:19302" },
                               { urls: "stun:global.stun.twilio.com:3478" }] } };
}

function broadcast(payload: Record<string, unknown>) {
  connections.forEach(c => { if (c.open) c.send(payload); });
}
function handleData(data: unknown) {
  const msg = data as { type?: string; nickname?: string; text?: string;
                        members?: string[] };
  if (msg.type === "chat" && msg.text) {
    chatLog.value.push({ nickname: msg.nickname || "peer", text: msg.text });
    if (role.value === "host") broadcast(msg);  // host relay mesh
  }
  if (msg.type === "members" && msg.members) members.value = msg.members;
  if (msg.type === "hello" && msg.nickname) {
    if (!members.value.includes(msg.nickname))
      members.value.push(msg.nickname);
    if (role.value === "host")
      broadcast({ type: "members", members: members.value });
  }
}
function bindConnection(conn: DataConnection) {
  connections.push(conn);
  conn.on("data", handleData);
  conn.on("open", () => {
    conn.send({ type: "hello", nickname: nickname.value });
    status.value = `Connesso P2P (${connections.length} collegamenti).`;
  });
  conn.peerConnection?.addEventListener("iceconnectionstatechange", () => {
    const state = conn.peerConnection?.iceConnectionState;
    if (state === "failed" || state === "disconnected")
      status.value = `P2P ${state}: rete/UDP bloccati? Chat relay backend ` +
        "attiva; prova PeerServer LAN o altra rete.";
    else if (state === "checking")
      status.value = "P2P: negoziazione ICE in corso…";
  });
  conn.on("close", () => {
    connections = connections.filter(c => c !== conn);
  });
  conn.on("error", e => emit("toast", `Connessione peer: ${e.message}`));
}
function bindCall(call: MediaConnection) {
  calls.push(call);
  call.on("stream", stream => {
    const audio = document.createElement("audio");
    audio.autoplay = true; audio.srcObject = stream;
    document.body.appendChild(audio);
    emit("toast", "Voce peer connessa 🎙");
  });
}

async function startVoice() {
  try {
    localStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true,
               autoGainControl: true } });
    voiceOn.value = true;
    emit("toast", "Microfono attivo: chiamo i peer connessi.");
    connections.forEach(conn => {
      if (peer && localStream) bindCall(peer.call(conn.peer, localStream));
    });
  } catch (e) {
    emit("toast", `Microfono non disponibile: ${(e as Error).message}`);
  }
}
function toggleMute() {
  muted.value = !muted.value;
  localStream?.getAudioTracks().forEach(t => { t.enabled = !muted.value; });
}

async function createParty() {
  localStorage.setItem("vtool-nick", nickname.value);
  try {
    const room = await api2.partyCreate(nickname.value, title.value);
    code.value = room.code; role.value = "host";
    members.value = [nickname.value];
    status.value = `Party creato! Condividi il codice ${room.code} — ` +
      "gli altri entrano senza account, niente Docker.";
    peer = new Peer(room.signaling.host_peer_id, peerOptions());
    peer.on("connection", bindConnection);
    peer.on("call", call => {
      if (localStream) call.answer(localStream);
      bindCall(call);
    });
    peer.on("error", e => {
      status.value = `Signaling PeerJS: ${e.message}. Fallback: chat ` +
        "relay backend attiva, oppure PeerServer LAN (npx peerjs --port 9000).";
    });
    startPolling();
  } catch (e) { emit("toast", `Crea party fallito: ${(e as Error).message}`); }
}

async function joinParty() {
  localStorage.setItem("vtool-nick", nickname.value);
  try {
    const room = await api2.partyJoin(joinCode.value, nickname.value);
    if (!room.ok) { emit("toast", room.error || "Codice non valido"); return; }
    code.value = room.code; role.value = "guest";
    members.value = room.members.map((m: { nickname: string }) => m.nickname);
    chatLog.value = room.chat || [];
    status.value = `Entrato nel party ${room.code} di ${room.host}. ` +
      "Connessione P2P all'host in corso…";
    peer = new Peer(room.you.peer_id, peerOptions());
    peer.on("open", () => {
      const conn = peer!.connect(room.signaling.host_peer_id,
                                 { reliable: true });
      bindConnection(conn);
      conn.on("open", () => {
        if (localStream) bindCall(peer!.call(
          room.signaling.host_peer_id, localStream));
      });
    });
    peer.on("call", call => {
      if (localStream) call.answer(localStream);
      bindCall(call);
    });
    peer.on("error", e => {
      status.value = `P2P: ${e.message}. Chat relay backend comunque attiva.`;
    });
    startPolling();
  } catch (e) { emit("toast", `Entra party fallito: ${(e as Error).message}`); }
}

function startPolling() {
  window.clearInterval(pollTimer);
  pollTimer = window.setInterval(async () => {
    if (!code.value) return;
    const state = await api2.partyState(code.value).catch(() => null);
    if (state?.ok) {
      members.value = state.members.map(
        (m: { nickname: string }) => m.nickname);
      if (state.chat?.length > chatLog.value.length)
        chatLog.value = state.chat;
    }
  }, 4000);
}

async function sendChat() {
  const text = chatText.value.trim();
  if (!text || !code.value) return;
  chatText.value = "";
  chatLog.value.push({ nickname: nickname.value, text });
  broadcast({ type: "chat", nickname: nickname.value, text });
  await api2.partyChat(code.value, nickname.value, text).catch(() => {});
}
function copyCode() {
  navigator.clipboard?.writeText(code.value);
  emit("toast", `Codice ${code.value} copiato: mandalo ai tuoi amici.`);
}
onBeforeUnmount(() => {
  window.clearInterval(pollTimer);
  localStream?.getTracks().forEach(t => t.stop());
  peer?.destroy();
});
</script>

<template>
  <section class="panel party-shell">
    <h2>🎉 Watch Party WebRTC</h2>
    <p class="muted">L'host crea un codice, gli altri entrano col codice:
      chat + voce tipo Discord, peer-to-peer via PeerJS pubblico.
      Niente Docker, niente porte da aprire. Fallback LAN/relay incluso.</p>
    <label class="lan-field">PeerServer LAN (opzionale: IP del PC host,
      vuoto = signaling pubblico PeerJS)
      <input v-model="lanHost" placeholder="es. 192.168.1.20 — poi npx peerjs --port 9000 sull'host" /></label>
    <div class="party-grid">
      <div class="party-box">
        <h3>Crea party (host)</h3>
        <label>Nickname<input v-model="nickname" /></label>
        <label>Titolo<input v-model="title" /></label>
        <button class="cta" @click="createParty">Crea codice party</button>
      </div>
      <div class="party-box">
        <h3>Entra con codice</h3>
        <label>Codice (es. K7QX-42MD)
          <input v-model="joinCode" placeholder="XXXX-XXXX"
                 style="text-transform:uppercase" /></label>
        <button class="cta" @click="joinParty">Entra nel party</button>
      </div>
    </div>

    <div v-if="code" class="party-live">
      <div class="party-code">
        <span>Codice party</span><strong>{{ code }}</strong>
        <button class="ghost" @click="copyCode">📋 Copia</button>
        <span class="badge ai">{{ role }}</span>
      </div>
      <p class="muted">{{ status }}</p>
      <div class="party-cols">
        <div>
          <h3>👥 Membri ({{ members.length }})</h3>
          <ul class="members"><li v-for="m in members" :key="m">
            <i></i>{{ m }}</li></ul>
          <div class="voice-row">
            <button class="cta" v-if="!voiceOn" @click="startVoice">
              🎙 Attiva voce</button>
            <button class="ghost" v-else @click="toggleMute">
              {{ muted ? "🔇 Riattiva microfono" : "🎙 Muta" }}</button>
          </div>
          <p class="muted">Audio P2P WebRTC con echo-cancellation e
            noise-suppression. Se il signaling cloud cade: chat relay
            backend + PeerServer LAN <code>npx peerjs --port 9000</code>.</p>
        </div>
        <div>
          <h3>💬 Chat party</h3>
          <div class="party-chat">
            <p v-for="(m, i) in chatLog" :key="i">
              <strong>{{ m.nickname }}:</strong> {{ m.text }}</p>
            <p v-if="!chatLog.length" class="muted">
              Ancora nessun messaggio: saluta tu per primo 👋</p>
          </div>
          <form class="party-send" @submit.prevent="sendChat">
            <input v-model="chatText" placeholder="Messaggio al party…" />
            <button class="cta">Invia</button>
          </form>
        </div>
      </div>
    </div>
    <p v-else class="muted">{{ status }}</p>
  </section>
</template>
