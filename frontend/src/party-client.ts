/** Watch-party anime + WebRTC signaling client (backend /api/v2). */
export interface PartyState { id: string; name: string; members: string[]; playing: boolean; position_s: number; chat: { user: string; text: string }[] }
async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}
export const party = {
  create: (name: string, user: string) => post<PartyState>("/api/v2/party/create", { name, user }),
  join: (id: string, user: string) => post<PartyState>("/api/v2/party/join", { id, user }),
  chat: (id: string, user: string, text: string) => post<PartyState>("/api/v2/party/chat", { id, user, text }),
  control: (id: string, action: "play" | "pause" | "seek", position_s = 0) =>
    post<PartyState>("/api/v2/party/control", { id, action, position_s }),
  state: async (id: string): Promise<PartyState> => {
    const r = await fetch(`/api/v2/party/${encodeURIComponent(id)}`);
    if (!r.ok) throw new Error(`party state: HTTP ${r.status}`);
    return r.json() as Promise<PartyState>;
  },
};
/** Minimal WebRTC peer: data channel for party sync, optional mic track. */
export class PartyPeer {
  private pc: RTCPeerConnection;
  private channel: RTCDataChannel | null = null;
  onMessage: ((data: string) => void) | null = null;
  constructor() {
    this.pc = new RTCPeerConnection({ iceServers: [{ urls: "stun:stun.l.google.com:19302" }] });
    this.pc.ondatachannel = (e) => this.bind(e.channel);
  }
  private bind(ch: RTCDataChannel): void {
    this.channel = ch;
    ch.onmessage = (e) => this.onMessage?.(String(e.data));
  }
  async offer(): Promise<string> {
    this.bind(this.pc.createDataChannel("vtool-party"));
    await this.pc.setLocalDescription(await this.pc.createOffer());
    return JSON.stringify(this.pc.localDescription);
  }
  async answer(remote: string): Promise<string> {
    await this.pc.setRemoteDescription(JSON.parse(remote) as RTCSessionDescriptionInit);
    await this.pc.setLocalDescription(await this.pc.createAnswer());
    return JSON.stringify(this.pc.localDescription);
  }
  async accept(remote: string): Promise<void> {
    await this.pc.setRemoteDescription(JSON.parse(remote) as RTCSessionDescriptionInit);
  }
  send(data: string): void { if (this.channel?.readyState === "open") this.channel.send(data); }
  close(): void { this.channel?.close(); this.pc.close(); }
}
