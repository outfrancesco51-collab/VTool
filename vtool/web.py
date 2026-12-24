"""Interfaccia web locale di VTool (solo stdlib, zero dipendenze).

UI moderna bianco e nero editoriale: griglia monocromatica, ricerca
con suggerimenti e cronologia, filtri piattaforma/durata, ordinamento,
card con thumbnail, badge AI score / bonus RL / detection YOLOv5,
download e feedback che alimentano l'agente RL, pannello statistiche
dell'agente. Server su 127.0.0.1, pensato per uso locale.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .core import search, rank, download, record_feedback, VideoResult
from .rl import (ContextualBandit, list_profiles, create_profile,
                 set_active_profile, get_active_profile)
from .settings import load_settings, update_settings

PAGE = r"""<!DOCTYPE html>
<html lang="it"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VTool — ricerca video intelligente</title>
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<style>
:root{
 --bg:#0a0a0a;--fg:#fafafa;--mut:#a3a3a3;--line:rgba(255,255,255,.16);
 --glass:rgba(255,255,255,.045);--glass2:rgba(255,255,255,.09);
 --acc1:#fafafa;--acc2:#d4d4d4;--acc3:#737373;--ok:#fafafa;--bad:#a3a3a3;
 --radius:16px;--shadow:0 18px 50px rgba(0,0,0,.65)}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);min-height:100vh;
 font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
 overflow-x:hidden}
.aurora{position:fixed;inset:0;z-index:-1;opacity:.5;
 background:radial-gradient(60% 45% at 50% 0%,rgba(255,255,255,.14),transparent 70%),
 repeating-linear-gradient(0deg,transparent 0 47px,rgba(255,255,255,.035) 47px 48px),
 repeating-linear-gradient(90deg,transparent 0 47px,rgba(255,255,255,.035) 47px 48px)}
@keyframes drift{from{transform:translate(-2%,-1%) rotate(0deg)}
 to{transform:translate(2%,2%) rotate(6deg)}}
header{padding:3.2rem 1.2rem .6rem;text-align:center}
.logo{font-size:clamp(2.6rem,7vw,4.2rem);font-weight:900;letter-spacing:.02em;
 margin:0;color:#fff;letter-spacing:-.04em}
.sub{color:var(--mut);max-width:680px;margin:.7rem auto 0;line-height:1.55}
.pills{display:flex;gap:.5rem;justify-content:center;flex-wrap:wrap;margin-top:1rem}
.pill{font-size:.78rem;color:var(--mut);border:1px solid var(--line);
 background:var(--glass);backdrop-filter:blur(12px);padding:.32rem .8rem;
 border-radius:999px}
.searchwrap{max-width:820px;margin:1.8rem auto 0;padding:0 1rem}
.bar{display:flex;gap:.6rem;background:var(--glass);border:1px solid var(--line);
 border-radius:999px;padding:.45rem;backdrop-filter:blur(18px);
 box-shadow:var(--shadow);transition:border-color .2s,box-shadow .2s}
.bar:focus-within{border-color:var(--acc2);
 box-shadow:0 0 0 3px rgba(255,255,255,.25),var(--shadow)}
.bar input{flex:1;background:transparent;border:0;outline:none;color:var(--fg);
 font-size:1.08rem;padding:.6rem 1rem;min-width:0}
.bar input::placeholder{color:var(--mut)}
.btn{border:0;cursor:pointer;font-weight:800;border-radius:999px;
 padding:.85rem 1.7rem;color:#fff;font-size:1rem;
 background:linear-gradient(92deg,var(--acc1),var(--acc2));
 transition:transform .15s,filter .15s}
.btn:hover{transform:translateY(-1px);filter:brightness(1.12)}
.btn:active{transform:translateY(0)}
.chips{display:flex;gap:.45rem;flex-wrap:wrap;justify-content:center;
 margin-top:.9rem}
.chip{cursor:pointer;font-size:.82rem;color:var(--fg);background:var(--glass);
 border:1px solid var(--line);border-radius:999px;padding:.35rem .85rem;
 transition:background .15s,transform .15s}
.chip:hover{background:var(--glass2);transform:translateY(-1px)}
.controls{max-width:1180px;margin:1.4rem auto 0;padding:0 1rem;display:none;
 gap:.6rem;flex-wrap:wrap;align-items:center;justify-content:center}
.controls.on{display:flex}
.controls label{color:var(--mut);font-size:.85rem}
select{background:var(--glass);color:var(--fg);border:1px solid var(--line);
 border-radius:999px;padding:.5rem .9rem;backdrop-filter:blur(12px);outline:none}
select option{background:#171717}
main{max-width:1180px;margin:0 auto;padding:0 1rem 3rem}
#status{color:var(--mut);text-align:center;min-height:1.5em;margin:1.2rem 0 0}
.spinner{width:44px;height:44px;margin:2.2rem auto;border-radius:50%;
 border:4px solid var(--line);border-top-color:var(--acc2);
 animation:spin .8s linear infinite;display:none}
.spinner.on{display:block}@keyframes spin{to{transform:rotate(360deg)}}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(272px,1fr));
 gap:1.1rem;margin-top:1.2rem}
.card{background:var(--glass);border:1px solid var(--line);
 border-radius:var(--radius);overflow:hidden;backdrop-filter:blur(16px);
 box-shadow:var(--shadow);animation:rise .45s ease both;
 transition:transform .2s,border-color .2s}
.card:hover{transform:translateY(-4px);border-color:rgba(255,255,255,.28)}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1}}
.thumb{position:relative;aspect-ratio:16/9;background:#000}
.thumb img{width:100%;height:100%;object-fit:cover;display:block}
.dur{position:absolute;right:.55rem;bottom:.55rem;background:rgba(0,0,0,.78);
 padding:.12rem .5rem;border-radius:.45rem;font-size:.78rem;font-weight:700}
.rank{position:absolute;left:.55rem;top:.55rem;width:2rem;height:2rem;
 display:grid;place-items:center;border-radius:50%;font-weight:900;
 background:#fafafa;color:#000}
.body{padding:1rem}
.title{font-weight:700;line-height:1.38;min-height:2.75em;
 display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;
 overflow:hidden}
.meta{color:var(--mut);font-size:.85rem;margin:.5rem 0 .7rem;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.badges{display:flex;gap:.4rem;flex-wrap:wrap}
.badge{font-size:.74rem;font-weight:700;border-radius:999px;
 padding:.22rem .6rem;border:1px solid var(--line);color:var(--mut)}
.badge.ai{color:#000;border:0;background:#fafafa}
.badge.rl{color:var(--ok);border-color:rgba(255,255,255,.35)}
.badge.rl.neg{color:var(--bad);border-color:rgba(255,255,255,.35)}
.badge.yolo{color:var(--acc2);border-color:rgba(255,255,255,.25)}
.row{display:flex;gap:.5rem;margin-top:.9rem}
.ghost{flex:1;cursor:pointer;background:var(--glass2);color:var(--fg);
 border:1px solid var(--line);border-radius:999px;padding:.6rem .5rem;
 font-weight:700;transition:background .15s,transform .15s}
.ghost:hover{background:rgba(255,255,255,.18);transform:translateY(-1px)}
.ghost.dl{background:#fafafa;border:0;color:#000}
.ghost.small{flex:0 0 auto;padding:.6rem .85rem}
.panel{max-width:820px;margin:2.4rem auto 0;padding:1.2rem 1.4rem;
 background:var(--glass);border:1px solid var(--line);
 border-radius:var(--radius);backdrop-filter:blur(16px)}
.panel h2{margin:.1rem 0 .8rem;font-size:1.05rem}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
 gap:.8rem}
.stat{background:rgba(0,0,0,.28);border:1px solid var(--line);
 border-radius:14px;padding:.8rem;text-align:center}
.stat b{display:block;font-size:1.45rem}
.stat span{color:var(--mut);font-size:.78rem}
footer{color:var(--mut);text-align:center;padding:2.4rem 1rem;font-size:.85rem}
.thumb{cursor:pointer}.thumb .play{position:absolute;inset:0;display:grid;
 place-items:center;font-size:3rem;color:#fff;opacity:0;transition:opacity .2s;
 background:rgba(0,0,0,.35);text-shadow:0 4px 24px rgba(0,0,0,.8)}
.thumb:hover .play{opacity:1}
.fb{display:flex;gap:.35rem;flex-wrap:wrap;margin-top:.55rem}
.fb button{cursor:pointer;background:var(--glass);border:1px solid var(--line);
 color:var(--fg);border-radius:999px;padding:.32rem .6rem;font-size:.8rem;
 transition:transform .12s,background .12s}
.fb button:hover{transform:translateY(-1px) scale(1.06);background:var(--glass2)}
.fb button:active{transform:scale(.96)}
details.break{margin-top:.6rem;color:var(--mut);font-size:.78rem}
details.break summary{cursor:pointer;color:var(--acc2)}
.scene{color:var(--mut);font-size:.82rem;margin-top:.45rem;font-style:italic}
.modal{position:fixed;inset:0;z-index:50;display:none;place-items:center;
 background:rgba(0,0,0,.82);backdrop-filter:blur(10px);padding:1rem}
.modal.on{display:grid}
.modal .box{width:min(920px,96vw);background:#111;border:1px solid var(--line);
 border-radius:20px;overflow:hidden;box-shadow:var(--shadow)}
.modal .head{display:flex;justify-content:space-between;align-items:center;
 padding:.9rem 1.1rem;gap:1rem}
.modal .head b{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.modal iframe,.modal video{width:100%;aspect-ratio:16/9;border:0;background:#000;display:block}
.x{cursor:pointer;background:var(--glass2);color:var(--fg);border:1px solid var(--line);
 border-radius:50%;width:2.2rem;height:2.2rem;font-size:1rem;flex:0 0 auto}
.toolbar{max-width:1180px;margin:1rem auto 0;padding:0 1rem;display:flex;
 gap:.6rem;flex-wrap:wrap;justify-content:center;align-items:center}
.toolbar label{color:var(--mut);font-size:.85rem}
input[type=range]{accent-color:var(--acc2)}
.tabs{display:flex;gap:.5rem;justify-content:center;flex-wrap:wrap;margin:1.2rem auto 0}
.tab{cursor:pointer;background:var(--glass);border:1px solid var(--line);color:var(--fg);
 border-radius:999px;padding:.55rem 1.2rem;font-weight:800}
.tab.on{background:#fafafa;border:0;color:#000}
.view{display:none}.view.on{display:block}
.settings-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem;text-align:left}
.set{background:rgba(0,0,0,.28);border:1px solid var(--line);border-radius:14px;padding:1rem}
.set label{display:flex;justify-content:space-between;gap:1rem;align-items:center;font-weight:700}
.set p{color:var(--mut);font-size:.82rem;line-height:1.45}
.switch{position:relative;width:52px;height:28px;flex:0 0 auto}
.switch input{opacity:0;width:0;height:0}
.slider{position:absolute;inset:0;border-radius:999px;background:rgba(255,255,255,.16);transition:.2s;cursor:pointer}
.slider:before{content:"";position:absolute;width:22px;height:22px;left:3px;top:3px;border-radius:50%;background:#fff;transition:.2s}
.switch input:checked + .slider{background:#fafafa}
.switch input:checked + .slider:before{transform:translateX(24px);background:#000}
.beta{font-size:.68rem;color:#000;background:#fafafa;
 border-radius:999px;padding:.12rem .5rem;font-weight:900}
.bars{display:grid;gap:.45rem;margin-top:.8rem;text-align:left}
.bar-row{display:grid;grid-template-columns:110px 1fr 52px;gap:.6rem;align-items:center;font-size:.8rem;color:var(--mut)}
.bar-track{height:10px;background:rgba(255,255,255,.1);border-radius:999px;overflow:hidden}
.bar-fill{height:100%;background:#fafafa;border-radius:999px}
.kwchips{display:flex;gap:.45rem;flex-wrap:wrap;justify-content:center;
 margin-top:1rem}
.kwchip{font-size:.8rem;font-weight:700;border-radius:999px;
 padding:.3rem .75rem;border:1px solid rgba(255,255,255,.25);color:var(--acc2);
 background:rgba(255,255,255,.25)}
.kwchip.ent{border-color:rgba(255,255,255,.35);color:var(--acc3);
 background:rgba(255,255,255,.35)}
.kwchip.var{border-color:var(--line);color:var(--mut);background:var(--glass);
 font-weight:600}
.deepbar{display:flex;gap:.6rem;justify-content:center;align-items:center;
 margin-top:.9rem;color:var(--mut);font-size:.9rem;flex-wrap:wrap}
.queue{text-align:left;color:var(--mut);font-size:.88rem}
.queue li{margin:.35rem 0}
@media(max-width:760px){header{padding-top:1.6rem}.grid{grid-template-columns:1fr 1fr;gap:.7rem}
 .tabs{position:sticky;top:0;z-index:20;background:rgba(10,10,10,.92);padding:.5rem;overflow-x:auto;flex-wrap:nowrap;justify-content:flex-start}
 .tab{white-space:nowrap}.panel{margin-inline:.2rem;padding:1rem}.toolbar{gap:.4rem}}
@media(max-width:480px){.grid{grid-template-columns:1fr}.bar{flex-direction:column;border-radius:24px}
 .btn{width:100%}.logo{font-size:2.6rem}.pills{display:none}}
body.light .aurora{display:none}body.light .card,body.light .panel{backdrop-filter:none;box-shadow:none}
body.light *{animation:none!important;transition:none!important}
.chatlog{display:grid;gap:.6rem;text-align:left;max-height:46vh;overflow:auto}
.msg{border:1px solid var(--line);border-radius:14px;padding:.7rem .9rem;background:var(--glass)}
.msg.me{background:#fafafa;color:#000}.drop{border:1.5px dashed var(--line);border-radius:16px;padding:1.2rem;text-align:center;color:var(--mut)}
.drop.on{border-color:#fff;color:#fff}
</style></head><body>
<div class="aurora"></div>
<header>
 <h1 class="logo">VTool</h1>
 <p class="sub">Scrivi il nome di una <b>persona</b>, un <b>canale</b> o le
 parole chiave di un video (es. <i>video ep 3</i>): VTool cerca su più siti,
 classifica con <b>Reinforcement Learning</b>, <b>OpenCV</b> e <b>YOLOv5</b>,
 e scarica.</p>
 <div class="pills"><span class="pill">🧠 RL che impara dai tuoi gusti</span>
 <span class="pill">👁 OpenCV + YOLOv5</span>
 <span class="pill">🌍 Ricerca multisito +90%</span>
 <span class="pill">⬜ UI bianco e nero v0.5</span><button class="pill" id="lightBtn" type="button">🪶 Modalità leggera</button></div>
</header>
<div class="searchwrap">
 <form class="bar" id="f">
  <input type="search" id="q" autofocus autocomplete="off"
   placeholder="Persona, canale o parole chiave…">
  <button class="btn" type="submit">Cerca</button>
 </form>
 <div class="chips" id="chips"></div>
 <div class="deepbar"><label style="display:flex;gap:.5rem;align-items:center">
  <span class="switch"><input type="checkbox" id="deepToggle" checked>
  <span class="slider"></span></span>
  🔎 Ricerca approfondita multi-pass (parole chiave, sinonimi, entità)
 </label></div>
 <div class="kwchips" id="kwChips"></div>
</div>
<div class="controls" id="controls">
 <label>Piattaforma <select id="fPlatform"><option value="">Tutte</option></select></label>
 <label>Durata <select id="fDur">
  <option value="">Qualsiasi</option><option value="short">Short &lt; 1 min</option>
  <option value="mid">1–10 min</option><option value="long">10–60 min</option>
  <option value="xl">Oltre 1 ora</option></select></label>
 <label>Ordina <select id="fSort">
  <option value="ai">AI score</option><option value="views">Visualizzazioni</option>
  <option value="recent">Più recenti</option><option value="duration">Durata</option>
 </select></label>
 <label>Qualità <select id="fQuality">
  <option value="best">Best</option><option value="4320">8K beta (4320p)</option><option>2160</option><option>1080</option><option>720</option>
  <option>480</option><option>360</option></select></label>
</div>
<nav class="tabs" role="tablist">
 <button class="tab on" data-view="videos" onclick="showView('videos')">🎬 Video</button>
 <button class="tab" data-view="images" onclick="showView('images')">🖼 Immagini</button>
 <button class="tab" data-view="profiles" onclick="showView('profiles')">🧠 Profili</button>
 <button class="tab" data-view="stats" onclick="showView('stats')">📊 Statistiche</button>
 <button class="tab" data-view="lens" onclick="showView('lens')">🔍 Lens + Chat</button>
 <button class="tab" data-view="settings" onclick="showView('settings')">⚙ Impostazioni</button>
</nav>
<main>
 <section class="view on" id="view-videos">
 <p id="status"></p><div class="spinner" id="spin"></div>
 <div class="grid" id="grid"></div>
 </section>
 <section class="view" id="view-images">
  <p id="imgStatus" style="color:var(--mut);text-align:center;margin-top:1.2rem">
   Cerca immagini per nome di persona o soggetto: ranking RL + analisi pixel OpenCV.</p>
  <form class="bar" id="imgForm" style="max-width:820px;margin:1rem auto">
   <input type="search" id="imgQ" placeholder="Persona o soggetto…">
   <button class="btn" type="submit">Cerca immagini</button></form>
  <div class="grid" id="imgGrid"></div>
 </section>
 <section class="view" id="view-profiles">
  <section class="panel"><h2>🧠 Profili di apprendimento</h2>
   <p style="color:var(--mut)">Ogni profilo ha gusti separati per motore
   (RL tabulare, DRL/DQN, PPO). Cambia profilo dalla barra sotto i risultati
   o creane uno nuovo.</p><div id="profileList" class="queue"></div></section>
 </section>
 <section class="view" id="view-stats">
  <section class="panel" id="rlPanel">
   <h2>📊 Agente AI — statistiche e score</h2>
   <div class="stats" id="rlStats"></div>
   <h2 style="margin-top:1.4rem">Distribuzione score ultimi risultati</h2>
   <div class="bars" id="scoreChart"></div>
   <h2 style="margin-top:1.4rem">Coda download</h2>
   <ul class="queue" id="dlQueue"><li>Nessun download in questa sessione.</li></ul>
  </section>
 </section>
 <section class="view" id="view-lens">
  <section class="panel" style="max-width:980px"><h2>🔍 Lens + Chatbot</h2>
   <p style="color:var(--mut)">Carica un'immagine: analisi locale di oggetti, scena, colori e testo.
   Nessuna identificazione di persone. Poi chiedi in chat o cerca video simili.</p>
   <div class="drop" id="lensDrop">Trascina qui un'immagine o un MP4 o
    <label class="chip">scegli file<input type="file" id="lensFile" accept="image/*,video/mp4" hidden></label></div>
   <div id="lensOut" style="margin-top:1rem"></div>
   <div class="chatlog" id="chatLog" style="margin-top:1rem"></div>
   <form class="bar" id="chatForm" style="margin-top:.8rem">
    <input id="chatQ" placeholder="Chiedi qualcosa sull'immagine o cerca un video…">
    <button class="btn" type="submit">Invia</button></form>
  </section></section>
 <section class="view" id="view-settings">
  <section class="panel" style="max-width:980px"><h2>⚙ Impostazioni</h2>
   <div class="settings-grid">
    <div class="set"><label>Anteprime inline
     <span class="switch"><input type="checkbox" id="setPreview">
     <span class="slider"></span></span></label>
     <p>Bottone Anteprima sulle card con player inline. Se disattivato,
     le card aprono solo il sito originale.</p></div>
    <div class="set"><label>Scoring beta <span class="beta">BETA</span>
     <span class="switch"><input type="checkbox" id="setScoring">
     <span class="slider"></span></span></label>
     <p>Motore più preciso: BM25, embedding hashing+cosine, cross-feature,
     calibrazione sigmoidale e bonus di incertezza.</p></div>
    <div class="set"><label>Download 8K <span class="beta">BETA</span>
     <span class="switch"><input type="checkbox" id="set8k">
     <span class="slider"></span></span></label>
     <p>Qualità 4320p quando la sorgente la offre davvero, con verifica
     OpenCV post-download (risoluzione reale e sospetto upscale).
     Non crea 8K dal nulla.</p></div>
    <div class="set"><label>Blur volti privacy
     <span class="switch"><input type="checkbox" id="setBlur">
     <span class="slider"></span></span></label>
     <p>Segnala la sfocatura dei volti nell'analisi scena. Solo presenza,
     mai identificazione.</p></div>
    <div class="set"><label>Ricerca approfondita
     <span class="switch"><input type="checkbox" id="setDeep">
     <span class="slider"></span></span></label>
     <p>Rilevamento avanzato parole chiave: normalizzazione, sinonimi
     IT/EN, entità (giochi, città), intenti, correzione typo e ricerca
     multi-pass con fusione RRF. Es. “Lyon among us”, “video-gattini”.</p>
     <label style="margin-top:.6rem">Varianti massime
      <input type="number" id="setMaxVariants" min="1" max="16" step="1"
       style="width:5rem;background:var(--glass);color:var(--fg);
       border:1px solid var(--line);border-radius:999px;padding:.4rem .7rem">
     </label></div>
    <div class="set"><label>Motore AI</label>
     <p>RL tabulare classico, DRL (Deep Q-Network numpy) o PPO
     (actor-critic con clipping e GAE).</p>
     <select id="setEngine"><option value="rl">RL tabulare</option>
      <option value="drl">DRL · DQN</option>
      <option value="ppo">PPO · actor-critic</option></select></div>
    <div class="set"><label>Provider di ricerca</label>
     <p>Siti interrogati oltre YouTube.</p><div id="setProviders"></div></div>
   </div>
   <p id="setStatus" style="color:var(--mut)"></p>
  </section>
 </section>
</main>
<div class="toolbar">
 <label>Profilo RL <select id="profile"></select></label>
 <button class="chip" type="button" onclick="newProfile()">+ Nuovo profilo</button>
 <label>Intensità training <input type="range" id="intensity" min="0.1" max="5" step="0.1" value="1">
  <b id="intensityVal">1.0x</b></label>
 <button class="chip" type="button" onclick="exportRL()">⬇ Export stato RL</button>
 <button class="chip" type="button" onclick="resetRL()">↺ Reset apprendimento</button>
</div>
<div class="modal" id="modal" role="dialog" aria-modal="true">
 <div class="box"><div class="head"><b id="modalTitle"></b>
 <button class="x" onclick="closePreview()" aria-label="Chiudi">✕</button></div>
 <div id="modalBody"></div></div>
</div>
<footer>Scarica solo contenuti di cui hai i diritti o con licenza libera.
Rispetta i Termini di Servizio dei siti e il copyright.</footer>
<section id="ttsPanel" style="max-width:820px;margin:1rem auto;padding:0 1rem">
<div style="border:1px solid var(--line);border-radius:16px;padding:1rem;background:var(--glass)">
<h2 style="margin:.2rem 0">🔊 Voce navigatore (TTS)</h2>
<p style="color:var(--mut)">Legge risultati e risposte con la voce italiana del browser (su Chrome: Google italiano). Backend opzionali Piper/gTTS da CLI.</p>
<textarea id="ttsText" rows="3" style="width:100%;background:transparent;color:var(--fg);border:1px solid var(--line);border-radius:12px;padding:.7rem" placeholder="Scrivi cosa deve dire VTool…">Benvenuto in VTool. Ricerca pronta.</textarea>
<div style="display:flex;gap:.5rem;flex-wrap:wrap;margin-top:.6rem;align-items:center">
<button class="btn" id="ttsSpeak" type="button">▶ Parla</button>
<button class="chip" id="ttsStop" type="button">⏹ Stop</button>
<label>Voce <select id="ttsVoice"></select></label>
<label>Velocità <input id="ttsRate" type="range" min="0.5" max="1.6" step="0.02" value="0.98"></label>
<label><input id="ttsAuto" type="checkbox"> Leggi risposte chat</label>
</div><p id="ttsStatus" style="color:var(--mut)"></p></div></section>
<section style="max-width:820px;margin:1rem auto;padding:0 1rem">
<div style="border:1px solid var(--line);border-radius:16px;padding:1rem;background:var(--glass)">
<h2 style="margin:.2rem 0">🎨 Temi stagionali + suoni</h2>
<div id="themeBar" style="display:flex;gap:.5rem;flex-wrap:wrap"></div>
<p style="color:var(--mut)">8 temi (Natale, Halloween scheletrico, Inverno, Capodanno, Primavera, Estate, Autunno, Mono) con audio generati via WebAudio. Streaming 8K solo se la sorgente offre 4320p.</p>
</div></section>
<script>
const $=s=>document.querySelector(s);
const esc=s=>(s||"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",
 '"':"&quot;","'":"&#39;"}[c]));
const fmtDur=s=>{if(!s)return"";s=+s;const h=Math.floor(s/3600),
 m=Math.floor(s%3600/60),x=s%60;
 return h?h+":"+String(m).padStart(2,"0")+":"+String(x).padStart(2,"0")
 :m+":"+String(x).padStart(2,"0")};
const fmtViews=v=>v?(v>=1e6?(v/1e6).toFixed(1)+"M":v>=1e3?(v/1e3).toFixed(1)+"K":v)+" views":"";
let last=[],settings={},dlQueue=[],history=JSON.parse(localStorage.getItem("vtool-history")||"[]");
const suggestions=["video ep 3","truck simulator gameplay","lofi beats",
 "documentario natura","tutorial python"];
function renderChips(){
 const items=[...new Set([...history.slice(0,4),...suggestions])].slice(0,7);
 $("#chips").innerHTML=items.map(q=>
  `<button class="chip" type="button" onclick="quick(this)">${esc(q)}</button>`).join("");
}
function quick(el){$("#q").value=el.textContent;$("#f").requestSubmit();}
renderChips();
function visible(){
 let out=last.map((v,i)=>({...v,_i:i}));
 const p=$("#fPlatform").value,d=$("#fDur").value,s=$("#fSort").value;
 if(p)out=out.filter(v=>v.platform===p);
 if(d)out=out.filter(v=>{const x=v.duration||0;
  return d==="short"?x&&x<60:d==="mid"?x>=60&&x<600:
   d==="long"?x>=600&&x<3600:x>=3600;});
 if(s==="views")out.sort((a,b)=>(b.views||0)-(a.views||0));
 else if(s==="recent")out.sort((a,b)=>(b.upload_date||"").localeCompare(a.upload_date||""));
 else if(s==="duration")out.sort((a,b)=>(a.duration||0)-(b.duration||0));
 else out.sort((a,b)=>b.score-a.score);
 return out;
}
function render(){
 const items=visible();
 $("#grid").innerHTML=items.map((v,n)=>`<article class="card"
   style="animation-delay:${Math.min(n*45,450)}ms">
  <div class="thumb" onclick="preview(${v._i})" title="Anteprima inline">${v.thumbnail?`<img src="${esc(v.thumbnail)}" alt="" loading="lazy">`:""}<span class="play">▶</span>
   <span class="rank">${n+1}</span>
   ${v.duration?`<span class="dur">${fmtDur(v.duration)}</span>`:""}</div>
  <div class="body"><div class="title">${esc(v.title)}</div>
  <div class="meta">${esc(v.channel)} · ${fmtViews(v.views)} · ${esc(v.platform)}</div>
  <div class="badges">
   <span class="badge ai">AI ${(v.score*100).toFixed(0)}%</span>
   ${v.rl_bonus?`<span class="badge rl ${v.rl_bonus<0?"neg":""}">RL ${v.rl_bonus>0?"+":""}${(v.rl_bonus*100).toFixed(1)}</span>`:""}
   ${v.detections&&v.detections.length?`<span class="badge yolo">👁 ${[...new Set(v.detections.map(d=>d.label))].join(", ")}</span>`:""}
   ${v.matched_entities&&v.matched_entities.length?`<span class="badge yolo">🎯 ${v.matched_entities.map(esc).join(", ")}</span>`:""}
   ${v.matched_keywords&&v.matched_keywords.length?`<span class="badge">🔑 ${v.matched_keywords.slice(0,5).map(esc).join(", ")}</span>`:""}
   ${v.found_in_passes&&v.found_in_passes.length?`<span class="badge">pass ${v.found_in_passes.join("+")}</span>`:""}
  </div>
  ${v.scene&&v.scene.description?`<div class="scene">🎬 ${esc(v.scene.description)}${v.scene.face_count?" · 👤 "+v.scene.face_count+" volto/i":""}</div>`:""}
  ${v.score_breakdown?`<details class="break"><summary>Perché questo punteggio? ${(v.score*100).toFixed(1)}%</summary>
   ${Object.entries(v.score_breakdown.componenti||{}).map(([k,x])=>
    `${k} ${(x*100).toFixed(0)}% × peso ${v.score_breakdown.pesi[k]}`).join(" · ")}
   · Q_RL ${v.score_breakdown.q_rl}</details>`:""}
  <div class="row">
   <button class="ghost dl" onclick="dl(${v._i})">⬇ Scarica</button>
   <button class="ghost" onclick="preview(${v._i})">▶ Anteprima</button>
   <a href="${esc(v.url)}" target="_blank" rel="noopener">
    <button class="ghost small" type="button">Apri</button></a>
  </div>
  <div class="fb" title="Addestra l'agente RL in tempo reale">
   <button onclick="fb(${v._i},'like')">👍</button>
   <button onclick="fb(${v._i},'dislike')">👎</button>
   <button onclick="fb(${v._i},'favorite')">⭐ Preferito</button>
   <button onclick="fb(${v._i},'perfect')">🎯 Perfetto</button>
   <button onclick="fb(${v._i},'more_like_this')">⚡ Più così</button>
   <button onclick="fb(${v._i},'too_long')">🐌 Troppo lungo</button>
   <button onclick="fb(${v._i},'block_channel')">🚫 Mai questo canale</button>
  </div></div></article>`).join("");
 $("#status").textContent=items.length?
  items.length+" risultati · ordinati dall'AI secondo i tuoi gusti":
  "Nessun risultato con questi filtri";
}
["fPlatform","fDur","fSort"].forEach(id=>
 $("#"+id).addEventListener("change",render));
$("#f").addEventListener("submit",async e=>{
 e.preventDefault();
 const q=$("#q").value.trim(); if(!q)return;
 history=[q,...history.filter(x=>x!==q)].slice(0,8);
 localStorage.setItem("vtool-history",JSON.stringify(history));renderChips();
 $("#status").textContent="Ricerca in corso su più siti…";
 $("#spin").classList.add("on");$("#grid").innerHTML="";
 try{
  const deep=$("#deepToggle").checked?"1":"0";
  const r=await fetch("/api/search?q="+encodeURIComponent(q)+"&deep="+deep);
  const data=await r.json(); last=data.results||[];
  renderAnalysis(data.analysis);
  const plats=[...new Set(last.map(v=>v.platform))];
  $("#fPlatform").innerHTML='<option value="">Tutte</option>'+
   plats.map(p=>`<option>${esc(p)}</option>`).join("");
  $("#controls").classList.toggle("on",last.length>0);
  render(); loadStats();
 }catch(err){$("#status").textContent="Errore: "+err;}
 finally{$("#spin").classList.remove("on");}
});
function renderAnalysis(a){
 if(!a){$("#kwChips").innerHTML="";return;}
 const chips=[];
 (a.keywords||[]).forEach(k=>chips.push(`<span class="kwchip">🔑 ${esc(k)}</span>`));
 (a.entities||[]).forEach(e=>chips.push(
  `<span class="kwchip ent">${e.kind==="gioco"?"🎮":e.kind==="citta"?"📍":"📺"} ${esc(e.value)}</span>`));
 if(a.episode!=null)chips.push(`<span class="kwchip ent">ep ${a.episode}</span>`);
 if(a.quality)chips.push(`<span class="kwchip ent">${esc(a.quality)}</span>`);
 (a.content_types||[]).forEach(c=>chips.push(`<span class="kwchip ent">${esc(c)}</span>`));
 Object.entries(a.corrections||{}).forEach(([k,v])=>
  chips.push(`<span class="kwchip var">✏️ ${esc(k)} → ${esc(v)}</span>`));
 (a.variants||[]).slice(1).forEach(v=>
  chips.push(`<span class="kwchip var" title="pass ${v.pass_no} · ${esc(v.kind)}">↪ ${esc(v.text)}</span>`));
 $("#kwChips").innerHTML=chips.join("");
}
async function dl(i){const v=last[i];
 dlQueue.unshift({title:v.title,state:"in corso…"});renderChart();
 $("#status").textContent="⬇ Download avviato: "+v.title;
 const r=await fetch("/api/download",{method:"POST",
  headers:{"Content-Type":"application/json"},
  body:JSON.stringify({url:v.url,quality:$("#fQuality").value,
   state:v.state_key,features:v.features,duration:v.duration})});
 const d=await r.json();
 $("#status").textContent=d.ok?"✅ Scaricato in "+d.out_dir+
  (d.verification?" · 🔎 "+d.verification.badge+" "+d.verification.width+"x"+d.verification.height:"")
  :"❌ "+(d.error||"errore");
 if(dlQueue[0]){dlQueue[0].state=d.ok?"completato":"errore";
  dlQueue[0].badge=d.verification?d.verification.badge:"";}
 renderChart();loadStats();}
const FB_MSG={like:"👍 Grazie, ranking aggiornato subito",
 dislike:"👎 Segnato, simili scenderanno",favorite:"⭐ Canale preferito salvato",
 perfect:"🎯 Perfetto: segnale fortissimo registrato",
 more_like_this:"⚡ Ok, più risultati così",too_long:"🐌 Capito, preferisci più corti",
 block_channel:"🚫 Canale bloccato: non lo vedrai più in alto"};
async function fb(i,event){const v=last[i];
 await fetch("/api/feedback",{method:"POST",
  headers:{"Content-Type":"application/json"},
  body:JSON.stringify({state:v.state_key,event,features:v.features,
   duration:v.duration,channel:v.channel})});
 $("#status").textContent=FB_MSG[event]||"Feedback registrato";
 loadStats();}
function showView(name){
 document.querySelectorAll(".view").forEach(el=>el.classList.toggle("on",el.id==="view-"+name));
 document.querySelectorAll(".tab").forEach(el=>el.classList.toggle("on",el.dataset.view===name));
 if(name==="stats"){loadStats();renderChart();}
 if(name==="profiles")loadProfiles();
}
async function loadSettings(){
 settings=await (await fetch("/api/settings")).json();
 $("#setPreview").checked=!!settings.inline_preview;
 $("#setDeep").checked=settings.deep_search!==false;
 $("#deepToggle").checked=settings.deep_search!==false;
 $("#setMaxVariants").value=settings.max_variants||8;
 $("#setScoring").checked=settings.scoring_engine==="beta";
 $("#set8k").checked=!!settings.beta_8k;
 $("#setBlur").checked=!!settings.blur_faces;
 $("#setEngine").value=settings.rl_engine||"rl";
 const all=["youtube","dailymotion","archive","commons","soundcloud"];
 $("#setProviders").innerHTML=all.map(p=>`<label style="display:flex;gap:.5rem;justify-content:flex-start;font-weight:600">
  <input type="checkbox" data-provider="${p}" ${settings.providers.includes(p)?"checked":""}> ${p}</label>`).join("");
 document.querySelectorAll("[data-provider]").forEach(el=>
  el.addEventListener("change",()=>{
   const providers=[...document.querySelectorAll("[data-provider]:checked")].map(x=>x.dataset.provider);
   saveSettings({providers});}));
}
async function saveSettings(patch){
 settings=await (await fetch("/api/settings",{method:"POST",
  headers:{"Content-Type":"application/json"},body:JSON.stringify(patch)})).json();
 $("#setStatus").textContent="✅ Impostazioni salvate: "+JSON.stringify(patch);
}
[["setPreview","inline_preview"],["setBlur","blur_faces"],["set8k","beta_8k"],
 ["setDeep","deep_search"]]
 .forEach(([id,key])=>$("#"+id).addEventListener("change",e=>
  saveSettings({[key]:e.target.checked})));
$("#setScoring").addEventListener("change",e=>
 saveSettings({scoring_engine:e.target.checked?"beta":"stable"}));
$("#setEngine").addEventListener("change",e=>
 saveSettings({rl_engine:e.target.value}));
$("#setDeep").addEventListener("change",e=>{
 $("#deepToggle").checked=e.target.checked;});
$("#deepToggle").addEventListener("change",e=>{
 $("#setDeep").checked=e.target.checked;
 saveSettings({deep_search:e.target.checked});});
$("#setMaxVariants").addEventListener("change",e=>
 saveSettings({max_variants:+e.target.value}));
function renderChart(){
 const buckets=[0,0,0,0,0];
 last.forEach(v=>buckets[Math.min(4,Math.floor(v.score*5))]++);
 const max=Math.max(1,...buckets);
 $("#scoreChart").innerHTML=buckets.map((n,i)=>`<div class="bar-row">
  <span>${i*20}–${i*20+20}%</span><div class="bar-track">
  <div class="bar-fill" style="width:${n/max*100}%"></div></div><b>${n}</b></div>`).join("");
 $("#dlQueue").innerHTML=dlQueue.length?dlQueue.map(x=>
  `<li>${esc(x.title)} — ${esc(x.state)}${x.badge?" · "+esc(x.badge):""}</li>`).join("")
  :"<li>Nessun download in questa sessione.</li>";
}
$("#imgForm").addEventListener("submit",async e=>{
 e.preventDefault();const q=$("#imgQ").value.trim();if(!q)return;
 $("#imgStatus").textContent="Ricerca immagini + analisi pixel…";
 try{
  const d=await (await fetch("/api/images?q="+encodeURIComponent(q))).json();
  const imgs=d.results||[];
  $("#imgStatus").textContent=imgs.length+" immagini · ranking RL + OpenCV pixel"+
   (d.errors&&Object.keys(d.errors).length?" · provider in errore: "+Object.keys(d.errors).join(", "):"");
  $("#imgGrid").innerHTML=imgs.map((im,n)=>`<article class="card">
   <div class="thumb"><img src="${esc(im.thumbnail||im.url)}" alt="" loading="lazy">
   <span class="rank">${n+1}</span></div><div class="body">
   <div class="title">${esc(im.title)}</div>
   <div class="meta">${esc(im.source)} · ${im.width||"?"}x${im.height||"?"} · ${esc(im.license||"")}</div>
   <div class="badges"><span class="badge ai">AI ${(im.score*100).toFixed(0)}%</span>
   ${im.pixel&&im.pixel.faces?`<span class="badge yolo">👤 ${im.pixel.faces} volto/i</span>`:""}
   ${im.pixel&&im.pixel.sharpness!=null?`<span class="badge">nitidezza ${(+im.pixel.sharpness).toFixed(0)}</span>`:""}
   ${(im.detections||[]).length?`<span class="badge yolo">👁 ${[...new Set(im.detections.map(x=>x.label))].join(", ")}</span>`:""}
   </div><div class="row">
   <button class="ghost dl" onclick="dlImage(${n})">⬇ Scarica</button>
   <a href="${esc(im.url)}" target="_blank" rel="noopener"><button class="ghost" type="button">Apri</button></a>
   </div></div></article>`).join("");
  window._imgs=imgs;
 }catch(err){$("#imgStatus").textContent="Errore: "+err;}
});
async function dlImage(n){const im=window._imgs[n];
 const d=await (await fetch("/api/images/download",{method:"POST",
  headers:{"Content-Type":"application/json"},body:JSON.stringify(im)})).json();
 $("#imgStatus").textContent=d.ok?"✅ Immagine salvata in "+d.path:"❌ "+(d.error||"errore");}
function preview(i){const v=last[i];
 if(settings.inline_preview===false){
  $("#status").textContent="Anteprime inline disattivate nelle Impostazioni ⚙";
  return;}
 $("#modalTitle").textContent=v.title;
 let html="";
 if(v.embed_url)html=`<iframe src="${esc(v.embed_url)}?autoplay=1&rel=0"
  allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen
  referrerpolicy="strict-origin-when-cross-origin"></iframe>`;
 else if(v.preview_url)html=`<video controls autoplay src="${esc(v.preview_url)}"></video>`;
 else html=`<div style="padding:2rem;text-align:center;color:var(--mut)">
  Anteprima inline non disponibile per questa piattaforma.<br><br>
  <a href="${esc(v.url)}" target="_blank" rel="noopener">
  <button class="btn" type="button">Apri sul sito</button></a></div>`;
 $("#modalBody").innerHTML=html;$("#modal").classList.add("on");
 fbSilent(i,"open");}
function closePreview(){$("#modal").classList.remove("on");
 $("#modalBody").innerHTML="";}
$("#modal").addEventListener("click",e=>{if(e.target.id==="modal")closePreview();});
document.addEventListener("keydown",e=>{if(e.key==="Escape")closePreview();});
async function fbSilent(i,event){const v=last[i];if(!v)return;
 fetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},
  body:JSON.stringify({state:v.state_key,event,features:v.features,
   duration:v.duration,channel:v.channel})}).catch(()=>{});}
async function loadProfiles(){
 const d=await (await fetch("/api/profiles")).json();
 $("#profile").innerHTML=d.profiles.map(p=>
  `<option value="${esc(p.name)}" ${p.active?"selected":""}>${esc(p.name)} (${p.feedback})</option>`).join("");
 $("#profileList").innerHTML=d.profiles.map(p=>
  `<div>${p.active?"▶":"·"} <b>${esc(p.name)}</b> — ${p.feedback} feedback</div>`).join("");}
$("#profile").addEventListener("change",async e=>{
 await fetch("/api/profiles",{method:"POST",
  headers:{"Content-Type":"application/json"},
  body:JSON.stringify({action:"use",name:e.target.value})});
 $("#status").textContent="Profilo RL attivo: "+e.target.value;loadStats();});
async function newProfile(){const name=prompt("Nome nuovo profilo RL (es. musica, gaming):");
 if(!name)return;
 await fetch("/api/profiles",{method:"POST",
  headers:{"Content-Type":"application/json"},
  body:JSON.stringify({action:"create",name})});
 loadProfiles();loadStats();
 $("#status").textContent="Profilo creato e attivo: "+name;}
$("#intensity").addEventListener("input",async e=>{
 $("#intensityVal").textContent=(+e.target.value).toFixed(1)+"x";
 await fetch("/api/intensity",{method:"POST",
  headers:{"Content-Type":"application/json"},
  body:JSON.stringify({value:+e.target.value})});});
function exportRL(){location.href="/api/export";}
async function resetRL(){if(!confirm("Azzerare tutto l'apprendimento del profilo attivo?"))return;
 await fetch("/api/reset",{method:"POST"});loadStats();
 $("#status").textContent="↺ Apprendimento azzerato";}
async function loadStats(){
 try{const s=await (await fetch("/api/stats")).json();
  $("#rlPanel").hidden=false;
  const rows=s.feedback_totali!=null?[
   [s.feedback_totali,"feedback ricevuti"],[s.stati_appresi,"contesti appresi"],
   [s.reward_media,"reward media"],[s.replay_buffer,"experience replay"],
   [s.epsilon,"esplorazione ε"]]
   :Object.entries(s).filter(([,v])=>typeof v!=="object").slice(0,8)
     .map(([k,v])=>[typeof v==="number"?+v.toFixed(3):v,k]);
  $("#rlStats").innerHTML=rows.map(([v,l])=>
   `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
 }catch(e){}
}
let lensData=null;
$("#lightBtn").onclick=()=>{document.body.classList.toggle("light");
 localStorage.setItem("vtool-light",document.body.classList.contains("light")?"1":"");};
if(localStorage.getItem("vtool-light")||matchMedia("(prefers-reduced-motion: reduce)").matches
 ||(navigator.deviceMemory&&navigator.deviceMemory<=4))document.body.classList.add("light");
async function lensAnalyze(file){if(!file)return;
 const isVideo=file.type.startsWith("video")||file.name.toLowerCase().endsWith(".mp4");
 const buf=await file.arrayBuffer();let bin="";const bytes=new Uint8Array(buf);
 for(let i=0;i<bytes.length;i+=8192)bin+=String.fromCharCode(...bytes.subarray(i,i+8192));
 const r=await fetch(isVideo?"/api/video":"/api/lens",{method:"POST",headers:{"Content-Type":"application/json"},
  body:JSON.stringify({image_b64:btoa(bin),video_b64:btoa(bin),filename:file.name})});
 lensData=await r.json();
 $("#lensOut").innerHTML="<div class=msg>"+esc(lensData.summary||lensData.error||"Analisi completata")+"</div>"+
  (lensData.search_query?`<p><button class="chip" onclick="lensSearch()">🎬 Cerca video: ${esc(lensData.search_query)}</button></p>`:"");}
function lensSearch(){if(lensData&&lensData.search_query){showView("videos");
 $("#q").value=lensData.search_query;$("#f").requestSubmit();}}
$("#lensFile").onchange=e=>lensAnalyze(e.target.files[0]);
const drop=$("#lensDrop");["dragover","dragleave","drop"].forEach(ev=>drop.addEventListener(ev,e=>{
 e.preventDefault();drop.classList.toggle("on",ev==="dragover");
 if(ev==="drop")lensAnalyze(e.dataTransfer.files[0]);}));
$("#chatForm").onsubmit=async e=>{e.preventDefault();const q=$("#chatQ").value.trim();if(!q)return;
 $("#chatLog").innerHTML+=`<div class="msg me">${esc(q)}</div>`;$("#chatQ").value="";
 const r=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},
  body:JSON.stringify({question:q,lens:lensData})});const d=await r.json();
 $("#chatLog").innerHTML+=`<div class="msg">${esc(d.answer||d.error||"")}</div>`;
 $("#chatLog").scrollTop=1e9;if($("#ttsAuto")&&$("#ttsAuto").checked&&d.answer)tts.speak(d.answer);};

// --- TTS voce navigatore (Web Speech API) ---
const tts={voices:[],pick(){const s=$("#ttsVoice");return this.voices.find(v=>v.name===s.value)||this.voices[0]},
 load(){if(!("speechSynthesis" in window)){$("#ttsStatus").textContent="Web Speech API non disponibile in questo browser";return}
  const all=speechSynthesis.getVoices();this.voices=all.filter(v=>v.lang&&v.lang.toLowerCase().startsWith("it"));
  if(!this.voices.length)this.voices=all;
  this.voices.sort((a,b)=>(/google/i.test(b.name)-/google/i.test(a.name)));
  $("#ttsVoice").innerHTML=this.voices.map(v=>`<option>${esc(v.name)} (${esc(v.lang)})</option>`).join("");
  [...$("#ttsVoice").options].forEach((o,i)=>o.value=this.voices[i].name);
  const g=this.voices.findIndex(v=>/google.*ital/i.test(v.name));if(g>=0)$("#ttsVoice").selectedIndex=g;
  $("#ttsStatus").textContent=this.voices.length?("Voce: "+(this.pick()?.name||"italiana")):"Nessuna voce italiana trovata";},
 async speak(text){if(!("speechSynthesis" in window))return;speechSynthesis.cancel();
  let plan=null;try{plan=await (await fetch("/api/tts/plan",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text})})).json()}catch(e){}
  const chunks=plan&&plan.utterances?plan.utterances.map(u=>u.text):[text];
  for(const c of chunks){const u=new SpeechSynthesisUtterance(c);u.lang="it-IT";
   u.rate=parseFloat($("#ttsRate").value||"0.98");u.pitch=1;const v=this.pick();if(v)u.voice=v;
   speechSynthesis.speak(u);}}};
if("speechSynthesis" in window){tts.load();speechSynthesis.onvoiceschanged=()=>tts.load();}
$("#ttsSpeak").onclick=()=>tts.speak($("#ttsText").value);
$("#ttsStop").onclick=()=>speechSynthesis.cancel();
window.vtoolSpeak=t=>tts.speak(t);


// --- Temi stagionali + WebAudio (mirror di frontend/src/themes.ts) ---
const VTHEMES={natale:["🎄 Natale",{"--bg":"#07130c","--fg":"#fff8ec","--acc1":"#e63946","--acc2":"#ffd166"},["jingle","bell"]],
halloween:["💀 Halloween",{"--bg":"#0d0714","--fg":"#f3e9ff","--acc1":"#ff8c00","--acc2":"#e8e3d9"},["bone","ghost","owl","thunder","creak"]],
inverno:["❄️ Inverno",{"--bg":"#08121e","--fg":"#eef7ff","--acc1":"#7fd4ff","--acc2":"#ffffff"},["wind","ice"]],
capodanno:["🎆 Capodanno",{"--bg":"#0a0a14","--fg":"#fffbe8","--acc1":"#ffd166","--acc2":"#ff5d8f"},["firework","pop"]],
primavera:["🌸 Primavera",{"--bg":"#101a12","--fg":"#f4fff4","--acc1":"#ff8fab","--acc2":"#b7e4c7"},["chime","sparkle"]],
estate:["☀️ Estate",{"--bg":"#0b1620","--fg":"#fffdf2","--acc1":"#ffb703","--acc2":"#00b4d8"},["waves","sparkle"]],
autunno:["🍂 Autunno",{"--bg":"#171008","--fg":"#fff4e6","--acc1":"#e76f51","--acc2":"#f4a261"},["rain","owl"]],
mono:["◐ Mono B/N",{"--bg":"#0a0a0a","--fg":"#fafafa","--acc1":"#fafafa","--acc2":"#d4d4d4"},["click","bell"]]};
let AC=null;function ac(){if(!AC)AC=new (window.AudioContext||window.webkitAudioContext)();return AC}
function tone(f,d,type="sine",g=.12,slide,delay=0){const a=ac(),t=a.currentTime+delay,o=a.createOscillator(),gn=a.createGain();
 o.type=type;o.frequency.setValueAtTime(f,t);if(slide)o.frequency.exponentialRampToValueAtTime(slide,t+d);
 gn.gain.setValueAtTime(g,t);gn.gain.exponentialRampToValueAtTime(.0001,t+d);o.connect(gn).connect(a.destination);o.start(t);o.stop(t+d)}
function noiseS(d,ff,g=.12,type="lowpass",delay=0){const a=ac(),t=a.currentTime+delay,len=a.sampleRate*d,
 buf=a.createBuffer(1,len,a.sampleRate),ch=buf.getChannelData(0);for(let i=0;i<len;i++)ch[i]=Math.random()*2-1;
 const s=a.createBufferSource();s.buffer=buf;const f=a.createBiquadFilter();f.type=type;f.frequency.value=ff;
 const gn=a.createGain();gn.gain.setValueAtTime(g,t);gn.gain.exponentialRampToValueAtTime(.0001,t+d);
 s.connect(f).connect(gn).connect(a.destination);s.start(t)}
const VSOUNDS={jingle:()=>[1318,1568,2093].forEach((f,i)=>tone(f,.35,"triangle",.12,0,i*.12)),
bell:()=>tone(1046,1.2),bone:()=>{for(let i=0;i<7;i++)noiseS(.05,3200,.16,"highpass",i*.07)},
ghost:()=>tone(620,1.4,"sine",.14,310),owl:()=>{tone(340,.3);tone(300,.45,"sine",.14,0,.4)},
thunder:()=>noiseS(1.6,140,.3),creak:()=>tone(180,.7,"sawtooth",.05,90),
firework:()=>{noiseS(.25,900,.25);tone(90,.8,"sine",.2,45,.05)},
pop:()=>tone(500,.12,"sine",.12,900),waves:()=>noiseS(2.2,500,.14),
wind:()=>noiseS(2,700,.1,"bandpass"),rain:()=>noiseS(2,1800,.07,"highpass"),
ice:()=>[2093,2637].forEach((f,i)=>tone(f,.5,"sine",.07,0,i*.1)),
chime:()=>tone(1318,.8),sparkle:()=>[1568,2093].forEach((f,i)=>tone(f,.3,"sine",.08,0,i*.09)),
click:()=>tone(1200,.06,"square",.06)};
function applyVTheme(id){const th=VTHEMES[id];if(!th)return;
 for(const[k,v]of Object.entries(th[1]))document.documentElement.style.setProperty(k,v);
 document.body.style.background=th[1]["--bg"];localStorage.setItem("vtool-theme",id);
 th[2].forEach((s,i)=>setTimeout(()=>VSOUNDS[s]&&VSOUNDS[s](),i*350));}
$("#themeBar").innerHTML=Object.entries(VTHEMES).map(([id,th])=>
 `<button class="chip" onclick="applyVTheme('${id}')">${th[0]}</button>`).join("");
const savedTheme=localStorage.getItem("vtool-theme");if(savedTheme&&VTHEMES[savedTheme]){
 for(const[k,v]of Object.entries(VTHEMES[savedTheme][1]))document.documentElement.style.setProperty(k,v);}

loadStats();loadProfiles();loadSettings();
</script></body></html>
"""


def _payload(results: list[VideoResult]) -> list[dict]:
    out = []
    for r in results:
        d = r.to_dict()
        d["state_key"] = r.state_key
        d["features"] = r.features().as_list()
        out.append(d)
    return out


LAST_RESULTS=[]
def make_handler(bandit, out_dir: str, use_vision: bool):
    state = {"agent": bandit, "ensemble": None}

    def ensemble():
        """Advanced RL ensemble (bandit+DQN+PPO), built once lazily."""
        if state["ensemble"] is None:
            try:
                from .rl_orchestrator import make_advanced_ensemble
                state["ensemble"] = make_advanced_ensemble(
                    profile=get_active_profile())
            except Exception:
                from .rl_orchestrator import AdvancedRLEnsemble
                state["ensemble"] = AdvancedRLEnsemble(
                    members={"bandit": refresh_agent()})
        return state["ensemble"]

    def agent():
        return state["agent"]

    def refresh_agent():
        s = load_settings()
        if s.rl_engine in ("drl", "ppo"):
            from .drl import make_agent
            state["agent"] = make_agent(s.rl_engine,
                                        profile=get_active_profile())
        elif not isinstance(state["agent"], ContextualBandit):
            state["agent"] = ContextualBandit()
        return state["agent"]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silenzioso
            pass

        def _send(self, body: bytes, content_type: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' https: data: blob:; "
                             "media-src 'self' https: blob:; "
                             "connect-src 'self' https: wss: ws:; "
                             "frame-src https://www.youtube-nocookie.com; "
                             "style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(json.dumps(obj, ensure_ascii=False).encode(),
                       "application/json; charset=utf-8", code)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif parsed.path in ("/app", "/app/") or \
                    parsed.path.startswith("/app/assets/") or \
                    parsed.path in ("/app/icon.svg", "/app/icon.png",
                                    "/icon.svg", "/icon.png"):
                # Vue/Vite UI (frontend/dist-app, `npm run build:vue`).
                from pathlib import Path as _P
                root = (_P(__file__).resolve().parent.parent
                        / "frontend" / "dist-app").resolve()
                rel = ("index.html" if parsed.path in ("/app", "/app/")
                       else parsed.path.lstrip("/").removeprefix("app/"))
                target = (root / rel).resolve()
                if root not in target.parents and target != root:
                    self._json({"error": "not found"}, 404)
                elif target.is_file():
                    ctype = {".html": "text/html; charset=utf-8",
                             ".js": "text/javascript; charset=utf-8",
                             ".css": "text/css; charset=utf-8",
                             ".svg": "image/svg+xml",
                             ".png": "image/png"}.get(
                                 target.suffix, "application/octet-stream")
                    self._send(target.read_bytes(), ctype)
                else:
                    self._json({"error": "Vue UI not built: run "
                                "npm --prefix frontend run build:vue"},
                               404)
            elif parsed.path == "/icon.svg":
                from pathlib import Path as _P
                icon = _P(__file__).resolve().parent.parent / "assets" / "icon.svg"
                if icon.exists():
                    self._send(icon.read_bytes(), "image/svg+xml")
                else:  # exe PyInstaller senza assets/: icona embedded
                    self._send(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100" height="100" fill="#fff"/><path d="M15 15 L50 85 L85 15" fill="none" stroke="#000" stroke-width="12"/></svg>', "image/svg+xml")
            elif parsed.path.startswith(("/api/v2/", "/v1/")):
                from .api import dispatch
                code, obj = dispatch("GET", parsed.path)
                self._json(obj, code)
            elif parsed.path == "/api/health":
                from . import __version__
                from .tts import backend_status, TTSConfig
                self._json({"ok": True, "version": __version__,
                            "tts": backend_status(
                                TTSConfig.from_settings(load_settings()))})
            elif parsed.path == "/api/search":
                params = parse_qs(parsed.query)
                q = params.get("q", [""])[0]
                try:
                    s = load_settings()
                    deep_param = params.get("deep", [None])[0]
                    deep = (s.deep_search if deep_param is None
                            else deep_param not in ("0", "false", "off"))
                    from .query import analyze_query
                    analysis = analyze_query(
                        q, max_variants=s.max_variants)
                    results = rank(search(q, limit=24, sites=s.providers,
                                          deep=deep,
                                          max_variants=s.max_variants,
                                          analysis=analysis),
                                   q, refresh_agent(),
                                   engine=s.scoring_engine)
                    if use_vision:
                        from .vision import enrich_results
                        enrich_results(results, query=q)
                        results = rank(results, q, agent(), engine=s.scoring_engine)
                    from .advanced_search import (extended_search_plan,
                                                  rerank_results)
                    payload, rerank_meta = rerank_results(
                        _payload(results), q)
                    LAST_RESULTS.clear(); LAST_RESULTS.extend(payload)
                    self._json({"query": q, "deep": deep,
                                "analysis": analysis.to_dict(),
                                "search_plan": extended_search_plan(
                                    q, providers=s.providers),
                                "rerank": rerank_meta,
                                "results": payload})
                except Exception as exc:
                    self._json({"error": str(exc), "results": []}, 500)
            elif parsed.path == "/api/keywords":
                q = parse_qs(parsed.query).get("q", [""])[0]
                from .query import analyze_query, build_search_plan
                analysis = analyze_query(q)
                self._json({"analysis": analysis.to_dict(),
                            "plan": [p.to_dict() for p in
                                     build_search_plan(analysis)]})
            elif parsed.path in ("/api/stats", "/api/rl"):
                self._json(refresh_agent().stats())
            elif parsed.path == "/api/rl/advanced":
                self._json(ensemble().stats())
            elif parsed.path == "/api/search/expanded":
                from .provider_registry import search_expanded
                params = parse_qs(parsed.query)
                try:
                    payload = search_expanded(
                        params.get("q", [""])[0],
                        pages=int(params.get("pages", [3])[0] or 3),
                        per_page=int(params.get("per_page", [20])[0] or 20))
                    LAST_RESULTS.clear()
                    LAST_RESULTS.extend(payload["results"])
                    self._json(payload)
                except Exception as exc:
                    self._json({"error": str(exc), "results": []}, 500)
            elif parsed.path == "/api/providers/registry":
                from .provider_registry import registry
                self._json(registry())
            elif parsed.path == "/api/features/catalog":
                from .feature_catalog import catalog
                self._json(catalog())
            elif parsed.path == "/api/composite/info":
                self._json({
                    "crate": "rust/vtool-composite",
                    "engine": "Rust 100% originale MIT, zero dipendenze core",
                    "nodes": ["source", "effect", "transform3d", "blend",
                              "mask", "output"],
                    "effects": ["blur", "bloom", "glow", "chromatic",
                                "vignette", "grade", "sharpen", "pixelate",
                                "invert", "grayscale", "sepia", "posterize",
                                "edge", "hue-rotate"],
                    "timeline": "keyframe+easing su x/y/z/scale/rotation/"
                                "rot_x/rot_y/opacity",
                    "render": "PPM/PNG CPU testato; wgpu-ready, GPU reale planned",
                    "profiles": ["windows", "linux", "raspberry", "vm",
                                 "mini", "psp-lite (non testato su PSP)"],
                    "license_note": "Venturi GPL-3.0 solo ispirazione "
                                    "concettuale; nessun codice copiato."})
            elif parsed.path == "/api/search/plan":
                from .advanced_search import extended_search_plan
                q = parse_qs(parsed.query).get("q", [""])[0]
                self._json(extended_search_plan(
                    q, providers=load_settings().providers))
            elif parsed.path == "/api/settings":
                self._json(load_settings().to_dict())
            elif parsed.path == "/api/images":
                q = parse_qs(parsed.query).get("q", [""])[0]
                try:
                    from .images import search_images, rank_images
                    images, errors = search_images(q, limit=24)
                    ag = refresh_agent()
                    predict = getattr(ag, "predict_features", None)
                    images = rank_images(images, q, agent_predict=predict)
                    self._json({"query": q, "errors": errors,
                                "results": [i.to_dict() for i in images]})
                except Exception as exc:
                    self._json({"error": str(exc), "results": []}, 500)
            elif parsed.path == "/api/settings/extended":
                from .settings_schema import load_extended, search_schema
                q = parse_qs(parsed.query).get("q", [""])[0]
                self._json(search_schema(q) if q else load_extended())
            elif parsed.path == "/api/hardware/profiles":
                from .hardware_profiles import profiles_payload
                params = parse_qs(parsed.query)
                self._json(profiles_payload(
                    float(params.get("params_b", [8])[0] or 8),
                    int(params.get("context", [8192])[0] or 8192),
                    params.get("format", ["gguf"])[0]))
            elif parsed.path == "/api/models/local":
                from .hardware_profiles import auto_tune
                from .local_llm import DEFAULT_MODELS
                profile = parse_qs(parsed.query).get(
                    "profile", ["12gb-vram"])[0]
                self._json({"models": [
                    {**m, "tune": auto_tune(m["params_b"], profile,
                                            vision=m["kind"] == "vision")}
                    for m in DEFAULT_MODELS],
                    "note": "Modelli scelti dall'utente, nessun "
                            "download automatico."})
            elif parsed.path == "/api/music/catalog":
                from .music_reco import (MusicRecommender,
                                         catalog_from_library)
                from .music_player import LIBRARY
                params = parse_qs(parsed.query)
                q = params.get("q", [""])[0].lower()
                lang = params.get("language", [""])[0]
                reco = MusicRecommender()
                library = catalog_from_library(
                    [vars(t) for t in LIBRARY.tracks.values()])
                catalog = library + reco.catalog
                if q:
                    catalog = [t for t in catalog if q in
                               (t["title"] + " " + t["artist"] + " "
                                + t["genre"]).lower()]
                if lang:
                    catalog = [t for t in catalog
                               if t["language"] == lang]
                self._json({"tracks": catalog[:240],
                            "total": len(catalog),
                            "library_count": len(library),
                            "languages": sorted({t["language"]
                                                 for t in reco.catalog}),
                            "schema_note": "Metadati soltanto per il "
                            "catalogo seed; audio solo da libreria "
                            "utente/diritti."})
            elif parsed.path == "/api/music/library":
                from .music_player import LIBRARY
                self._json({"tracks": [vars(t) for t in
                                       LIBRARY.tracks.values()],
                            "state": LIBRARY.state(),
                            "playlists": LIBRARY.playlists})
            elif parsed.path == "/api/music/file":
                from pathlib import Path as _P
                from .music_player import LIBRARY
                track_id = parse_qs(parsed.query).get("id", [""])[0]
                track = LIBRARY.tracks.get(track_id)
                target = _P(track.path).expanduser() if track else None
                if target and target.is_file():
                    ctype = {".mp3": "audio/mpeg", ".flac": "audio/flac",
                             ".wav": "audio/wav", ".ogg": "audio/ogg",
                             ".m4a": "audio/mp4", ".opus": "audio/opus",
                             ".aac": "audio/aac"}.get(
                                 target.suffix.lower(),
                                 "application/octet-stream")
                    self._send(target.read_bytes(), ctype)
                else:
                    self._json({"error": "brano non in libreria locale"},
                               404)
            elif parsed.path == "/api/party/state":
                from .party_codes import PARTIES
                self._json(PARTIES.get(
                    parse_qs(parsed.query).get("code", [""])[0]))
            elif parsed.path == "/api/profiles":
                self._json({"active": get_active_profile(),
                            "profiles": list_profiles()})
            elif parsed.path == "/api/export":
                import tempfile, os
                fd, tmp = tempfile.mkstemp(suffix=".json")
                os.close(fd)
                info = (agent().export_state(tmp) if hasattr(agent(), 'export_state')
                        else ContextualBandit().export_state(tmp))
                body = open(tmp, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Disposition",
                                 f'attachment; filename="vtool-rl-'
                                 f'{info["profile"]}.json"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                data = {}
            if self.path.startswith(("/api/v2/", "/v1/")):
                from .api import dispatch
                code, obj = dispatch("POST", self.path, data)
                self._json(obj, code)
            elif self.path in ("/api/tts/plan", "/api/tts"):
                from .tts import TTSConfig, speech_plan, synthesize
                cfg = TTSConfig.from_settings(load_settings())
                if self.path == "/api/tts/plan":
                    self._json(speech_plan(data.get("text", ""), cfg))
                else:
                    self._json(synthesize(data.get("text", ""), cfg=cfg))
            elif self.path == "/api/tools/subtitles":
                from .tools_extra import convert_subtitles
                self._json(convert_subtitles(data.get("text", ""),
                           data.get("format", "vtt"),
                           int(data.get("shift_ms") or 0)))
            elif self.path == "/api/settings/extended":
                from .settings_schema import save_extended
                self._json(save_extended(data.get("values") or data))
            elif self.path == "/api/chatbot/intent":
                from .chat_torch import predict_intent
                self._json(predict_intent(str(data.get("text", ""))))
            elif self.path == "/api/chatbot":
                from .local_llm import LocalLLMConfig, chat
                cfg = LocalLLMConfig.from_payload(data.get("config"))
                messages = data.get("messages") or [
                    {"role": "user", "content": data.get("message", "")}]
                # Music help intent: photo/text song identification.
                last = str(messages[-1].get("content") or "") \
                    if messages else ""
                if data.get("identify") or any(k in last.lower() for k in
                        ("che brano", "che canzone", "trova il brano",
                         "non riesco ad ascoltare", "identify song")):
                    from .music_identify import identify_song
                    found = identify_song(
                        image_b64=data.get("image_b64", ""),
                        text=data.get("ocr_text", ""),
                        description=last)
                    lines = [found["verdict"]]
                    for c in found["candidates"][:5]:
                        lines.append(
                            f"- {c['artist']} — {c['title']} "
                            f"({c['genre']}, {c['language'].upper()}, "
                            f"match {c['match_score']:.0%})"
                            + (" [in libreria: puoi ascoltarlo offline]"
                               if c["in_library"] else ""))
                    if found["lens_note"]:
                        lines.append(found["lens_note"])
                    self._json({"ok": True, "answer": "\n".join(lines),
                                "source": "music-identify",
                                "identify": found, "citations": []})
                else:
                    self._json(chat(messages, config=cfg,
                                    rag_results=LAST_RESULTS,
                                    system=data.get("system") or
                                    "Sei VTool AI, assistente locale "
                                    "italiano, conciso e onesto. Aiuti "
                                    "anche a trovare brani da foto/"
                                    "descrizione."))
            elif self.path == "/api/chatbot/video-plan":
                from .local_llm import plan_video_chunks
                self._json(plan_video_chunks(
                    float(data.get("duration_s") or 0),
                    profile=str(data.get("profile") or "12gb-vram")))
            elif self.path == "/api/party/create":
                from .party_codes import PARTIES
                self._json(PARTIES.create(data.get("host") or "Host",
                                          data.get("title") or ""))
            elif self.path == "/api/party/join":
                from .party_codes import PARTIES
                self._json(PARTIES.join(data.get("code") or "",
                                        data.get("nickname") or "Guest"))
            elif self.path == "/api/party/chat":
                from .party_codes import PARTIES
                self._json(PARTIES.chat(data.get("code") or "",
                                        data.get("nickname") or "Guest",
                                        data.get("text") or ""))
            elif self.path == "/api/party/control":
                from .party_codes import PARTIES
                self._json(PARTIES.control(
                    data.get("code") or "", data.get("action") or "",
                    float(data.get("position_s") or 0)))
            elif self.path == "/api/music/recommend":
                from .music_reco import MusicRecommender
                self._json(MusicRecommender().recommend(
                    liked_ids=data.get("liked_ids") or [],
                    disliked_ids=data.get("disliked_ids") or [],
                    language=data.get("language") or None,
                    genre=data.get("genre") or None,
                    limit=int(data.get("limit") or 20)))
            elif self.path == "/api/music/feedback":
                from .music_reco import MusicRecommender
                self._json(MusicRecommender().feedback(
                    str(data.get("track_id") or ""),
                    str(data.get("event") or "play")))
            elif self.path == "/api/music/identify":
                from .music_identify import identify_song
                self._json(identify_song(
                    image_b64=data.get("image_b64", ""),
                    text=data.get("text", ""),
                    description=data.get("description", "")))
            elif self.path == "/api/music/cache":
                from pathlib import Path as _P
                from .music_player import LIBRARY
                from .settings_schema import load_extended, save_extended
                cache_dir = str(data.get("cache_dir") or
                                load_extended()["values"].get(
                                    "music_cache_dir")
                                or "~/Documents/VTool/media")
                target = _P(cache_dir).expanduser()
                created = False
                if data.get("create"):
                    target.mkdir(parents=True, exist_ok=True)
                    created = True
                save_extended({"music_cache_dir": cache_dir})
                imported = LIBRARY.import_dirs([str(target)]) \
                    if target.is_dir() else {"imported": 0}
                self._json({"ok": True, "cache_dir": str(target),
                            "exists": target.is_dir(), "created": created,
                            "imported": imported.get("imported", 0),
                            "library": len(LIBRARY.tracks),
                            "note": "Cache offline solo per contenuti "
                                    "con diritti/utente."})
            elif self.path == "/api/music/scan":
                from .music_player import LIBRARY
                dirs = data.get("dirs") or []
                if isinstance(dirs, str):
                    dirs = [d.strip() for d in dirs.split(";") if d.strip()]
                self._json(LIBRARY.import_dirs(dirs))
            elif self.path == "/api/settings":
                self._json(update_settings(data).to_dict())
                refresh_agent()
            elif self.path == "/api/images/download":
                try:
                    from .images import ImageResult, download_image
                    img = ImageResult(**{k: v for k, v in data.items()
                                         if k in ImageResult.__dataclass_fields__})
                    path = download_image(img, out_dir + "/images")
                    self._json({"ok": True, "path": str(path)})
                except Exception as exc:
                    self._json({"ok": False, "error": str(exc)}, 500)
            elif self.path == "/api/download":
                try:
                    s = load_settings()
                    res = download(data.get("url", ""), out_dir=out_dir,
                                   quality=data.get("quality", "best"),
                                   allow_8k=s.beta_8k, verify=s.beta_8k)
                    if data.get("state"):
                        ag = refresh_agent()
                        if hasattr(ag, "update_features"):
                            ag.update_features(data.get("features") or [],
                                               event="download")
                        else:
                            ag.update(data["state"], event="download",
                                      features=data.get("features"),
                                      duration=data.get("duration"))
                    self._json({"ok": True, **res})
                except Exception as exc:
                    self._json({"ok": False, "error": str(exc)}, 500)
            elif self.path == "/api/rl/feedback":
                self._json(ensemble().feedback(
                    data.get("features") or [],
                    event=data.get("event") or "like",
                    reward=data.get("reward"),
                    state=data.get("state") or "web"))
            elif self.path == "/api/feedback":
                state = data.get("state") or "web"
                event = data.get("event") or (
                    "like" if float(data.get("reward", 0)) > 0 else "dislike")
                channel = data.get("channel") or ""
                ag = refresh_agent()
                if event == "block_channel" and hasattr(ag, "block_channel"):
                    ag.block_channel(channel)
                elif event == "favorite" and hasattr(ag, "favorite_channel"):
                    ag.favorite_channel(channel)
                if hasattr(ag, "update_features"):
                    q = ag.update_features(data.get("features") or [],
                                           event=event)
                else:
                    q = ag.update(state, event=event,
                                  features=data.get("features"),
                                  watch_seconds=data.get("watch_seconds"),
                                  duration=data.get("duration"))
                self._json({"ok": True, "q": q, "event": event})
            elif self.path == "/api/profiles":
                action = data.get("action", "use")
                name = data.get("name", "default")
                if action == "create":
                    create_profile(name)
                else:
                    set_active_profile(name)
                state["agent"] = ContextualBandit(profile=get_active_profile())
                refresh_agent()
                self._json({"ok": True, "active": get_active_profile(),
                            "profiles": list_profiles()})
            elif self.path == "/api/intensity":
                ag = refresh_agent()
                value = float(data.get("value", 1.0))
                update_settings({"training_intensity": value})
                self._json({"ok": True, "intensity":
                            ag.set_intensity(value)
                            if hasattr(ag, "set_intensity") else value})
            elif self.path in ("/api/lens", "/api/chat", "/api/video"):
                try:
                    from .lens import analyze_image, chat_about_image
                    if self.path == "/api/video":
                        import base64
                        raw = base64.b64decode(data.get("video_b64", ""))
                        if len(raw) > 80_000_000:
                            raise ValueError("video troppo grande (max 80 MB)")
                        from .video_analysis import analyze_video
                        result = analyze_video(raw, filename=data.get(
                            "filename", "video.mp4"))
                        queries = result.get("search_queries") or []
                        if queries:
                            first = queries[0]
                            result["search_query"] = (
                                first.get("query") if isinstance(first, dict)
                                else str(first))
                        self._json(result)
                    elif self.path == "/api/lens":
                        import base64
                        raw = base64.b64decode(data.get("image_b64", ""))
                        if len(raw) > 12_000_000:
                            raise ValueError("immagine troppo grande (max 12 MB)")
                        try:
                            from .enhance import prepare_for_analysis
                            enhanced = prepare_for_analysis(raw)
                            raw = enhanced.png_bytes
                        except Exception:
                            enhanced = None
                        result = analyze_image(raw, ocr=True)
                        if enhanced:
                            result["enhance"] = enhanced.report
                        queries = result.get("search_queries") or []
                        if queries:
                            first = queries[0]
                            result["search_query"] = (
                                first.get("query") if isinstance(first, dict)
                                else str(first))
                        self._json(result)
                    else:
                        lens = data.get("lens") or {}
                        if data.get("rag") or LAST_RESULTS:
                            from .rag_chat import rag_answer
                            self._json(rag_answer(data.get("question",""),LAST_RESULTS,lens)); return
                        if lens.get("kind") == "video" or "frames" in lens:
                            from .video_analysis import chat_about_video
                            self._json(chat_about_video(
                                lens, data.get("question", "")))
                        else:
                            self._json(chat_about_image(
                                lens, data.get("question", "")))
                except Exception as exc:
                    self._json({"error": str(exc)}, 500)
            elif self.path == "/api/reset":
                (agent().reset_learning() if hasattr(agent(), 'reset_learning')
                 else ContextualBandit().reset_learning())
                self._json({"ok": True})
            else:
                self._json({"error": "not found"}, 404)

    return Handler


def serve(port: int = 8765, out_dir: str = "downloads",
          use_vision: bool = False) -> None:
    bandit = ContextualBandit()
    server = ThreadingHTTPServer(("127.0.0.1", port),
                                 make_handler(bandit, out_dir, use_vision))
    print(f"VTool web su http://127.0.0.1:{port}  (Ctrl+C per uscire)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
