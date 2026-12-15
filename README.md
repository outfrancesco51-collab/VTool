# VTool 🎬🤖

**VTool it's an open source AI video finder and downloader**: scrivi il nome di una persona, di un canale o le parole chiave di un video (per esempio `video ep 3`) e VTool cerca su più siti, trova canale e video corrispondenti, li classifica con l'intelligenza artificiale e li scarica.

![Python](https://img.shields.io/badge/Python-3.11+-black)
![AI](https://img.shields.io/badge/AI-RL%20%2B%20OpenCV%20%2B%20YOLOv5-black)
![UI](https://img.shields.io/badge/UI-Web%20moderna-black)
![License](https://img.shields.io/badge/License-MIT-black)

> ⚖️ **Nota legale:** scarica solo contenuti di cui hai i diritti o con licenza libera (Creative Commons, pubblico dominio, tuoi contenuti), rispettando i Termini di Servizio dei siti e il copyright. VTool è uno strumento generico, come un browser.

---

## 🆕 Novità v0.4.1 — Rilevamento avanzato parole chiave e ricerca approfondita

La query non viene più cercata "così com'è": viene **capita** (`vtool/query.py`) e poi cercata in profondità su più passate.

- 🔑 **Analisi query**: normalizzazione (accenti, trattini/underscore come separatori, camelCase: `video-gattini` → `video gattini`, `AmongUs` → `among us`), stopword IT/EN, stemming leggero (`gattini`/`gatto` → `gatt`), **sinonimi e traduzioni IT↔EN** (`gattini` → `kittens/cats`, `cane` → `dog`, `città` → `city`, dizionario estendibile)
- 🎮📍 **Entità e intenti**: giochi/franchise noti (Among Us, Minecraft, ETS2…), città/luoghi (`Lyon`/`Lione`, `Milano`/`Milan`…), persona/canale candidata, episodio/parte/stagione (`ep 3`, `parte 2`, `s01e02`), anno, qualità (`4k`, `hd`), lingua, tipo contenuto (tutorial, gameplay, trailer, live, shorts, compilation…)
- ✏️ **Correzione typo** con edit distance contro vocabolario noto (`amongs us gattni` → `among us gatti`)
- 🔎 **Ricerca approfondita multi-pass** (default attiva, `--deep`/`--no-deep`, toggle in Web UI e Settings `deep_search`/`max_variants`): pass 1 query originale su tutti i provider → pass 2 varianti espanse (tradotte, sinonimi, frase esatta) → pass 3 entità/canale → pass 4 correlati dai migliori risultati; fusione **reciprocal rank fusion** pesata per pass/provider, deduplicazione, early stop se il pass 1 è già eccellente
- 🎯 **Metadati di match** su ogni risultato (`matched_keywords`, `matched_entities`, `intent_match`) con bonus di scoring piccolo e preciso: premia chi contiene davvero entità e keyword espanse; chip 🔑/🎮/📍 e varianti usate visibili nella Web UI

### Esempi

```bash
python -m vtool keywords "Lyon among us"
# Entità: gioco=Among Us, città=Lyon
# Varianti: "Lyon among us" -> "Among Us Lyon" -> "Among Us" -> "Lyon"

python -m vtool keywords "video-gattini"
# Parole chiave: video, gattini · Sinonimi: gattini -> kittens, cats
# Varianti: "video-gattini" -> "video kittens" -> "kittens video"

python -m vtool search "Lyon among us" --explain-query
python -m vtool search "video-gattini" --deep          # multi-pass (default)
python -m vtool search "video-gattini" --no-deep       # singola passata
python -m vtool settings set deep_search=true max_variants=8
python -m vtool images "gattini"   # stessa analisi anche per le immagini
```


## 🆕 Novità v0.4.0

- 🌍 **Ricerca oltre YouTube**: provider reali e separati (`vtool/providers.py`) — **YouTube** e **SoundCloud** via yt-dlp, **Dailymotion** (API pubblica), **Internet Archive** (advancedsearch), **Wikimedia Commons** (API); Vimeo/Twitch/TikTok e centinaia di altri siti via URL diretto. Aggregazione, deduplicazione, un provider in errore non blocca gli altri. CLI: `--sites youtube,dailymotion,archive,commons,soundcloud`
- 🖼️ **Ricerca immagini** (`vtool/images.py`): nome di persona o soggetto su **Wikimedia Commons** e **Openverse**, ranking RL + **analisi pixel OpenCV** (istogrammi, edge density Canny, nitidezza Laplaciano, colori dominanti k-means, saliency, volti presenti senza identificazione, oggetti YOLOv5). Comando `images` e scheda Immagini nella UI
- ⚙️ **Impostazioni complete** (`vtool/settings.py`, `~/.vtool/settings.json`): pannello Settings nella Web UI con toggle per **anteprime inline** (bottone Anteprima sulle card, attivabile/disattivabile), **scoring beta**, **8K beta**, **motore AI RL/DRL/PPO**, provider attivi, intensità training, blur volti. CLI: `settings show` / `settings set scoring_engine=beta beta_8k=true`
- 🧪 **Scoring beta più preciso** (`vtool/scoring.py`): BM25 sul corpus, embedding testuali hashing-trick 256d + cosine, cross-feature query×canale/piattaforma/durata, calibrazione sigmoidale, bonus di incertezza esplorativo; confronto A/B stable/beta in `--explain`
- 📺 **Download 8K beta** (`vtool/quality.py`): qualità 4320p quando la sorgente la offre davvero, con **verifica OpenCV post-download** (risoluzione reale, frame campione, sospetto upscale da bitrate/nitidezza/alta frequenza, badge "8K reale"/"8K sospetto upscale"). Non crea 8K dal nulla: un upscale non aggiunge dettaglio
- 🧠 **DRL e PPO alternativi** (`vtool/drl.py`): Deep Q-Network (MLP numpy con backprop manuale, replay, target network) e PPO actor-critic (clipping, GAE) scritti da zero, selezionabili nelle impostazioni o con `--engine drl|ppo`; stato separato per profilo+motore, export/import con checksum; senza numpy, fallback automatico al RL tabulare
- 🖥️ **UI avanzata a schede**: Video / Immagini / Profili / Statistiche (grafico distribuzione score, coda download) / Impostazioni
- 🗓️ **Aggiornamenti programmati**: ogni **giovedì alle 14:30** (Europe/Rome) è previsto un controllo/aggiornamento del progetto lato assistente; le release GitHub restano automatiche a ogni push verde su `main` con tag `v0.4.<run>`

### Nuovi comandi v0.4

```bash
python -m vtool search "video ep 3" --sites youtube,dailymotion,archive,commons
python -m vtool search "nome persona" --scoring beta --engine ppo --explain
python -m vtool images "nome persona" --pick
python -m vtool images "camion rosso" --sources commons,openverse
python -m vtool settings show
python -m vtool settings set scoring_engine=beta beta_8k=true rl_engine=drl
python -m vtool download <url> --quality 8k --beta-8k
python -m vtool stats --engine ppo
```

### Architettura v0.4 (moduli)

```
query ─► providers.py ─► core.py ─► scoring.py (stable|beta) ─► ranking
         YT/Dailymotion/   dedup     BM25+embedding+cross       │
         Archive/Commons/            feature+sigmoid+UCB        ▼
         SoundCloud                                  rl.py | drl.py (DQN/PPO)
immagini ─► images.py (Commons/Openverse + pixel OpenCV) ─► ranking RL
download ─► core.download (fino a 8K beta) ─► quality.py verifica OpenCV
settings.py ─► ~/.vtool/settings.json ─► CLI + Web UI (schede/settings)
vision.py ─► OpenCV/YOLOv5 scena, volti presenti, oggetti COCO
```

| Modulo | Ruolo |
|---|---|
| `vtool/query.py` | Rilevamento parole chiave, entità/intenti, espansione, piano multi-pass RRF |
| `vtool/providers.py` | Provider ricerca video multi-sito con parser API |
| `vtool/scoring.py` | Scoring beta BM25/embedding/cross-feature |
| `vtool/images.py` | Ricerca immagini + analisi pixel OpenCV |
| `vtool/drl.py` | Agenti DQN e PPO in numpy puro |
| `vtool/settings.py` | Impostazioni persistite e validate |
| `vtool/quality.py` | Verifica 8K/upscale con OpenCV |


## 🆕 Novità v0.3.0

- 🚀 **Release automatiche**: a ogni push su `main`, dopo i test verdi su Linux/Windows, GitHub Actions crea una Release con tag incrementale `v0.4.<run>`, note generate dai commit e asset ZIP
- 🎬 **Anteprima video inline** nella Web UI: modale con player YouTube (youtube-nocookie) o `<video>` per stream diretti, hover sulle thumbnail
- 👤 **Volti e scena (OpenCV + YOLOv5)**: se c'è una faccia viene isolata come regione e usata come ancora per descrivere la scena ("persona in primo piano con laptop e tazza") e rilevare gli oggetti intorno. **Mai riconoscimento o identificazione**: solo presenza e contesto, con blur privacy opzionale
- 🧠 **Profili RL multipli**: gusti separati per contesto (`default`, `musica`, `gaming`…) in `~/.vtool/profiles/`
- 💾 **Export/import stato RL** con checksum SHA-256 e fusione opzionale
- 🎛️ **Feedback molto più influenti**: 👍👎⭐🎯⚡🐌🚫 con update online immediato, replay prioritario e intensità training regolabile 0.1x–5x
- 🧮 **Scoring matematico rigoroso** con scomposizione trasparente (`--explain`, dettagli in UI)
- ⌨️ **Nuovi comandi**: `profiles`, `export-rl`, `import-rl`, `train`, `scene`, `preview`

## 🧮 Matematica dello scoring

Ogni risultato riceve uno score finale in **[0, 1]**:

```
score = clamp( Σ wᵢ·xᵢ + adj_canale , 0, 1 )

x_testo      = 0.6·fuzzy(query,titolo,canale) + 0.4·TF-IDF(query,doc)
x_canale     = fuzzy(query, canale)
x_popolarita = log10(views+1) / 7                      (10M views = 1)
x_recency    = exp(-età_giorni / 365)                 (decadimento exp)
x_durata     = exp(-(log10(durata+1)-log10(601))²/1.2) (gaussiana, ~10min)
x_visione    = segnale OpenCV/YOLOv5 + scena/volti
x_rl         = (tanh(Q(contesto) + 0.5·w·feature) + 1) / 2

pesi w: testo .38 · canale .14 · popolarità .10 · recency .08
        durata .08 · visione .10 · RL .12        (somma = 1.00)
adj_canale: -0.50 canale bloccato 🚫 · +0.05 canale preferito ⭐
```

Reward dei feedback (shaping, clamp [-3, +3]): 🎯 perfect **+2.2**,
⭐ favorite **+2.0**, ⚡ more-like-this **+1.6**, download **+1.4**,
👍 like **+1.2**, open **+0.3**, skip **-0.4**, 🐌 too-long **-0.8**,
👎 dislike **-1.5**, 🚫 block-channel **-2.0**, più bonus tempo di
visione. L'update è online e immediato (learning rate × intensità),
con experience replay prioritario (priorità ∝ |reward|).

## 🏗️ Architettura v0.3 (flusso dati)

```
 query ─► core.search ─► risultati ─► vision (thumbnail: qualità,
   │        yt-dlp multi-sito           YOLO multi-scala, facce/scena)
   │                                     │
   │                                     ▼
   │                              core.mathematical_score
   │                              TF-IDF+fuzzy, pop, recency,
   │                              durata gaussiana, visione, RL
   │                                     │
   ▼                                     ▼
 CLI/Web ◄── ranking + scomposizione ── rl.ContextualBandit
   │            anteprima inline          profili multipli
   └─ feedback 👍👎⭐🚫🎯🐌⚡ ─► update online + replay prioritario
                                  export/import JSON + SHA-256
 push main ─► Actions: test Linux/Windows ─► Release v0.3.<run> + ZIP
```

## ⌨️ Nuovi comandi v0.3

```bash
python -m vtool profiles list
python -m vtool profiles create musica
python -m vtool profiles use gaming
python -m vtool search "video ep 3" --explain --profile musica
python -m vtool train "truck simulator" --intensity 2.5 --vision
python -m vtool scene "https://…/thumbnail.jpg" --query camion
python -m vtool scene video.mp4 --json
python -m vtool preview "nome persona"
python -m vtool export-rl backup-rl.json
python -m vtool import-rl backup-rl.json --merge
```

---

## ✨ Funzionalità

- 🔎 **Ricerca intelligente multi-sito** basata su [yt-dlp](https://github.com/yt-dlp/yt-dlp): ricerca testuale su YouTube e risoluzione diretta di URL di centinaia di siti (Vimeo, Twitch, TikTok, Dailymotion, archive.org, emittenti TV…)
- 📺 **Trova il canale**: dal nome di una persona individua il canale più probabile e i suoi video recenti
- 🧠 **Ranking con Reinforcement Learning complesso**: fuzzy matching su titolo/canale + agente RL ibrido (Q-learning contestuale + generalizzazione lineare + experience replay) che **impara dai tuoi feedback** — download, 👍/👎, tempo di visione — e riordina i risultati secondo i tuoi gusti
- 👁️ **Visione artificiale OpenCV + YOLOv5** (opzionale): preprocessing CLAHE, qualità immagine (nitidezza, bordi, colori dominanti), detection multi-scala con NMS, rilevanza rispetto alla query (cerchi "camion"? salgono le thumbnail con camion), analisi di frame campionati da video. **Nessun riconoscimento facciale**, nessuna identificazione di persone: solo oggetti generici COCO
- 🌐 **Interfaccia web moderna** dark glassmorphism: gradienti animati, suggerimenti e cronologia ricerche, filtri piattaforma/durata, ordinamento, card con badge AI score / bonus RL / detection YOLO, pannello statistiche dell'agente in tempo reale
- ⬇️ **Download flessibile**: qualità fino a 1080p+, solo audio MP3, sottotitoli IT/EN, playlist/canali interi con limite
- 🩺 **Doctor e Stats**: diagnostica dipendenze e statistiche complete dell'agente RL

## 🏗️ Architettura

```
┌─────────────┐   query    ┌──────────────────────────────────────┐
│  CLI / Web  │ ─────────► │ core.py — ricerca multi-sito yt-dlp  │
│  (web.py)   │            │ aggregazione, dedup, fuzzy matching  │
└──────┬──────┘            └──────────────┬───────────────────────┘
       │ feedback                         │ risultati + metadati
       │ (download, 👍/👎)                ▼
       │                   ┌──────────────────────────────────────┐
       └─────────────────► │ rl.py — agente RL ibrido             │
                           │ Q-learning + pesi lineari + replay   │
                           │ stato JSON locale ~/.vtool/          │
                           └──────────────┬───────────────────────┘
                                          │ bonus di ranking
                           ┌──────────────▼───────────────────────┐
                           │ vision.py — OpenCV + YOLOv5          │
                           │ CLAHE, qualità, detection multi-     │
                           │ scala + NMS, rilevanza query, cache  │
                           └──────────────────────────────────────┘
```

| Modulo | Ruolo |
|---|---|
| `vtool/core.py` | Ricerca, fuzzy matching, ranking, download |
| `vtool/rl.py` | Agente RL: feature, Q-learning, replay, reward shaping |
| `vtool/vision.py` | OpenCV + YOLOv5: preprocessing, detection, frame |
| `vtool/web.py` | Interfaccia web moderna (solo stdlib) |
| `vtool/cli.py` | Comandi da terminale |

## 🚀 Installazione

Requisiti: **Python 3.11+** e [ffmpeg](https://ffmpeg.org/) (per unire audio/video e convertire in MP3).

### Windows

```powershell
git clone https://github.com/outfrancesco51-collab/VTool.git
cd VTool
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Linux / macOS

```bash
git clone https://github.com/outfrancesco51-collab/VTool.git
cd VTool
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Visione artificiale (opzionale, pesante)

```bash
pip install opencv-python numpy torch
```

Senza queste librerie VTool funziona comunque in modalità testuale completa. Con una GPU NVIDIA, YOLOv5 la usa automaticamente.

## 🎮 Come eseguire il progetto

Tutti i comandi si lanciano dalla cartella del progetto, con l'ambiente virtuale attivo:

```bash
python -m vtool --help        # aiuto generale
python -m vtool doctor        # verifica installazione e dipendenze
```

### 🔎 Ricerca per parole chiave o persona

```bash
# Parole chiave, anche episodi: il numero viene riconosciuto
python -m vtool search "video ep 3"

# Nome di una persona/canale, con scelta interattiva del download
python -m vtool search "nome persona" --pick

# Più risultati, ordinati per visualizzazioni
python -m vtool search "truck simulator" --limit 30 --sort views

# Con analisi visiva OpenCV/YOLOv5 delle thumbnail
python -m vtool search "camion in autostrada" --vision --vision-items 15
```

### 📺 Trova canale e video di una persona

```bash
python -m vtool channel "nome canale"
python -m vtool channel "nome canale" --limit 20
```

### ⬇️ Download diretto da URL

```bash
# Qualsiasi sito supportato da yt-dlp
python -m vtool download <url> --quality 720 --subtitles

# Solo audio MP3
python -m vtool download <url> --audio

# Canale/playlist: primi 10 video
python -m vtool download <url-canale> --playlist-limit 10

# Cartella di destinazione personalizzata
python -m vtool download <url> --out D:\Video
```

### 🌐 Interfaccia web moderna

```bash
python -m vtool web                 # http://127.0.0.1:8765
python -m vtool web --vision        # con badge YOLOv5 sulle card
python -m vtool web --port 9000     # porta personalizzata
```

Apri l'indirizzo nel browser: ricerca con suggerimenti, filtri, card animate con AI score, download e feedback 👍/👎 che addestrano l'agente RL in tempo reale.

### 🧠 Statistiche dell'agente RL

```bash
python -m vtool stats         # contesti appresi, reward media, pesi…
python -m vtool stats --json  # output JSON per script
```

## 🧠 Come funziona l'agente RL

L'agente (`vtool/rl.py`, zero dipendenze) combina tre meccanismi:

1. **Q-learning contestuale** — ogni risultato viene discretizzato in un contesto (`match:alto|pop:virale|dur:media|chan:alto|eta:nuovo|vis:forte|youtube`) e l'agente impara il valore di ogni contesto dai tuoi feedback, con learning rate adattivo che decade con le visite.
2. **Generalizzazione lineare** — un vettore di feature continuo (match testuale, canale, popolarità logaritmica, durata, recency, segnale visivo, detection) viene pesato da coefficienti appresi via gradient descent: l'agente generalizza anche a contesti mai visti identici.
3. **Experience replay** — le esperienze finiscono in un buffer circolare (2000) e vengono rigiocate in mini-batch per consolidare l'apprendimento.

**Reward shaping:** download `+1.0`, 👍 `+0.5`, apertura `+0.25`, salto `−0.3`, 👎 `−1.0`, più bonus se dichiari di aver guardato gran parte del video. **Esplorazione** epsilon-greedy con decay: all'inizio esplora, col tempo sfrutta ciò che ha imparato. Lo stato vive in `~/.vtool/rl_state.json` (versionato, migrazione automatica): nessun cloud, i tuoi gusti restano sul tuo computer. Per azzerare l'apprendimento, elimina quel file.

## 👁️ Come funziona la visione OpenCV + YOLOv5

La pipeline (`vtool/vision.py`) analizza thumbnail e frame:

1. **Preprocessing OpenCV**: letterbox 640px, CLAHE sul canale L (contrasto locale), nitidezza (varianza del Laplaciano), densità bordi (Canny), luminosità/saturazione/contrasto, colori dominanti via k-means, scene score complessivo.
2. **YOLOv5 multi-scala**: inferenza a 640 e 320 px, fusione con Non-Maximum Suppression, classi COCO con confidenza e bounding box.
3. **Rilevanza alla query**: parole italiane/inglesi mappate a classi COCO (`camion→truck`, `persona→person`, `cane→dog`…).
4. **Frame campionati**: `analyze_video_frames()` campiona frame da video locali o URL diretti e aggrega detection e qualità nel tempo.
5. **Cache** in memoria: ricerche ripetute non rianalizzano le stesse thumbnail.

> 🔒 **Privacy:** nessun riconoscimento facciale, nessuna identificazione di persone. YOLOv5 rileva solo classi generiche ("person", "car", "truck"…), mai chi è una persona.

## ⚙️ Configurazione

| Cosa | Come |
|---|---|
| Cartella download | `--out <cartella>` (default `downloads/`) |
| Qualità video | `--quality best\|1080\|720\|480\|360` |
| Porta web UI | `--port <n>` (default 8765) |
| Stato agente RL | `~/.vtool/rl_state.json` (elimina per resettare) |
| Analisi visiva | `--vision` su `search` e `web` |

## 💻 Requisiti hardware

| Modalità | CPU | RAM | GPU |
|---|---|---|---|
| Base (ricerca/download/RL) | Qualsiasi | 512 MB | Non serve |
| + OpenCV | Qualsiasi moderna | 1 GB | Non serve |
| + YOLOv5 | 4 core consigliati | 4 GB | Opzionale (CUDA accelera) |

## ❓ FAQ

**Perché la ricerca testuale è soprattutto YouTube?**
È l'estrattore con ricerca nativa più affidabile. Gli altri centinaia di siti si raggiungono incollando l'URL diretto di video/canale/playlist; estrattori di ricerca aggiuntivi sono in roadmap.

**L'agente RL condivide i miei dati?**
No. Stato e cronologia restano in locale (`~/.vtool/` e browser). Nessuna telemetria.

**Posso scaricare qualsiasi video?**
Tecnicamente yt-dlp supporta centinaia di siti, ma devi scaricare solo contenuti di cui hai i diritti o con licenza libera, rispettando ToS e copyright.

**YOLOv5 scarica qualcosa?**
Al primo uso torch.hub scarica i pesi `yolov5s` (~14 MB) in cache locale. Senza torch, la visione è semplicemente disattivata.

**Come aggiorno yt-dlp?**
`pip install -U yt-dlp` — consigliato spesso, i siti cambiano di frequente.

## 🗺️ Roadmap

- [ ] Estrattori di ricerca testuale aggiuntivi (Vimeo, Dailymotion, archive.org)
- [ ] Anteprima video inline nella web UI
- [ ] Code di download con progresso in tempo reale
- [ ] Profili RL multipli (gusti diversi per contesto)
- [ ] Export/import dello stato RL
- [ ] Pacchetti eseguibili Windows/Linux/macOS

## 🧪 Test

```bash
python -m unittest discover -s tests -v
```

Test unitari senza rete: fuzzy matching, feature RL, replay, epsilon decay, generalizzazione lineare, migrazione stato v1→v2, NMS e rilevanza query della visione.

## 📄 Licenza

MIT © 2026 outfrancesco51-collab. Vedi [LICENSE](LICENSE).
