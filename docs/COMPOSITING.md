# VTool Compositing & Timeline — guida completa

Motore di compositing e montaggio multi-traccia di VTool 6.5.1.0: timeline
vera con tracce video/audio/titoli/adjustment, keyframe su ogni parametro,
transizioni, mixer audio, colore, effetti, espressioni, OpenTimelineIO e
render CPU — tutto in Rust originale (`rust/vtool-composite`, MIT, zero
dipendenze), con interfaccia timeline nella UI Vue e comandi nella CLI Rust.

> **Ispirazione e licenze.** Il design delle funzionalità è ispirato agli
> editor non-lineari moderni e in particolare a
> [Venturi](https://gitlab.com/venturi-video/venturi) di Morro Linux
> (multi-track cutting, ripple delete, compound clip, magnet snapping,
> keyframe ovunque, mixer con EQ/compressore, OTIO, MCP) e ai compositori
> stile After Effects / DaVinci Resolve. Venturi è GPL-3.0: **nessun codice,
> asset o testo è stato copiato** — questa è un'implementazione originale
> MIT scritta per VTool.

---

## 1. Come si avvia

### 1.1 Interfaccia grafica (il modo più semplice)

```bash
python -m vtool web        # avvia il backend locale
```

Poi apri nel browser l'indirizzo stampato (di solito
`http://127.0.0.1:8765/app`) e scegli la vista **Composite**: preview,
timeline multi-traccia, pannello proprietà con keyframe, effetti, mixer
audio, toolbar e scorciatoie. La timeline parte già con un progetto demo
ricco (titoli, adjustment, 3 clip video con transizioni, musica e voce)
così puoi premere Play e capire subito come funziona. Il lavoro viene
salvato automaticamente nel browser (autosave) e puoi esportare/importare
il progetto `.vtoolproj` e la timeline `.otio` dai bottoni in toolbar.

### 1.2 Binari della Release (niente toolchain)

Dalla pagina Releases di VTool scarica `vtool-composite-windows-x64.exe`
e/o `vtool-cli-windows-x64.exe` (Linux: `vtool-composite-linux-x64`,
`vtool-cli-linux-x64`, poi `chmod +x`):

```powershell
# Windows CMD / PowerShell
.\vtool-cli-windows-x64.exe timeline-demo --out progetto.vtoolproj --otio timeline.otio
.\vtool-cli-windows-x64.exe timeline-info progetto.vtoolproj
.\vtool-cli-windows-x64.exe timeline-render progetto.vtoolproj --out frame.png --time 1.2 --width 960 --height 540
.\vtool-cli-windows-x64.exe timeline-render progetto.vtoolproj --out frame.png --time 0 --frames 50
.\vtool-cli-windows-x64.exe otio-export progetto.vtoolproj --out timeline.otio
.\vtool-cli-windows-x64.exe otio-import timeline.otio --out importato.vtoolproj
# scena demo compositing classica
.\vtool-composite-windows-x64.exe demo --out frame.png --time 1.2 --width 960 --height 540
.\vtool-composite-windows-x64.exe profiles
.\vtool-composite-windows-x64.exe info
```

```bash
# Linux
./vtool-cli-linux-x64 timeline-demo
./vtool-cli-linux-x64 timeline-render vtool-demo.vtoolproj --out frame.png --time 1.2
./vtool-composite-linux-x64 demo --out frame.png --time 1.2
```

### 1.3 Da sorgente (toolchain Rust)

```bash
cargo run --release --manifest-path rust/vtool-cli/Cargo.toml -- timeline-demo
cargo run --release --manifest-path rust/vtool-cli/Cargo.toml -- timeline-render vtool-demo.vtoolproj --out frame.png --time 1.2
cargo run --release --manifest-path rust/vtool-composite/Cargo.toml -- demo --out frame.png --time 1.2
cargo test --manifest-path rust/vtool-composite/Cargo.toml
cargo test --manifest-path rust/vtool-cli/Cargo.toml
```

---

## 2. Concetti della timeline

- **Tracce**: video, audio, titoli, adjustment. L'ordine conta: le tracce
  più in alto coprono quelle sotto (come After Effects/DaVinci). Ogni
  traccia ha mute/solo/lock e, per l'audio, gain e pan.
- **Clip**: media, solido, titolo, adjustment, compound (precomp: più clip
  raggruppate in una). Ogni clip ha start, durata, punto di ingresso nella
  sorgente (`source_in`), velocità (1%–10000%, con freeze frame a 0),
  link A/V con la clip audio gemella, blend mode ed effetti in catena.
- **Montaggio**: split al playhead, trim dei bordi, ripple delete/trim
  (chiude il buco), roll (sposta il taglio tra due clip), slip (sposta la
  sorgente dentro la clip), slide (sposta la clip e le vicine), snapping
  magnetico a playhead/marker/bordi clip, copy/paste delle proprietà,
  undo/redo con history.
- **Transizioni** al taglio: cross-dissolve, wipe, slide, zoom,
  dip-to-black, con durata regolabile.
- **Marker**: punti nominati con note, per saltare nella timeline.
- **Timecode** SMPTE con frame rate razionali (24, 25, 30, 29.97 drop-frame,
  60…): i tempi interni sono in secondi, i frame e il timecode sono esatti.

### Keyframe e curve

Ogni parametro animabile (opacity, posizione X/Y, scala, rotazione, gain,
pan, velocità) può avere keyframe con interpolazione hold, lineare,
ease-in/out/in-out o bezier cubica con maniglie. Nell'interfaccia: seleziona
la clip, porta il playhead dove vuoi, premi ◆ accanto al parametro per
creare il key, poi trascina i punti nella lane keyframe e scegli l'easing.
Il motore valuta valore e derivata a qualsiasi istante (graph editor math).

### Espressioni (stile After Effects, semplici)

Il modulo `expressions` valuta mini-espressioni sulle proprietà:
`time`, `value`, `wiggle(freq, amp)`, `loop_out(periodo)`,
`linear(x, in_min, in_max, out_min, out_max)`, `ease(...)`, `clamp`,
`sin/cos/abs/min/max/floor`, operatori e parentesi. Esempio:
`value + wiggle(2, 10)` fa tremare un parametro in modo deterministico.

### Effetti e colore

Catena effetti per clip: blur gaussiano vero, bloom, glow, sharpen,
aberrazione cromatica, vignette, grade, grain deterministico, posterize,
edge detect, hue-rotate, invert/grayscale/sepia, pixelate, drop shadow,
chroma key con tolleranza/softness/spill, maschere rettangolo/ellisse/
path bezier con feather e invert, transform 3D con camera prospettica,
titoli con layout/stroke/shadow, solidi e gradienti, adjustment layer.
Colore: lift/gamma/gain, esposizione/contrasto/saturazione/temperatura/
tinta, curve RGB, qualifier HSL, LUT `.cube` (parse + apply trilineare) e
scopes (histogram, waveform, parade, vectorscope) calcolati dai frame.

### Audio

Waveform peaks dai campioni, gain/pan equal-power, fade con curve
lineare/equal-power/S, mixer per-traccia + master, EQ a 6 bande con biquad
RBJ veri, compressore (threshold/ratio/attack/release/makeup/knee) e
multibanda base, metering RMS/peak, normalizzazione, rilevamento silenzi e
segmenti vocali a energia (per tagli automatici; **nessuna biometria,
nessun riconoscimento di persone**). Nell'interfaccia le waveform e i meter
della demo sono dati sintetici deterministici dichiarati come tali finché
non colleghi file audio veri.

### Tracking e stabilizzazione (base)

Template matching generico su frame (segue un pattern, non volti) e stima
dello shift tra frame per stabilizzazione base. Sono strumenti di partenza,
non un tracker professionale tipo Mocha.

---

## 3. Scorciatoie (interfaccia Composite)

| Tasto | Azione |
|---|---|
| Spazio | Play / Pausa |
| S | Split clip selezionata al playhead |
| M | Aggiungi marker al playhead |
| Canc | Elimina clip selezionata |
| Ctrl/Cmd+D | Duplica clip |
| Ctrl/Cmd+Z · Ctrl/Cmd+Y | Undo · Redo |
| + / − | Zoom timeline |
| ← / → | Frame indietro / avanti (Shift = 1 secondo) |
| Home / End | Inizio / fine timeline |

Trascina le clip per spostarle (anche tra tracce), trascina i bordi per il
trim, trascina sul ruler per lo scrub. Lo snap magnetico si attiva/disattiva
dalla toolbar.

---

## 4. Progetti e OpenTimelineIO

- **`.vtoolproj`** è il formato progetto VTool (JSON): timeline completa con
  keyframe, effetti, transizioni, marker, compound, media pool. Si salva e
  si ricarica da CLI e da interfaccia; l'autosave usa nomi
  `nome.autosave-<timestamp>.vtoolproj`.
- **`.otio`** è [OpenTimelineIO](https://opentimelineio.readthedocs.io/):
  `timeline-demo` e `otio-export` scrivono `Timeline.1 / Stack.1 / Track.1 /
  Clip.1 / Gap.1 / Transition.1 / Marker.2` con `RationalTime.1` in frame,
  importabili in **DaVinci Resolve** e negli altri editor che supportano
  OTIO. `otio-import` fa il percorso inverso. Titoli/solidi/adjustment e
  keyframe essenziali viaggiano nei `metadata` VTool, così il round-trip
  VTool → OTIO → VTool conserva la struttura; gli altri editor leggono la
  parte standard (tracce, clip, gap, transizioni, marker, riferimenti media).

---

## 5. Render

Il render è **CPU, deterministico e testato** (`render_timeline`): compositing
multi-traccia all'istante richiesto con trasformazioni, opacity keyframed,
blend mode, catena effetti, transizioni, adjustment layer e compound
ricorsivi; frame cache LRU, profili proxy (full/half/quarter/eighth) e
preset export (2160p/1080p/720p/540p/verticale/quadrato). Output PNG/PPM,
singolo frame o sequenza (`--frames N`).

## 6. Limiti onesti

- **Niente decode video reale nel motore Rust**: le clip "media" nel render
  Rust/UI mostrano un pattern procedurale deterministico (placeholder
  dichiarato), perché il motore non decodifica MP4/MOV. I media veri li
  gestiscono yt-dlp/ffmpeg lato Python; probe reali di header
  PNG/JPEG/PPM/WAV e waveform da WAV PCM16 sono invece implementati in Rust
  (`media.rs`).
- **GPU**: il backend è CPU; `wgpu` è un design dichiarato dietro il trait
  `RenderBackend`, non un backend GPU già collegato. Non promettiamo
  realtime 4K.
- **Non è After Effects completo**: è un motore timeline/compositing vero e
  usabile (montaggio, keyframe, effetti, colore, audio, OTIO), ma senza
  motion tracking professionale, particellari, 3D vero con luci/materiali,
  o la libreria effetti di AE/DaVinci. La scena demo del binario
  `vtool-composite demo` resta una demo; il lavoro vero si fa su progetti
  `.vtoolproj` / timeline dell'interfaccia.
- **Audio nell'interfaccia**: waveform/meter demo sintetici dichiarati;
  il DSP Rust (EQ/compressore/mixer) è reale e testato sui campioni.
- **PSP/mini**: profili dichiarati e core leggero, **non testati su PSP
  reale**.
- Download e visione restano con le regole VTool: solo contenuti di cui hai
  i diritti; visione solo presenza/scena, mai riconoscimento facciale o
  identificazione di persone.

---

## 7. Catalogo effetti (stile After Effects, implementazioni nostre)

Nomi e categorie seguono la tassonomia pubblica degli effetti di
compositing/motion graphics; ogni implementazione è originale VTool
(Rust `effects.rs`/`color.rs`/`audio.rs`, C++ `native/include/vtool_fx.hpp`).
Stati onesti: **implementato** = math vera + test; **parziale** = base
funzionante ma semplificata rispetto a uno strumento professionale;
**pianificato** = non ancora presente. Nessun effetto è "uguale ad After
Effects".

| Categoria | Effetto | Stato |
|---|---|---|
| Blur & Sharpen | Gaussian blur, box blur, radial/zoom blur (C++), sharpen/unsharp, motion tile (C++) | implementato |
| Color Correction | Lift/gamma/gain, esposizione/contrasto/saturazione/temperatura/tinta, curve RGB, HSL qualifier, LUT .cube, scopes waveform/parade/vectorscope/histogram | implementato |
| Distort | Displacement map, liquify base (push/twirl/pinch), mesh/puppet-pin warp IDW (C++), lens distortion + optics compensation base (C++), chromatic aberration | implementato/parziale |
| Generate | Fractal noise fbm evolutivo, cell pattern, gradient ramp, lens flare, light sweep (C++), audio waveform/spectrum image, solidi, titoli | implementato |
| Keying | Chroma key con tolleranza/softness, spill suppressor (C++/Rust), keylight-style base | parziale |
| Matte | Maschere rect/ellisse/path bezier con feather/invert, rotoscopio base (C++), drop shadow, bevel/emboss | implementato/parziale |
| Noise & Grain | Film grain deterministico, grain matching (C++), posterize | implementato |
| Perspective / 3D | Transform 3D + camera prospettica, estrusione forma base (C++), luci ambient/point/spot con falloff (C++), ombre approssimate, depth of field | parziale |
| Simulation | Particelle emitter/gravità/turbolenza (C++), caustics base, shatter base a celle | parziale |
| Stylize | Glow/bloom, mosaic/pixelate, roughen edges, cartoon base (posterize+edge), vignette, edge detect, hue-rotate, invert/sepia/grayscale | implementato/parziale |
| Time | Echo/motion trail, frame blending, time remap (speed ramp/freeze in timeline), posterize time (concetto timeline) | implementato/parziale |
| Transition | Cross-dissolve, wipe, slide, zoom, dip-to-black, block dissolve, gradient wipe | implementato |
| Utility | Espressioni (wiggle/loopOut/linear/ease), preset one-click, LUT/preset in `assets/`, proxy/cache/preset export | implementato |
| Audio | Mixer per-traccia/master, EQ 6 bande biquad, compressore + multibanda base, fade curve, metering, normalizzazione, silence/VAD a energia | implementato |
| Tracking | Template matching generico, stabilizzazione shift-estimation | parziale (niente volti, mai biometria) |

Preset pronti in `assets/presets/` (glow cinema, anime cel B/N, VHS,
glitch, film grain 35mm, noir) e LUT generate da formule in `assets/luts/`
(`bw-contrast.cube`, `soft-neutral.cube`): file piccoli e veri, applicabili
da interfaccia, CLI e motore.

## 8. Formati: PSD, OTIO, EDL, FCPXML, SVG, AAF

| Formato | Supporto |
|---|---|
| `.vtoolproj` | progetto nativo completo (timeline, keyframe, effetti, media pool) |
| OpenTimelineIO `.otio` | export + import, round-trip testato; verso DaVinci Resolve e editor OTIO |
| PSD (Photoshop) | **lettura reale** in Rust (`psd.rs`): header 8BPS, layer con nome/bounds/blend/opacity, canali raw + PackBits RLE, composite finale. CLI: `vtool-cli psd-info file.psd`, `vtool-cli psd-layers file.psd --out-dir dir` esporta i layer come PNG da mettere in timeline come layer separati. In interfaccia: parse header/layer base onesto, import completo via CLI. Scrittura PSD non supportata. PSB e color mode non-RGB/grayscale: errore chiaro |
| EDL CMX3600 | export + import base (eventi, reel, timecode source/record) |
| FCPXML | export base (resources, sequence, spine, clip/gap, lane) |
| SVG | import base shape (rect/circle/ellipse/line/path → shape layer) |
| AAF | **non supportato**: formato complesso, usa OTIO per l'interscambio |

Solo lettura di formati documentati pubblicamente; nessun codice Adobe,
nessun formato proprietario copiato.

## 9. Architettura Rust / C++ / Python e ponte FFI

Migrazione graduale, senza ammazzare il prodotto:

- **Rust** (`rust/vtool-composite` + `rust/vtool-cli`): motore timeline/
  compositing, OTIO/PSD/EDL/FCPXML, audio DSP, colore, effetti, render CPU,
  CLI ufficiale.
- **C++** (`native/`): core FX ad alte prestazioni (`vtool_fx.hpp`:
  particelle, fractal noise, warp, keyer, luci, DOF…) esposto con **C ABI
  stabile** (`native/include/vtool_ffi.h`): `vtool_ffi_version`,
  `vtool_ffi_composite_demo`, `vtool_ffi_fx_apply`, `vtool_ffi_psd_info`;
  libreria condivisa `vtool_ffi` da CMake.
- **Python** resta la shell sottile per ricerca/download/AI/chat (lì vivono
  yt-dlp, modelli locali, provider): chiama il nativo via
  `vtool/native_bridge.py` (ctypes sulla libreria FFI + binario nativo per
  hash/ranking), con fallback pulito se la libreria manca. Cancellare
  Python cancellerebbe ricerca e AI: non si fa.
- **Rust → C++**: modulo `ffi.rs` dietro feature `ffi`, wrapper sicuri;
  senza feature ritorna errore chiaro e il crate compila/testa comunque.
  Il link richiede la libreria `vtool_ffi` compilata da `native/` — non è
  linkata di default, e lo diciamo.

## 10. Peso del programma: perché non 1–2 GB di junk

Il core resta leggero e veloce (binari Rust/C++ da pochi MB, UI web). Un
peso da 1–2 GB ottenuto gonfiando il repository con file inutili sarebbe
solo zavorra: non lo facciamo. Il peso vero, quando serve, arriva da
componenti reali e opzionali scaricati separatamente: FFmpeg per
decode/encode video completo, modelli AI locali (Qwen/Whisper/pesi
visione), cache proxy e media dell'utente in `Documents/VTool/media`.
Preset, LUT e template inclusi sono file piccoli e veri.

---

## 11. Mappa completa catalogo After Effects → VTool

Ricerca da fonti pubbliche sulle categorie/strumenti di After Effects
(3D Channel, Audio, Blur & Sharpen, Channel, Color Correction, Distort,
Expression Controls, Generate, Keying, Matte, Noise & Grain, Perspective,
Simulation, Stylize, Text, Time, Transition, Utility + strumenti
timeline/layer/3D/tracking/rotoscopio/espressioni). Nomi e categorie sono
fatti pubblici; implementazioni, interfaccia e asset sono originali VTool.
Ogni voce: stato onesto e dove vive nel codice. **Non** dichiariamo
"tutte implementate": le voci pianificate sono elencate come tali.

### Strumenti e concetti editor

| Voce | Stato | Dove |
|---|---|---|
| Composition/timeline multi-traccia, layer stack | implementato | Rust `timeline.rs`, Vue `CompositeView.vue` |
| Layer footage/solid/shape/text/null/adjustment/camera/light/precomp | parziale | media/solid/title/adjustment/compound in Rust+Vue; shape via SVG import; null/camera/light come concetti render C++/Rust, non layer UI dedicati |
| Transform anchor/position/scale/rotation/opacity keyframabili | implementato (anchor parziale) | `keyframe.rs`, proprietà Vue |
| Graph editor value/speed, easy ease, maniglie bezier | parziale | math bezier+derivata Rust, lane keyframe+easing Vue; editor curve grafico completo pianificato |
| Parenting layer | pianificato | — (link A/V presente, parenting transform no) |
| Motion blur | parziale | echo/motion trail C++/Rust; shutter vero pianificato |
| Time remapping / frame blending / posterize time | implementato/parziale | speed ramp+freeze `timeline.rs`, frame blending C++ |
| Espressioni wiggle/loopOut/linear/ease | implementato (subset) | `expressions.rs`; niente JS completo, niente pick-whip |
| Expression controls (slider/angle/color/checkbox…) | parziale | parametri proprietà Vue + preset; controlli dedicati pianificati |
| Maschere path, feather, track matte alpha/luma | parziale | maschere Rust/C++; track matte come blend/mask, UI dedicata pianificata |
| Rotoscopio manuale bezier | parziale | maschera bezier feather C++/Rust |
| Roto Brush / Object Matte AI | pianificato | pacchetto opzionale modelli matting (sez. 12); mai biometria |
| Motion tracking punto/template | parziale | `effects.rs` template matching generico |
| Stabilizzazione | parziale | shift estimation Rust, camera shake C++ |
| 3D camera tracker / planar tracking Mocha-like | pianificato | — |
| Layer 3D, camera, luci ambient/point/spot/parallel, ombre, DOF | parziale | transform3D+camera Rust, luci/ombre/DOF/estrusione C++; niente renderer 3D completo/modelli/materiali |
| Testo animato per-carattere, text animator | parziale | titoli con layout/stroke/shadow Rust+Vue; animator per-carattere pianificato |
| Shape layer vettoriale completo (trim paths, repeater) | pianificato | SVG import base `formats.rs` |
| RAM preview/cache frame, proxy | implementato | FrameCache LRU + proxy profiles `render.rs` |
| Render queue / export preset | parziale | preset export + sequenza PNG/PPM; encode MP4 via FFmpeg opzionale |
| Formati progetto/interscambio | implementato/parziale | `.vtoolproj`, OTIO in/out, EDL in/out, FCPXML out, PSD read, SVG in; AAF non supportato, `.aep` non supportato |

### Effetti per categoria

| Categoria | Implementato | Parziale | Pianificato |
|---|---|---|---|
| 3D Channel | depth of field da depth map/gradiente (C++/Rust) | fog/depth matte base via DOF+grade | EXtractoR, ID matte, 3D channel veri da render 3D |
| Audio | mixer, EQ 6 bande, compressore, multibanda base, fade, metering, normalizzazione, silence/VAD (`audio.rs`) | loudness approssimata non-EBU | reverb/delay/modulazione dedicati, loudness EBU R128 certificata |
| Blur & Sharpen | gaussian/box blur, sharpen, radial/zoom blur (C++) | camera lens blur ≈ DOF, directional ≈ motion trail | bilateral/smart blur, CC vector blur |
| Channel | invert, grayscale, blend modes, alpha da maschere | calculations/minimax base via blend/mask | channel combiner completo, set matte avanzato |
| Color Correction | lift/gamma/gain, curve RGB, HSL qualifier, esposizione/contrasto/saturazione/temperatura/tinta, LUT .cube, scopes | Lumetri-like come pannello grade+preset; colorama base via posterize/hue | OCIO/ACES completo, auto color/levels ML, selective color professionale |
| Distort | displacement map, liquify base, puppet-pin IDW (C++), lens distortion/optics base (C++), chromatic, transform | bezier/mesh warp base, bulge/twirl via liquify | warp stabilizer professionale, rolling shutter repair, corner pin UI completa |
| Generate | fractal noise fbm, cell pattern, gradient ramp, lens flare, light sweep, checker/solidi/titoli, audio waveform/spectrum image, caustics base | advanced lightning base via flare/glow | 4-color gradient UI, grid/beam dedicati, paint stroke animato |
| Keying | chroma key tolleranza/softness/spill | keylight-style base, difference/luma matte base | key cleaner/advanced spill professionale, IBK |
| Matte | maschere feather/invert, drop shadow, bevel/emboss, roughen edges | matte choker base via feather/erode approssimato | refine matte AI |
| Noise & Grain | film grain deterministico, grain matching (C++), posterize | remove grain ≈ blur selettivo | denoise ML opzionale |
| Perspective | transform 3D+camera, drop shadow, bevel | corner pin math via transform/puppet | 3D glasses/stereo, reflection professionale |
| Simulation | particelle emitter/gravità/turbolenza (C++), shatter base, caustics base | particle playground base | fluidi, cloth, physics 3D, particelle GPU |
| Stylize | glow/bloom, mosaic, cartoon base, vignette, edge, hue, sepia | roughen/strobe base via grain/opacity keyframe | brush strokes, find edges professionale, CC stylize completi |
| Text | titoli bitmap/layout/stroke/shadow | numeri/timecode come titolo | text animator, per-character 3D |
| Time | echo, frame blending, speed ramp/freeze | time displacement base via displacement+echo | pixel motion professionale |
| Transition | dissolve/wipe/slide/zoom/dip/block dissolve/gradient wipe | card wipe base via slide+zoom | iris/venetian dedicati |
| Utility | espressioni subset, preset, proxy/cache, preset export | grow bounds via canvas più grande manuale | HDR/highlight compression, cineon converter dedicati |
| Immersive/VR | — | — | pianificato (fuori scope attuale) |

## 12. Pacchetti opzionali: roadmap peso reale (niente filler)

Il core VTool resta leggero: binari Rust/C++ e UI web, pochi MB, avvio
rapido. Un bundle da centinaia di MB o 1–2 GB ha senso **solo** come
somma di componenti reali scaricati separatamente come asset di release
opzionali, mai come file di riempimento nel repository:

| Pacchetto opzionale | Contenuto reale | Perché pesa |
|---|---|---|
| `vtool-media-pack` | FFmpeg (decode/encode video/audio, filtri) per piattaforma | codec veri: import MP4/MOV, export H.264/H.265/ProRes-like |
| `vtool-ai-matting` | modelli matting/segmentazione soggetti (rotoscopio assistito) | pesi neurali; solo presenza/segmentazione, mai identità/biometria |
| `vtool-ai-upscale` | modelli upscale/denoise/detail | pesi neurali + runtime |
| `vtool-ai-transcribe` | Whisper locale per sottotitoli/parole a tempo | pesi per lingua |
| `vtool-ai-chat` | modelli locali Qwen/GGUF scelti dall'utente | già oggi esterni, mai inclusi nel core |
| `vtool-templates` | template titoli/lower-third, LUT .cube, preset effetti, font liberi (licenze aperte), progetti esempio `.vtoolproj` | asset veri e riutilizzabili, curati |
| `vtool-samples` | clip stock con licenza libera per provare timeline/effetti | media veri, separati dal codice |

Regole: ogni pacchetto è un asset di release separato con checksum e
licenza dichiarata; il core funziona senza; niente viene scaricato senza
scelta dell'utente; i modelli restano locali e sostituibili. Così un
bundle "completo" può legittimamente arrivare a 1–2 GB di capacità vera,
mentre chi vuole solo l'editor scarica il core leggero.

## 13. Node compositing e 3D compositing

- **Nodi** (`rust/vtool-composite/src/nodes.rs`, vista Nodi in interfaccia):
  grafo DAG con nodi tipizzati (source solid/title/media-placeholder,
  effect, color grade, keyer, blur, transform 2D/3D, mask, merge A/B,
  output), porte tipizzate (image/alpha/mask/number/color), validazione
  connessioni, rilevamento cicli, ordinamento topologico, valutazione a
  tempo t con cache per nodo, serializzazione JSON nel progetto e grafo
  demo (keyer + grade + glow + merge). In interfaccia: nodi trascinabili,
  fili bezier, collega porta-a-porta con validazione, parametri a destra;
  la preview nodi lato JS è semplificata e dichiarata, il render
  autorevole è Rust.
- **3D** (`rust/vtool-composite/src/scene3d.rs`, vista 3D in interfaccia):
  layer 3D XYZ, matrici 4×4 vere, null object + parenting gerarchico,
  camera prospettica (focale, aperture, focus distance, DOF approssimato),
  luci ambient/point/spot con falloff, ombre approssimate, depth sort,
  estrusione forma/testo, ambiente a gradiente, motion blur da shutter
  angle con campioni temporali. Limiti onesti: rasterizzazione CPU di quad
  layer, niente modelli 3D/materiali PBR/riflessioni vere, ombre e DOF
  approssimati.

## 14. Posizionamento

VTool Compositing è un'**alternativa open source gratuita** per montaggio,
compositing a layer e a nodi, keyframe, effetti, colore, audio e
interscambio OTIO: **niente abbonamento**, codice originale MIT, gira in
locale e i progetti sono file tuoi (`.vtoolproj`, `.otio`).

Non dichiariamo parità totale con gli strumenti professionali a pagamento:
il catalogo in sezione 11 dice voce per voce cosa è implementato,
parziale o pianificato. After Effects è un marchio Adobe; VTool è un
progetto indipendente, non affiliato né sponsorizzato da Adobe. Venturi
(GPL-3.0) è citato solo come ispirazione funzionale: in VTool non c'è
codice Venturi.

## 15. Bundle pesante modello Godot: core leggero + pacchetti opzionali

Verità tecnica: l'editor Godot è leggero (decine di MB; la versione .NET
poco più), il pacchetto da ~1,2 GB sono gli **export templates separati**.
After Effects pesa GB per librerie, codec, template, font e asset, non per
il solo codice. VTool copia il modello giusto, non il peso finto:

- **Core leggero**: binari Rust (`vtool-cli`, `vtool-composite`), core C++
  FX/FFI e UI Vue. Repo GitHub leggero, asset di release separati sotto i
  limiti per-file di GitHub.
- **Pack manager vero** (`rust/vtool-composite/src/packs.rs`, CLI
  `vtool-cli packs list|plan|verify`, pannello Pacchetti in interfaccia):
  manifest con nome/versione/dimensione/SHA-256/URL/categoria/stato,
  verifica checksum con SHA-256 proprio testato su vettori noti, piano di
  download con budget (`packs plan --budget-mb 999`), stato installato in
  `packs/.installed.json`. Le voci del manifest embedded sono **stime
  dichiarate** con stato `planned` e URL vuota finché l'asset non è
  pubblicato: niente URL finti.

Budget realistico del bundle completo opzionale:

| Componente | Stima | Note |
|---|---:|---|
| Core Rust/C++/UI | ~60 MB | sempre incluso, leggero (stima) |
| FFmpeg BtbN LGPL per piattaforma | ~170–180 MB | decode/encode vero; variante LGPL senza libx264/libx265 |
| Qwen2.5-1.5B-Instruct GGUF Q4_K_M (Apache-2.0) | ~1.120 MB | assistente locale offline, sostituibile con un proprio GGUF |
| Whisper ggml-small-q5_1 (MIT) | ~190 MB | trascrizione/sottotitoli multilingue, anche italiano |
| U2-Net ONNX (Apache-2.0) | ~168 MB | scontorno senza green screen; escluso bria-rmbg CC BY-NC |
| Real-ESRGAN ncnn-vulkan (BSD-3) | ~45 MB | upscale x4, opzionale se il budget stringe |
| Asset generati: LUT, preset, template, texture 4K, font OFL, docs | ~120–180 MB | generati dai nostri script / font liberi con licenza inclusa |
| **Bundle Full per piattaforma** | **~1,8–1,95 GiB** | sotto il limite 2 GiB del singolo asset GitHub Release |

Chi vuole solo l'editor scarica il core (Lite); chi vuole "tutto" prende
il bundle Full o seleziona i pacchetti fino al budget (es. 999 MB) e il
pack manager verifica ogni download con SHA-256. Il peso è capacità
reale — codec, modelli, asset — mai riempitivo.

## 16. Bundle Full ~2 GB in GitHub Releases (singolo asset)

Decisione di prodotto: oltre al core leggero (Lite, installer/binari
normali) pubblichiamo un **bundle Full per piattaforma**
(`VTool-Full-windows-<versione>.zip`, `VTool-Full-linux-<versione>.zip`)
come **singolo asset di GitHub Release**, sotto il limite di **2 GiB per
file** (2.147.483.648 byte; una release può avere molti asset, il limite
è per singolo file). Niente filler: il peso è solo componenti reali
utili con licenze verificate, elencati in
`packaging/full-bundle-manifest.json` e assemblati da
`scripts/build_full_bundle.py`:

| Componente | Stima | Licenza | Fonte |
|---|---:|---|---|
| Core VTool (Rust CLI/composite, C++ FX/FFI, UI Vue) | ~60 MB | MIT | questo repo |
| FFmpeg statico BtbN variante LGPL | ~170–180 MB | LGPL-3.0-or-later | github.com/BtbN/FFmpeg-Builds |
| Qwen2.5-1.5B-Instruct GGUF Q4_K_M | ~1.120 MB | Apache-2.0 | huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF |
| Whisper ggml-small-q5_1 | ~190 MB | MIT | huggingface.co/ggerganov/whisper.cpp |
| U2-Net ONNX (scontorno) | ~168 MB | Apache-2.0 (distribuzione rembg MIT) | github.com/xuebinqin/U-2-Net via danielgatis/rembg |
| Real-ESRGAN ncnn-vulkan + modelli | ~45 MB | BSD-3-Clause | github.com/xinntao/Real-ESRGAN |
| Font Montserrat/Inter/JetBrains Mono/Playfair/Oswald/Bebas Neue | ~10 MB | SIL OFL 1.1 (OFL.txt inclusi) | github.com/google/fonts |
| Asset generati: 24+ LUT .cube, preset/template JSON, texture procedurali 4K PNG, docs offline | ~120–180 MB | MIT (originali nostri) | `scripts/build_full_bundle.py` |

Note oneste:

- Le dimensioni sopra sono **stime** finché la CI non assembla il bundle
  e misura i byte reali; lo script stampa tabella reale, dimensione
  esatta dello zip e margine sotto i 2 GiB, e **fallisce** se il budget
  viene superato (componenti opzionali, es. Real-ESRGAN, vengono esclusi
  per primi dalla selezione a budget).
- FFmpeg è la build **LGPL** BtbN: niente libx264/libx265 (GPL); per
  H.264 si usano encoder nativi/openh264 dove presenti, VP9/AV1 restano
  disponibili. Chi vuole x264 può sostituire la cartella FFmpeg con una
  build GPL propria, a suo carico di licenza.
- Escluso di proposito **bria-rmbg** (pesi CC BY-NC, non commerciale):
  per lo scontorno usiamo U2-Net Apache-2.0.
- Ogni bundle contiene `SOURCE_AND_LICENSES.md` generato dallo script:
  componente, fonte, licenza, dimensione reale e SHA-256 misurato. Dove
  l'URL upstream è mobile (`latest`/`main`) lo sha256 è
  `record-on-first-build`: registrato alla prima build CI e poi
  pinnabile nel manifest.
- Ricostruzione da sorgente: `python3 scripts/build_full_bundle.py
  --dry-run --platform windows` stampa piano e budget senza scaricare;
  senza `--dry-run` scarica con ripresa in cache, verifica/registra gli
  SHA-256, genera gli asset e crea lo zip. In CI lo fa
  `packaging/bundle-full.workflow.yml` (copia pronta da committare in
  `.github/workflows/`): build core Rust/C++/Vue su Windows e Ubuntu,
  assemblaggio, verifica < 2 GiB, upload asset alla release.
- Stato attuale: script, manifest e workflow sono pronti e testati in
  dry-run; il bundle **non è ancora assemblato né caricato** finché la
  CI non gira alla pubblicazione. Il Lite resta sempre disponibile per
  chi non vuole 2 GB.

## 17. Modelli grandi (classe 35B): model pack multi-parte

Un modello classe 35B in quantizzazione Q4 pesa circa **20 GB**
(Qwen2.5-32B-Instruct GGUF Q4_K_M ≈ 19,85 GB stimati): non entra in un
singolo asset da 2 GiB e non gira sui profili 8/16 GB RAM. La soluzione
vera sfrutta le GitHub Releases per quello che sono: **fino a 1000 asset
per release, nessun limite sul totale**, limite 2 GiB per singolo file.
I modelli grandi sono quindi **model pack separati multi-parte**: parti
da meno di 1,9 GiB ciascuna con SHA-256 per parte, download con ripresa,
verifica e riassemblaggio in un unico file GGUF.

Manifest: `packaging/model-packs.json`. CLI:

```bash
vtool-cli models list
vtool-cli models plan --ram-gb 16 --vram-gb 6     # consiglia il modello giusto
vtool-cli models download qwen2.5-32b --out-dir models
```

| Modello | Licenza | Dimensione stimata | Parti <1,9 GiB | Requisiti minimi dichiarati |
|---|---|---:|---:|---|
| Qwen2.5-1.5B-Instruct Q4_K_M | Apache-2.0 | ~1,12 GB | 1 (nel bundle Full) | RAM ≥ 4 GB (profilo 8 GB) |
| Qwen2.5-7B-Instruct Q4_K_M | Apache-2.0 | ~4,68 GB | 3 | RAM ≥ 10 GB o VRAM ≥ 8 GB (profilo 16 GB) |
| Qwen2.5-14B-Instruct Q4_K_M | Apache-2.0 | ~8,99 GB | 5 | RAM ≥ 18 GB o VRAM ≥ 12 GB |
| Qwen2.5-32B-Instruct Q4_K_M (classe 35B) | Apache-2.0 | ~19,85 GB | 11 | **RAM ≥ 32 GB o VRAM ≥ 24 GB**, ~20 GB disco |
| Whisper ggml-small-q5_1 | MIT | ~190 MB | 1 (nel Full) | CPU |
| U2-Net ONNX | Apache-2.0 | ~168 MB | 1 (nel Full) | CPU/GPU leggera |

Dimensioni e conteggio parti sono **stime dichiarate** finché i pack non
sono pubblicati con SHA-256 reali per parte. Il motore Rust
(`rust/vtool-composite/src/models.rs`) sa già: consigliare il modello per
hardware, pianificare le parti, spezzare un file in parti con checksum
(`split_file`, per la pubblicazione) e verificare+riassemblare le parti
scaricate. Il download HTTP nativo non è nel core zero-dipendenze: la CLI
verifica/riassembla le parti presenti e stampa le istruzioni esatte
(URL upstream singolo file o parti dalla release, `curl -L -C -` per la
ripresa). In interfaccia, la tab **Modelli AI** mostra profilo hardware,
modello consigliato, parti e requisiti veri: il 32B è marcato "non gira"
sui profili che non lo reggono, senza promesse finte.

### Asset pack generato (quota maggiore nel Full)

`scripts/generate_asset_pack.py` genera in modo deterministico (seed)
asset **originali nostri, licenza MIT dichiarata nel catalogo**:
LUT `.cube` 33³ da formule (cinema, anime cel, B/N, VHS, film, noir…),
preset effetti e titoli JSON, template progetti `.vtoolproj` (intro,
lower third, anime cel, glitch, wedding, gaming, news), texture/overlay
4K PNG procedurali (grana film, light leak, vignette, carta, metallo,
cieli, bokeh, scanline, polvere/graffi), sample project completo con
media generata e `asset-catalog.json` con categorie/tag/SHA-256.
`--target-mb` dimensiona il pack sul budget residuo del bundle Full:
ogni asset ha seed/parametri diversi ed è catalogato, niente duplicati
di riempimento. Sono texture procedurali e template di partenza, non
foto stock: dichiarato nel catalogo.

### Budget Full rivisto (lo script misura e adatta)

Ordine di grandezza per piattaforma, totale **sempre < 2.147.483.648
byte**: core + FFmpeg LGPL ~230 MB, Whisper + U2-Net + Real-ESRGAN
~400 MB, LLM locale 1.5B Q4 ~1.120 MB, asset pack (template, texture,
LUT, preset, font OFL, docs) il resto fino a ~1,9 GiB. Se la misura reale
sfora, lo script riduce prima l'asset pack (`--target-mb` residuo) o i
componenti opzionali e lo dichiara nella tabella finale: mai sopra il
limite, mai peso finto.

### Facile per chi inizia, serio per chi produce

Interfaccia Composite: **workspace switcher** (Principiante / Studio /
Nodi / 3D / Colore / Audio) che riorganizza tab e pannelli, progetto
demo guidato in 4 passi all'apertura, preset one-click in evidenza.
Lato produzione: **render queue** con preset export ed export del
manifest `render-queue.json` (il render vero lo eseguono
`vtool-cli timeline-render` e FFmpeg del bundle Full), impostazioni
**proxy**, **cache frame** (LRU nel motore Rust), **collect-files**
(manifest progetto portabile scaricabile), **autosave con versioni**
locali ripristinabili. Dove la UI prepara e il motore esegue, è scritto
in interfaccia: niente progressi di rendering finti.

## 18. Inferenza stratificata MoE (GPU / RAM / SSD)

I modelli MoE (Mixture of Experts) come Qwen3.6-35B-A3B hanno molti
parametri totali (~35B) ma ne attivano pochi per token (~3B): il peso su
disco è quello dei 35B, il calcolo per token è molto minore. La tecnica
di distribuzione a tier — resa nota da **Strata** di Niko1221
(github.com/Niko1221/Strata, licenza MIT; motore esterno opzionale, non
incluso in VTool e di cui non copiamo codice) e dai flag MoE di
**llama.cpp** (MIT, anch'esso motore esterno) — è:

- **VRAM (GPU)**: attention, router, shared expert, KV cache e la cache
  degli expert "caldi" (quelli usati spesso): la parte calda e piccola.
- **RAM (CPU)**: gli expert freddi pinnati, calcolati dalla CPU
  (AVX2/AVX-512 aiutano molto): più lenti della GPU ma senza paging.
- **SSD (mmap/paging)**: pesi freddissimi letti a righe quando servono:
  funziona, ma ogni miss è latenza SSD e scritture/letture continue
  usurano il disco; con swap attivo diventa rapidamente inutilizzabile
  per chat fluida. NVMe >> SATA >> HDD.

Il planner nostro (`rust/vtool-composite/src/inference.rs`, CLI
`vtool-cli models plan --ram-gb N --vram-gb N --ssd nvme --model
qwen3.6-35b-a3b`, sezione Inferenza nella tab Modelli AI) sceglie la
quantizzazione per budget, alloca i tier con stime dichiarate, dà un
verdetto (● Ottimo / ◐ Usabile / ○ Sperimentale lento / ✕ Non
consigliato) con i motivi, e genera il comando llama.cpp pronto
(`--n-cpu-moe`, `-ngl`, `--ctx-size`, `--flash-attn`, KV `q8_0`,
threads/batch, mmap) più l'equivalente Strata da verificare sui flag
della versione installata. `vtool-cli models engines` elenca i motori
opzionali con licenza e stato (non inclusi, download separato).

### Qwen3.6-35B-A3B: numeri realistici

| Quant | Dimensione GGUF stimata | RAM realistica (con offload MoE) | Note |
|---|---:|---:|---|
| Q4_K_M | ~19–21 GB | 32–52 GB secondo review Strata | qualità piena del quant |
| Q3_K_M | ~16,5 GB (stima) | ~24 GB+ | compromesso |
| Q2_K | ~12–13 GB | ~16 GB tirati + VRAM | qualità ridotta |
| IQ2_XXS | ~10,6 GB | ~16 GB tirati + VRAM | qualità molto ridotta, sperimentale |

Licenza del modello: da verificare sul repo GGUF scelto prima di
ridistribuirlo come model pack (i Qwen2.5 sono Apache-2.0; per Qwen3.6
non lo dichiariamo senza verifica). Nel manifest
`packaging/model-packs.json` il 35B è multi-parte per quant, con
requisiti veri per ciascuna quant, non un generico "35B".

### Profilo 16 GB RAM + 8 GB VRAM (esempio "Francy", da confermare)

Con 16+8 il Qwen3.6-35B-A3B è **○ sperimentale**: solo IQ2_XXS/Q2_K,
expert caldi+KV in 8 GB VRAM, expert freddi in RAM quasi piena (con
~2 GB riservati al sistema) e resto in mmap SSD. Aspettative oneste:
avvio possibile, generazione lenta e irregolare, qualità del quant
estremo, possibile paging/usura SSD, niente fluidità promessa. Per
l'uso quotidiano su questo profilo consigliamo **Qwen2.5-7B Q4_K_M**
(~4,68 GB, Apache-2.0, gira bene con offload GPU) o **14B Q4**
(~8,99 GB, offload parziale CPU/GPU); il 35B resta l'esperimento da
provare con il comando generato dal planner, sapendo cosa aspettarsi.
Con 64 GB RAM + 24 GB VRAM lo stesso 35B in Q4_K_M diventa ◐/● usabile
senza toccare l'SSD: è la fascia per cui la tecnica è pensata.

### Preset confermato: Francy — RTX 4060 Laptop / i7-13 / 16 GB

Hardware reale di Francy (confermato 2026-12-25): **NVIDIA RTX 4060
Laptop, 8 GB VRAM (Ada), 16 GB RAM, Intel Core i7 di 13ª generazione
(AVX2, niente AVX-512 consumer)**; SSD assunto NVMe nel preset,
modificabile. Il planner (`vtool-cli models plan --preset francy`,
sezione Inferenza in interfaccia) **sottrae le riserve** dal budget del
modello — VRAM per preview/effetti/3D e RAM per sistema/app — invece di
usare 16+8 lordi, e propone tre modalità. **Profilo default
all'apertura, scelto da Francy il 2026-12-25: Compositing** —
assistente piccolo nella VRAM residua e preview prioritaria; il 35B
si attiva solo a chiamata esplicita, mai da solo:

| Modalità | Riserva VRAM | Budget netto modello | Modello consigliato | Verdetto |
|---|---:|---:|---|---|
| **Compositing** (prioritario) | 2,5–3 GB preview/effetti/3D | ~5 GB VRAM | LLM piccolo 1,5–4B Q4 (es. Qwen2.5-3B Q4 ~2 GB stima) in GPU residua o CPU, ctx 8k | ●/◐ compositing fluido, assistente leggero |
| **Assistente** | ~0,7 GB desktop | ~7,3 GB VRAM | Qwen2.5-7B Q4/Q5 quasi tutto in VRAM, ctx 16–32k, KV q8_0 | ◐/● chat seria, compositing leggero |
| **35B Sperimentale** | ~0,5 GB desktop, preview pesante chiusa | ~7,5 GB VRAM + ~13,5 GB RAM + mmap SSD | Qwen3.6-35B-A3B IQ2_XXS/Q2_K, expert in RAM, attention/KV/expert caldi in VRAM, ctx 8k | ○ lento, qualità ridotta |

Avvisi modalità 35B su laptop: **caricatore collegato** (a batteria GPU
e CPU sono limitate), **termica** — RTX 4060 Laptop e i7 sotto carico
CPU+GPU insieme vanno in throttling, le prestazioni calano dopo pochi
minuti — chiudi preview pesante e app che occupano RAM, paging su SSD
NVMe lento e con usura se continuo. È un esperimento per vedere il 35B
girare sulla tua macchina, non il modello quotidiano: per quello, su
questo hardware, 7B Q4/Q5 in modalità Assistente è la scelta giusta, e
3B Q4 quando monti in modalità Compositing.

## 19. Ottimizzazioni VTool oltre la stratificazione

Sopra la distribuzione GPU/RAM/SSD (sezione 18) VTool aggiunge un
livello di ottimizzazione **originale nostro**
(`rust/vtool-composite/src/optimize.rs`, planner/policy/autotune puri e
testati; il motore resta llama.cpp/Strata esterno MIT). Principio
onesto: **ottimizzare riduce gli sprechi, non crea RAM**. Su 16 GB +
8 GB il Qwen3.6-35B-A3B resta ○ sperimentale lento anche con tutte
queste tecniche: guadagni reali sono meno trasferimenti expert, meno
KV sprecata, meno throttling e configurazioni misurate invece che
indovinate. Nessuna accuratezza numerica inventata (qualità solo
qualitativa: alta/media/sperimentale), nessuna tok/s promessa.

| Tecnica VTool | Cosa guadagna | Cosa costa / limite |
|---|---|---|
| **Expert cache predittiva** (frequenza con decay + co-occorrenza expert + prior di dominio coding/compositing/chat) simulata su trace router sintetico deterministico contro LRU e LFU con aging | Più hit in VRAM residua = meno byte trasferiti da RAM/SSD per token; dimensione cache scelta dalla VRAM libera | Hit-rate misurati su trace sintetico dichiarato, non sul tuo carico reale finché non lo registri; cache grande ruba VRAM a KV/preview |
| **Precisione mista per tier**: attention/router/shared/embedding/output protetti (Q8/Q6), expert caldi quant più alta, freddi IQ2/Q2, KV q8_0 (q4_0 solo a contesto lungo) | Qualità dove conta (routing/attention) senza pagare Q4 su tutti gli expert freddi | Richiede un GGUF mixed-quant preparato o supporto del motore: non è un flag magico su un file Q2 unico |
| **Contesto adattivo**: budget token da RAM/VRAM, sliding window, prompt-cache reuse, compattazione chat con riassunto, RAG a chunk | Conversazioni lunghe senza KV che esplode in RAM; TTFT minore con prompt cache | Riassunti perdono dettaglio; sliding window dimentica l'inizio; flag da verificare sulla versione del motore |
| **Speculative decoding**: MTP se il modello lo supporta, altrimenti draft piccolo o n-gram, con fallback dichiarato | Token extra "gratis" quando il draft indovina | Draft occupa VRAM/RAM; se il modello non supporta MTP e non c'è spazio, si spegne senza fingere |
| **CPU ibrida i7-13**: P-core per compute expert, E-core per I/O/prefetch, cap thread anti-termica, batch/ubatch tarati, flash-attention, mmap + readahead expert streaming double-buffer (policy) | Meno contesa e throttling, prefetch nasconde latenza SSD | AVX2 (niente AVX-512 consumer) resta il tetto CPU; hugepages/mlock solo opzionali dichiarati (RAM bloccata); double-buffer dipende dal supporto motore |
| **Governatore potenza/termica**: profili Silenzioso / Bilanciato / Studio 35B con target CPU/GPU, contesto, thread, cache; pausa render background durante inferenza e viceversa | Il laptop non "schizza al massimo": decisioni pure e testate da temperatura/utilizzo/batteria | Ridurre thread/contesto riduce velocità/qualità: è il compromesso dichiarato del profilo |
| **Autotune misurato**: griglia piccola (quant, `--n-cpu-moe`, ctx, ubatch, thread, KV), comandi `llama-bench`, scoring da tok/s generazione + TTFT + picchi RAM/VRAM + penalità termica, profilo migliore salvato JSON locale | La configurazione migliore per **la tua** macchina, misurata, non copiata da un forum | Richiede qualche minuto di benchmark reale sulla macchina; i numeri valgono per quel modello/quant/termica |

CLI: `vtool-cli models autotune-plan --ram-gb 16 --vram-gb 8` stampa
griglia e comandi; `vtool-cli models score <file>` valuta risultati
llama-bench (JSON o righe chiave=valore) e indica il profilo migliore.
In interfaccia (tab Modelli AI): selettore Silenzioso/Bilanciato/Studio
35B, slider contesto e target termico, stima hit-rate cache expert e
tier aggiornati, con gli avvisi di sempre.

Limite chiaro, ripetuto perché conta: con RTX 4060 Laptop 8 GB, i7-13
e 16 GB RAM, il 35B ottimizzato è un esperimento ben governato —
quant estremo, expert su CPU AVX2, possibile mmap SSD, termica da
laptop. Il quotidiano resta 7B Q4/Q5 in modalità Assistente e 3B/1,5B
Q4 in modalità Compositing (sezione 18).
