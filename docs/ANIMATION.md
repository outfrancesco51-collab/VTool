# Animation studio (v6.5)

Hand-drawn first, **non-generative**: VTool never draws for you. It
assists with palette extraction, colour search, stroke stabilisation
(Chaikin smoothing of *your* points), perspective guides, onion-skin
and timing/xsheet plans.

## App interchange (honest limits)

| App | Palette | Project |
|---|---|---|
| OpenToonz | `.gpl` `.aco` `.ase` | bundle: palette + xsheet CSV + manifest |
| Clip Studio Paint | `.aco` `.ase` | asset bundle (`.clip` is proprietary, never rewritten) |
| Procreate | `.swatches` | asset bundle (`.procreate` is proprietary) |
| Photoshop | `.aco` `.ase` | asset bundle |

```bash
python -m vtool anim apps
python -m vtool anim palette-frame --path frame.png --out palette.gpl
python -m vtool anim palette-import --path palette.ase
python -m vtool anim bundle --app procreate --path palette.aco --out bundle.zip
python -m vtool anim timing --frames 48 --fps 12
```

## Palette from a frame

Deterministic k-means++ over the downscaled frame: each colour gets
hex/RGB/HSV, share of frame, and can be exported to any format above.

## RL colour finder

```bash
python -m vtool anim color blu desaturato non elettrico
python -m vtool anim color-feedback blu desaturato --base 5b7fa6 --answer quasi
```

Requests (IT/EN: desaturato/sbiadito, acceso/elettrico, scuro/chiaro)
become HSV targets. Scores are mathematical: Gaussian hue/saturation/
value terms + CIE76 DeltaE. A contextual bandit + Q-learning policy
over HSV nudges (dH/dS/dV) learns from **yes / no / almost** feedback
(reward +1 / -1 / +0.35 plus score-delta shaping, UCB exploration,
TD updates), persisted in `~/.vtool/palette_rl.json`. The more you
answer, the closer its proposals land to your taste — like RLHF
thumbs-up/down in chatbots, applied to colour.
