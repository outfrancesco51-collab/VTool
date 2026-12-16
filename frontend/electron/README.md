# VTool Desktop (Electron)

Shell desktop sopra la UI web locale di VTool (stesso backend Python).

```bash
# Icone richieste da electron-builder (assets/icon.ico + icon-512.png,
# generate con Pillow; la CI le genera da sola):
python tools/make_icon.py          # dalla root del repo

cd frontend/electron
npm install                        # nessun package-lock nel repo: npm ci non e' usabile
npm run typecheck                  # node --check main.js preload.js
npm start                          # avvia backend python -m vtool web se serve
npm run pack                       # electron-builder --dir (app unpacked, come in CI)
npm run dist                       # installer: Windows NSIS / Linux AppImage / macOS dmg
```

Il frontend TypeScript si verifica dalla root con
`npm --prefix frontend install && npm --prefix frontend run typecheck && npm --prefix frontend run build`.

Variabili: `VTOOL_PORT` (8765), `VTOOL_PYTHON`, `VTOOL_ROOT`.
Se Python/VTool mancano, la finestra mostra una pagina di errore con
le alternative (bootstrap senza Python, variabili da impostare)
invece di restare bianca.
Sicurezza: contextIsolation, sandbox, niente nodeIntegration; link
esterni aperti nel browser di sistema.
