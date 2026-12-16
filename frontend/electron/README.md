# VTool Desktop (Electron)

Shell desktop sopra la UI web locale di VTool (stesso backend Python).

```bash
cd frontend/electron
npm install
npm start          # avvia backend python -m vtool web se serve
npm run dist       # installer Windows NSIS / Linux AppImage+deb / macOS dmg
```

Variabili: `VTOOL_PORT` (8765), `VTOOL_PYTHON`, `VTOOL_ROOT`.
Sicurezza: contextIsolation, sandbox, niente nodeIntegration; link
esterni aperti nel browser di sistema.
