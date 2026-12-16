// VTool Desktop: shell Electron sopra la UI web locale di VTool.
// Avvia il backend Python (python -m vtool web) se non gia' attivo,
// poi carica http://127.0.0.1:8765 in una finestra nativa sicura.
const { app, BrowserWindow, shell, Menu } = require("electron");
const { spawn } = require("child_process");
const http = require("http");
const path = require("path");

const PORT = process.env.VTOOL_PORT || 8765;
const URL = `http://127.0.0.1:${PORT}`;
let backend = null;

function backendUp() {
  return new Promise((resolve) => {
    const req = http.get(`${URL}/api/health`, (res) => resolve(res.statusCode === 200));
    req.on("error", () => resolve(false));
    req.setTimeout(800, () => { req.destroy(); resolve(false); });
  });
}

let backendError = null;

async function ensureBackend() {
  if (await backendUp()) return true;
  const python = process.env.VTOOL_PYTHON || (process.platform === "win32" ? "python" : "python3");
  const root = process.env.VTOOL_ROOT || path.resolve(__dirname, "..", "..");
  backendError = null;
  backend = spawn(python, ["-m", "vtool", "web", "--port", String(PORT)],
                  { cwd: root, stdio: "inherit" });
  // Senza Python (o senza VTool in VTOOL_ROOT) spawn emette "error":
  // senza handler l'app resterebbe su una pagina bianca/in caricamento.
  backend.on("error", (err) => { backendError = err; });
  backend.on("exit", (code) => {
    if (code) backendError = new Error(`backend uscito con codice ${code}`);
  });
  for (let i = 0; i < 40; i++) {
    if (await backendUp()) return true;
    if (backendError) return false;
    await new Promise((r) => setTimeout(r, 250));
  }
  backendError = backendError || new Error("backend non risponde su " + URL);
  return false;
}

function backendErrorPage() {
  const msg = String((backendError && backendError.message) || "errore sconosciuto")
    .replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const html = `<!doctype html><meta charset="utf-8"><title>VTool</title>
<body style="background:#0a0a0a;color:#f5f5f5;font-family:system-ui;padding:2rem">
<h1>VTool: backend Python non avviato</h1>
<p>La shell Electron ha bisogno del backend locale (<code>python -m vtool web</code>).</p>
<p>Errore: <code>${msg}</code></p>
<ul>
<li>Installa Python 3.11+ e le dipendenze (<code>pip install -r requirements.txt</code>), oppure</li>
<li>avvia <code>bootstrap/bootstrap.bat --yes</code> (Windows) /
    <code>./bootstrap/bootstrap.sh --yes</code> dal repo, oppure</li>
<li>imposta <code>VTOOL_PYTHON</code> e <code>VTOOL_ROOT</code> e riavvia.</li>
</ul></body>`;
  return "data:text/html;charset=utf-8," + encodeURIComponent(html);
}

async function loadApp(win, hash) {
  const ok = await ensureBackend();
  await win.loadURL(ok ? URL + (hash || "") : backendErrorPage());
}

async function createWindow() {
  const win = new BrowserWindow({
    width: 1280, height: 860, backgroundColor: "#0a0a0a",
    title: "VTool",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true, nodeIntegration: false, sandbox: true,
    },
  });
  win.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });
  await loadApp(win, "");
}

async function createPartyWindow() {
  const win = new BrowserWindow({ width: 1100, height: 800, backgroundColor: "#0a0a0a",
    title: "VTool Anime Party",
    webPreferences: { preload: path.join(__dirname, "preload.js"),
      contextIsolation: true, nodeIntegration: false, sandbox: true } });
  win.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });
  await loadApp(win, "/#/anime-party");
}
app.whenReady().then(() => {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: "VTool", submenu: [
      { label: "Home", click: createWindow },
      { label: "Anime Party (WebRTC)", click: createPartyWindow },
      { label: "Musica offline", click: async () => { await createWindow(); } },
      { type: "separator" }, { role: "quit" } ] } ]));
  createWindow();
});
app.on("window-all-closed", () => {
  if (backend) backend.kill();
  if (process.platform !== "darwin") app.quit();
});
app.on("activate", () => {
  if (BrowserWindow.getAllWindows().length === 0) createWindow();
});
