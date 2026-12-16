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

async function ensureBackend() {
  if (await backendUp()) return;
  const python = process.env.VTOOL_PYTHON || (process.platform === "win32" ? "python" : "python3");
  const root = process.env.VTOOL_ROOT || path.resolve(__dirname, "..", "..");
  backend = spawn(python, ["-m", "vtool", "web", "--port", String(PORT)],
                  { cwd: root, stdio: "inherit" });
  for (let i = 0; i < 40; i++) {
    if (await backendUp()) return;
    await new Promise((r) => setTimeout(r, 250));
  }
}

async function createWindow() {
  await ensureBackend();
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
  await win.loadURL(URL);
}

async function createPartyWindow() {
  await ensureBackend();
  const win = new BrowserWindow({ width: 1100, height: 800, backgroundColor: "#0a0a0a",
    title: "VTool Anime Party",
    webPreferences: { preload: path.join(__dirname, "preload.js"),
      contextIsolation: true, nodeIntegration: false, sandbox: true } });
  await win.loadURL(`${URL}/#/anime-party`);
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
