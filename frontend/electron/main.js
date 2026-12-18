// VTool Desktop — Electron shell (6.5.1.0)
// Fixes: clearer backend errors, retry, party/music routes, safe external links,
// single-instance lock, graceful shutdown.
const { app, BrowserWindow, shell, Menu, dialog } = require("electron");
const { spawn } = require("child_process");
const http = require("http");
const path = require("path");

const PORT = Number(process.env.VTOOL_PORT || 8765);
const URL = `http://127.0.0.1:${PORT}`;
let backend = null;
let backendError = null;
let mainWindow = null;

// Single instance
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });
}

function backendUp() {
  return new Promise((resolve) => {
    const req = http.get(`${URL}/api/v3/health`, (res) => {
      resolve(res.statusCode === 200);
    });
    req.on("error", () => {
      // fallback legacy health
      const req2 = http.get(`${URL}/api/health`, (res2) => resolve(res2.statusCode === 200));
      req2.on("error", () => resolve(false));
      req2.setTimeout(600, () => {
        req2.destroy();
        resolve(false);
      });
    });
    req.setTimeout(800, () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function ensureBackend() {
  if (await backendUp()) return true;
  const python =
    process.env.VTOOL_PYTHON || (process.platform === "win32" ? "python" : "python3");
  const root = process.env.VTOOL_ROOT || path.resolve(__dirname, "..", "..");
  backendError = null;
  try {
    backend = spawn(python, ["-m", "vtool", "web", "--port", String(PORT)], {
      cwd: root,
      stdio: "pipe",
      env: { ...process.env, PYTHONUTF8: "1" },
    });
  } catch (err) {
    backendError = err;
    return false;
  }
  backend.on("error", (err) => {
    backendError = err;
  });
  backend.on("exit", (code) => {
    if (code && code !== 0) {
      backendError = new Error(`backend exited with code ${code}`);
    }
  });
  for (let i = 0; i < 50; i++) {
    if (await backendUp()) return true;
    if (backendError) return false;
    await new Promise((r) => setTimeout(r, 200));
  }
  backendError = backendError || new Error("backend not responding on " + URL);
  return false;
}

function backendErrorPage() {
  const msg = String((backendError && backendError.message) || "unknown error").replace(
    /[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])
  );
  const html = `<!doctype html><meta charset="utf-8"><title>VTool</title>
<body style="background:#0a0a0a;color:#f5f5f5;font-family:system-ui;padding:2rem;max-width:40rem">
<h1>VTool — backend offline</h1>
<p>Electron needs the local API (<code>python -m vtool web</code>).</p>
<p><code>${msg}</code></p>
<ol>
<li>Python 3.11+ and <code>pip install -r requirements.txt</code></li>
<li>Or run <code>bootstrap/bootstrap.sh --yes</code> / <code>bootstrap.bat --yes</code></li>
<li>Set <code>VTOOL_PYTHON</code> and <code>VTOOL_ROOT</code> if needed</li>
</ol>
<p>API v3 health: <code>${URL}/api/v3/health</code></p>
</body>`;
  return "data:text/html;charset=utf-8," + encodeURIComponent(html);
}

function attachWindowGuards(win) {
  win.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e, url) => {
    if (!url.startsWith(URL) && !url.startsWith("data:")) {
      e.preventDefault();
      shell.openExternal(url);
    }
  });
}

async function loadApp(win, hash) {
  const ok = await ensureBackend();
  await win.loadURL(ok ? URL + (hash || "") : backendErrorPage());
}

async function createWindow(hash) {
  const win = new BrowserWindow({
    width: 1280,
    height: 860,
    backgroundColor: "#0a0a0a",
    title: "VTool",
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  if (!mainWindow) mainWindow = win;
  attachWindowGuards(win);
  win.once("ready-to-show", () => win.show());
  await loadApp(win, hash || "");
  return win;
}

function buildMenu() {
  return Menu.buildFromTemplate([
    {
      label: "VTool",
      submenu: [
        { label: "Home", click: () => createWindow("") },
        { label: "Search", click: () => createWindow("/#/search") },
        { label: "Anime Party (WebRTC)", click: () => createWindow("/#/anime-party") },
        { label: "Music offline", click: () => createWindow("/#/music") },
        { label: "Catalog VL", click: () => createWindow("/#/catalog") },
        { type: "separator" },
        {
          label: "Reload backend page",
          click: async () => {
            if (mainWindow) await loadApp(mainWindow, "");
          },
        },
        { type: "separator" },
        { role: "quit" },
      ],
    },
    {
      label: "Edit",
      submenu: [
        { role: "copy" },
        { role: "paste" },
        { role: "selectAll" },
      ],
    },
    {
      label: "View",
      submenu: [
        { role: "reload" },
        { role: "toggleDevTools" },
        { role: "togglefullscreen" },
      ],
    },
  ]);
}

app.whenReady().then(async () => {
  Menu.setApplicationMenu(buildMenu());
  await createWindow("");
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow("");
  });
});

app.on("window-all-closed", () => {
  if (backend && !backend.killed) {
    try {
      backend.kill();
    } catch (_) {}
  }
  if (process.platform !== "darwin") app.quit();
});

app.on("before-quit", () => {
  if (backend && !backend.killed) {
    try {
      backend.kill();
    } catch (_) {}
  }
});
