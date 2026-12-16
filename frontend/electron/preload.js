// Bridge minimo e sicuro: nessuna API Node esposta alla pagina.
const { contextBridge } = require("electron");
contextBridge.exposeInMainWorld("vtoolDesktop", {
  platform: process.platform,
  version: "6.5.0",
});
