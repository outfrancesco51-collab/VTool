import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

// Vue UI builds to dist-app/ so it never clobbers the typed TS client
// in dist/. The Python server serves it at /app (see vtool/web.py);
// in dev, /api is proxied to the local VTool backend on :8765.
export default defineConfig({
  plugins: [vue()],
  base: "/app/",
  build: { outDir: "dist-app", emptyOutDir: true },
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
});
