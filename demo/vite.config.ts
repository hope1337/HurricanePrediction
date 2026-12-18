import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Running behind a reverse proxy (e.g. code-server `/proxy/5173/`):
// - `host: '0.0.0.0'`: listen on every IPv4 interface (Vite binds `::1`/localhost by default).
// - `allowedHosts: true`: skip the proxy's Host header check.
// - `base: './'`: relative asset paths so the app works under any sub-path.
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
    allowedHosts: true,
  },
  // Preview uses the same port 5173 to match the existing `/proxy/5173/` URL.
  // Run only ONE of dev or preview at a time because they share the port.
  preview: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
    allowedHosts: true,
  },
})
