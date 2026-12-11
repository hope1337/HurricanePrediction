import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Chạy sau reverse proxy (vd: code-server `/proxy/5173/`):
// - `host: '0.0.0.0'`: listen trên mọi interface IPv4 (mặc định Vite chỉ bind `::1`/localhost).
// - `allowedHosts: true`: bỏ chặn Host header của proxy.
// - `base: './'`: đường dẫn asset tương đối để hoạt động dưới mọi path con.
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
    allowedHosts: true,
  },
  // Preview chạy cùng cổng 5173 để khớp URL proxy sẵn có `/proxy/5173/`.
  // Chỉ chạy MỘT trong hai (dev hoặc preview) tại một thời điểm vì dùng chung cổng.
  preview: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
    allowedHosts: true,
  },
})
