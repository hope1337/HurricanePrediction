# Hurricane Track Demo — Trực quan hoá quỹ đạo bão (offline)

Giao diện web một trang (Vite + React + TypeScript) trực quan hoá đường đi thực tế
và dự báo của 7 model config-C trên 6 cơn bão thuộc tập test (2021–2024).

Stack: MapLibre GL JS (nền vector Natural Earth local, không tile online) +
deck.gl (Path/Trips/Scatterplot/Polygon) + ECharts + Tailwind CSS + Zustand + Framer Motion.

## 1. Sinh dữ liệu (bắt buộc trước khi mở)

Từ thư mục gốc repo:

```bash
python scripts/export_demo_data.py
```

Tạo `demo/public/data/storms.json` (~535 KB): track quan sát + gió/áp suất
(USA_WIND/USA_PRES) + dự báo 7 model theo từng thời điểm khởi tạo + sai số theo lead time.

## 2. Cài đặt & chạy (cần Node ≥ 18)

```bash
cd demo
npm install
npm run dev        # dev server (http://localhost:5173)
```

Hoặc build bản tĩnh rồi chạy preview (không phụ thuộc CDN):

```bash
cd demo
npm run build
npm run preview    # http://localhost:5173 (cùng cổng dev — chỉ chạy một trong hai)
```

Mọi thứ đều chạy offline: dữ liệu (`public/data/storms.json`) và nền bản đồ
(`public/geo/*.geojson` từ Natural Earth 110m) đều nằm trong project, không gọi CDN/tile online.

### 2b. Chạy trên server qua reverse proxy (vd. code-server `/proxy/<port>/`)

`vite.config.ts` đã cấu hình sẵn `host: '0.0.0.0'` (listen IPv4 mọi interface),
`allowedHosts: true` (bỏ chặn Host header của proxy) và `base: './'`.

Với proxy dạng path `/proxy/5173/`, **dùng bản build tĩnh (`preview`), không dùng `dev`**:

```bash
cd demo
npm run build
npm run preview        # listen 0.0.0.0:5173
```

Rồi mở `https://<server>/proxy/5173/` (đúng port preview đang chạy).
`preview.port` đặt bằng 5173 để khớp URL `/proxy/5173/`; nếu đổi port, đổi cả port trong URL
(vd. preview cổng 4173 → `/proxy/4173/`).

Vì sao không dùng `npm run dev` qua proxy này: route `/proxy/<port>/` của code-server
**strip** tiền tố `/proxy/<port>` trước khi chuyển tiếp, trong khi dev server của Vite
sinh đường dẫn **tuyệt đối** (`/@vite/client`, `/src/main.tsx`) → trình duyệt request
vào gốc domain, proxy không định tuyến → 404. Bản build tĩnh dùng đường dẫn **tương đối**
(`./assets/...`, `./data/...`) nên hoạt động đúng dưới mọi path con.
Dev (`npm run dev`, cổng 5173) vẫn dùng tốt khi mở trực tiếp trên máy: `http://localhost:5173`.

## 3. Các chức năng

- Bản đồ nền tối, tự zoom theo cơn bão đang chọn.
- Đường đi thực tế (nét liền, tô màu theo gió 1-phút, thang Saffir–Simpson).
- Dự báo từng model (nét đứt, màu riêng) + vùng bất định P90 theo lead time.
- Thanh trượt thời gian + play/pause (TripsLayer với vệt đuôi mờ dần).
- Chọn thời điểm khởi tạo dự báo bằng dropdown.
- Sidebar: chọn bão, bật/tắt model, thẻ gió/áp suất/cấp bão.
- Biểu đồ sai số (ECharts) — click điểm để nối vị trí dự báo ↔ thực tế trên bản đồ.
- Bảng so sánh model (ADE/FDE/+6h/+24h/+48h), hai chú giải cường độ.

## 4. Ghi chú

- Horizon dự báo tối đa 48h (8 bước × 6h) — không có 72h.
- Gió/áp suất lấy từ JTWC (`USA_WIND`/`USA_PRES`), độ phủ tốt nhất ở khu vực Tây Bắc TBD.
- Các checkpoint A/B (ablation) không được đưa vào demo mặc định.
