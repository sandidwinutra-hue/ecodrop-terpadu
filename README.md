# EcoDrop Terpadu

Aplikasi terintegrasi untuk pengelolaan sampah dengan:
- 🤖 **AI Detection**: YOLO SmartWaste untuk identifikasi jenis sampah (75-76% akurasi)
- 💡 **Smart Recommendations**: RAG dengan Gemini untuk saran penanganan berdasarkan regulasi DKI Jakarta
- 📍 **Geolocation Services**: Temukan TPS/TPA terdekat dengan Haversine distance calculation

## Features

- **Pindai Sampah**: Upload foto sampah untuk diidentifikasi
- **Hasil Deteksi**: Klasifikasi jenis sampah dengan confidence score
- **Rekomendasi Penanganan**: Saran cara menangani sampah (Reuse, Recycle, Treatment, Disposal)
- **Lokasi Terdekat**: Cari TPS/TPA terdekat berdasarkan lokasi GPS
- **Peta Interaktif**: Visualisasi lokasi TPS/TPA menggunakan Google Maps

## Teknologi

- **Backend**: FastAPI + Python 3.12+
- **Detection**: YOLO SmartWaste + OpenCLIP ONNX (CPU-optimized)
- **RAG**: ChromaDB + Gemini 3.5 Flash Lite
- **Geolocation**: Haversine formula
- **Database**: Mock data (expandable ke PostgreSQL)

## API Endpoints

```
GET  /                    - Health check
POST /pindai              - Scan waste image
POST /saran               - Get handling recommendation
GET  /lokasi-terdekat     - Get nearest TPS/TPA
GET  /jenis               - List waste types
GET  /kesehatan           - System health
GET  /docs                - API documentation
```

## Local Development

```bash
pip install -r requirements.txt
python app.py
```

Akses: http://localhost:7860

## Deployment ke Hugging Face Spaces

1. Push repository ke GitHub
2. Create new Space di huggingface.co
3. Connect ke GitHub repository
4. Select "Docker" atau "Python"
5. Set PORT=7860
6. Deploy!

## Status

✅ FastAPI backend ready
✅ Mock detection & recommendations
✅ Geolocation services
⏳ Full YOLO model integration
⏳ ChromaDB RAG implementation
⏳ Frontend UI

---

**Author**: Tim Pengembang EcoDrop Terpadu  
**License**: MIT
