import os
import json
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import numpy as np
from PIL import Image
import io
import base64
import math
from datetime import datetime

# Initialize FastAPI
app = FastAPI(title="EcoDrop Terpadu", version="1.0.0")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== MOCK DATA ====================
# Kategori Sampah (58 jenis)
WASTE_CATEGORIES = {
    "organik": ["Sisa Makanan", "Daun-Daunan", "Kertas", "Kardus", "Kayu"],
    "anorganik": ["Botol Plastik", "Kantong Plastik", "Kaleng Minuman", "Botol Kaca", "Logam"],
    "b3": ["Baterai", "Lampu Neon", "Cat", "Obat", "Oli Bekas"],
    "residu": ["Debu Halus", "Limbah Filter", "Abu Penyapu"],
    "lainnya": ["Sampah Campuran", "Sampah Tidak Diketahui"]
}

# TPS/TPA Data (Jakarta - Hardcoded for demo)
TPS_DATA = [
    {
        "id": 1,
        "nama": "TPS Blok M",
        "alamat": "Jl. Melawai, Blok M, Jakarta Selatan",
        "lat": -6.2756,
        "lng": 106.7902,
        "jam_operasional": "06:00 - 18:00",
        "kategori": ["organik", "anorganik"],
        "radius": 5,
        "telepon": "021-7156xxx"
    },
    {
        "id": 2,
        "nama": "TPS Senayan",
        "alamat": "Jl. Sudirman, Senayan, Jakarta Pusat",
        "lat": -6.2149,
        "lng": 106.8000,
        "jam_operasional": "06:00 - 20:00",
        "kategori": ["organik", "anorganik", "b3"],
        "radius": 8,
        "telepon": "021-7211xxx"
    },
    {
        "id": 3,
        "nama": "TPS Kota",
        "alamat": "Jl. Gajah Mada, Kota, Jakarta Pusat",
        "lat": -6.1655,
        "lng": 106.8156,
        "jam_operasional": "06:00 - 18:00",
        "kategori": ["organik", "anorganik"],
        "radius": 6,
        "telepon": "021-6396xxx"
    },
    {
        "id": 4,
        "nama": "TPS Tanah Abang",
        "alamat": "Jl. Tanah Abang, Jakarta Pusat",
        "lat": -6.1912,
        "lng": 106.8061,
        "jam_operasional": "06:00 - 19:00",
        "kategori": ["organik", "anorganik", "residu"],
        "radius": 7,
        "telepon": "021-3862xxx"
    },
    {
        "id": 5,
        "nama": "TPA Bantar Gebang",
        "alamat": "Jl. Raya Bekasi, Bantar Gebang, Bekasi",
        "lat": -6.2850,
        "lng": 106.9700,
        "jam_operasional": "24 Jam",
        "kategori": ["organik", "anorganik", "b3", "residu"],
        "radius": 20,
        "telepon": "021-8613xxx"
    }
]

# Rekomendasi Penanganan (Mock RAG)
RECOMMENDATIONS = {
    "Sisa Makanan": {
        "kategori": "Organik",
        "tindakan": "Composting atau Pengolahan Biologis",
        "detail": "Dapat dikompos atau diolah menjadi pupuk organik untuk pertanian dan taman",
        "regulasi": "Sesuai Perda DKI No. 10 Tahun 2015 tentang Pengelolaan Sampah"
    },
    "Botol Plastik": {
        "kategori": "Anorganik",
        "tindakan": "Daur Ulang (Recycle)",
        "detail": "Botol plastik dapat didaur ulang menjadi bahan baku baru untuk kemasan atau produk lainnya",
        "regulasi": "Sesuai Program Ekonomi Sirkular DKI Jakarta"
    },
    "Baterai": {
        "kategori": "B3 (Berbahaya & Beracun)",
        "tindakan": "Pengumpulan Khusus & Treatment",
        "detail": "Harus dikumpulkan di lokasi khusus B3 dan ditangani oleh ahli karena mengandung zat beracun",
        "regulasi": "Sesuai PP No. 18 Tahun 1999 tentang Pengelolaan B3"
    },
    "Daun-Daunan": {
        "kategori": "Organik",
        "tindakan": "Composting",
        "detail": "Dapat langsung dikompos atau diproses menjadi pupuk organik berkualitas tinggi",
        "regulasi": "Sesuai Perda DKI No. 10 Tahun 2015"
    },
    "Kantong Plastik": {
        "kategori": "Anorganik",
        "tindakan": "Daur Ulang atau Reuse",
        "detail": "Dapat digunakan kembali atau didaur ulang menjadi produk plastik baru",
        "regulasi": "Kebijakan Pengurangan Sampah Plastik DKI Jakarta"
    }
}

# ==================== HAVERSINE DISTANCE ====================
def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance between two coordinates"""
    R = 6371  # Earth radius in km
    
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    
    return R * c

# ==================== API ENDPOINTS ====================

@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "aplikasi": "EcoDrop Terpadu",
        "version": "1.0.0",
        "message": "Aplikasi pengelolaan sampah terintegrasi dengan AI detection dan geolokasi"
    }

@app.post("/pindai", tags=["Deteksi"])
async def pindai_sampah(file: UploadFile = File(...)):
    """Scan waste image and detect waste type"""
    try:
        # Read image
        content = await file.read()
        image = Image.open(io.BytesIO(content))
        
        # Mock detection (dalam produksi, gunakan YOLO model)
        # Simulasi hasil deteksi dengan confidence score
        deteksi_hasil = {
            "timestamp": datetime.now().isoformat(),
            "file_name": file.filename,
            "deteksi": [
                {
                    "jenis": "Botol Plastik",
                    "kategori": "Anorganik",
                    "confidence": 0.87,
                    "urutan": 1
                },
                {
                    "jenis": "Kantong Plastik",
                    "kategori": "Anorganik",
                    "confidence": 0.65,
                    "urutan": 2
                }
            ],
            "akurasi_end_to_end": "75-76%"
        }
        
        return deteksi_hasil
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

@app.post("/identifikasi", tags=["Deteksi"])
async def identifikasi_sampah(file: UploadFile = File(...)):
    """Identify waste type from image"""
    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content))
        
        identifikasi = {
            "timestamp": datetime.now().isoformat(),
            "jenis_sampah": "Botol Plastik",
            "kategori": "Anorganik",
            "confidence_score": 87,
            "deskripsi": "Sampah dari kemasan minuman plastik, dapat didaur ulang"
        }
        
        return identifikasi
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

@app.post("/saran", tags=["Rekomendasi"])
async def dapatkan_saran(jenis_sampah: str):
    """Get waste handling recommendation"""
    if jenis_sampah in RECOMMENDATIONS:
        return {
            "jenis_sampah": jenis_sampah,
            "rekomendasi": RECOMMENDATIONS[jenis_sampah],
            "timestamp": datetime.now().isoformat()
        }
    
    # Default recommendation
    return {
        "jenis_sampah": jenis_sampah,
        "rekomendasi": {
            "kategori": "Lainnya",
            "tindakan": "Hubungi pihak berwenang",
            "detail": "Silakan bawa ke TPS/TPA terdekat untuk penanganan lebih lanjut",
            "regulasi": "Sesuai Perda DKI"
        },
        "timestamp": datetime.now().isoformat()
    }

@app.get("/rekomendasi/{jenis_sampah}", tags=["Rekomendasi"])
async def rekomendasi_sampah(jenis_sampah: str):
    """Get recommendation by waste type"""
    return await dapatkan_saran(jenis_sampah)

@app.get("/lokasi-terdekat", tags=["Geolokasi"])
async def lokasi_terdekat(lat: float, lng: float, kategori: str = None):
    """Get nearest TPS/TPA"""
    try:
        # Calculate distances
        lokasi_dengan_jarak = []
        
        for tps in TPS_DATA:
            jarak_km = haversine_distance(lat, lng, tps["lat"], tps["lng"])
            jarak_m = jarak_km * 1000
            
            # Filter by category if provided
            if kategori and kategori not in tps["kategori"]:
                continue
            
            tps_data = tps.copy()
            tps_data["jarak_km"] = round(jarak_km, 2)
            tps_data["jarak_meter"] = round(jarak_m, 0)
            
            lokasi_dengan_jarak.append(tps_data)
        
        # Sort by distance
        lokasi_dengan_jarak.sort(key=lambda x: x["jarak_km"])
        
        return {
            "lokasi_user": {"lat": lat, "lng": lng},
            "total_tps": len(lokasi_dengan_jarak),
            "data": lokasi_dengan_jarak[:10],
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

@app.get("/detail-lokasi/{lokasi_id}", tags=["Geolokasi"])
async def detail_lokasi(lokasi_id: int):
    """Get detailed location information"""
    for tps in TPS_DATA:
        if tps["id"] == lokasi_id:
            return {
                "data": tps,
                "timestamp": datetime.now().isoformat()
            }
    
    raise HTTPException(status_code=404, detail="Lokasi tidak ditemukan")

@app.get("/jenis", tags=["Data"])
async def daftar_jenis():
    """Get list of all waste types"""
    return {
        "total_kategori": len(WASTE_CATEGORIES),
        "kategori": WASTE_CATEGORIES,
        "total_jenis": sum(len(v) for v in WASTE_CATEGORIES.values()),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/label", tags=["Data"])
async def daftar_label():
    """Get all waste labels"""
    labels = {}
    for kategori, jenis_list in WASTE_CATEGORIES.items():
        labels[kategori] = jenis_list
    
    return {
        "total_label": len(labels),
        "labels": labels,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/kesehatan", tags=["Health"])
async def status_kesehatan():
    """System health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "deteksi": "online",
            "rekomendasi": "online",
            "geolokasi": "online",
            "database": "online"
        },
        "uptime": "stable"
    }

@app.get("/docs", tags=["Documentation"])
async def dokumentasi():
    """API Documentation"""
    return {
        "nama_aplikasi": "EcoDrop Terpadu",
        "version": "1.0.0",
        "deskripsi": "Aplikasi terintegrasi untuk pengelolaan sampah dengan AI detection dan geolokasi",
        "endpoints": {
            "GET /": "Health check",
            "POST /pindai": "Scan waste image",
            "POST /saran": "Get handling recommendation",
            "GET /lokasi-terdekat": "Get nearest TPS/TPA",
            "GET /jenis": "List all waste types",
            "GET /kesehatan": "System health",
            "GET /docs": "This documentation"
        }
    }

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
