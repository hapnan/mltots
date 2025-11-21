# Lead Scoring API - Deployment Guide

REST API untuk prediksi Lead Scoring menggunakan Deep Learning (TensorFlow) dengan FastAPI.

## 📋 Fitur

-   ✅ **Single Prediction**: Prediksi lead score untuk satu nasabah
-   ✅ **Batch Prediction**: Prediksi lead score untuk multiple nasabah (hingga 1000)
-   ✅ **Auto Documentation**: Swagger UI dan ReDoc otomatis
-   ✅ **Type Validation**: Validasi input menggunakan Pydantic
-   ✅ **Health Check**: Endpoint untuk monitoring
-   ✅ **Docker Support**: Containerized deployment
-   ✅ **CORS Enabled**: Siap untuk integrasi frontend

## 🚀 Quick Start

### 1. Persiapan Model

Jalankan notebook `Copy_of_CS_FIX.ipynb` hingga selesai untuk menghasilkan folder `saved_models/` yang berisi:

-   `lead_scoring_model.h5` - TensorFlow model
-   `preprocessor.pkl` - Scikit-learn preprocessing pipeline
-   `model_metadata.pkl` - Metadata model

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run API (Development)

```bash
python main.py
```

Atau menggunakan uvicorn langsung:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API akan berjalan di: `http://localhost:8000`

### 4. Akses Documentation

-   **Swagger UI**: http://localhost:8000/docs
-   **ReDoc**: http://localhost:8000/redoc

## 🐳 Docker Deployment

### Build Image

```bash
docker build -t lead-scoring-api .
```

### Run Container

```bash
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/saved_models:/app/saved_models:ro \
  --name lead-scoring-api \
  lead-scoring-api
```

### Atau menggunakan Docker Compose

```bash
docker-compose up -d
```

## 📡 API Endpoints

### 1. Health Check

```bash
GET /health
```

Response:

```json
{
    "status": "healthy",
    "model_loaded": true,
    "preprocessor_loaded": true,
    "model_type": "deep_learning_neural_network",
    "n_features": 51
}
```

### 2. Single Prediction

```bash
POST /predict
Content-Type: application/json
```

Request body:

```json
{
    "age": 56,
    "job": "housemaid",
    "marital": "married",
    "education": "basic.4y",
    "default": "no",
    "housing": "no",
    "loan": "no",
    "contact": "telephone",
    "month": "may",
    "day_of_week": "mon",
    "duration": 261,
    "campaign": 1,
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent",
    "emp.var.rate": 1.1,
    "cons.price.idx": 93.994,
    "cons.conf.idx": -36.4,
    "euribor3m": 4.857,
    "nr.employed": 5191.0
}
```

Response:

```json
{
    "lead_score": 0.8524,
    "prediction": 1,
    "confidence": "High",
    "recommendation": "High priority - Contact immediately with personalized offer"
}
```

### 3. Batch Prediction

```bash
POST /predict/batch
Content-Type: application/json
```

Request body:

```json
{
  "customers": [
    {
      "age": 56,
      "job": "housemaid",
      ...
    },
    {
      "age": 32,
      "job": "technician",
      ...
    }
  ]
}
```

Response:

```json
{
  "predictions": [
    {
      "lead_score": 0.8524,
      "prediction": 1,
      "confidence": "High",
      "recommendation": "High priority - Contact immediately"
    },
    ...
  ],
  "total_customers": 2,
  "high_priority_count": 1,
  "average_score": 0.7125
}
```

### 4. Model Info

```bash
GET /model/info
```

Response:

```json
{
    "model_metadata": {
        "n_features": 51,
        "model_type": "deep_learning_neural_network",
        "framework": "tensorflow_keras",
        "input_shape": [51]
    },
    "status": "Model loaded and ready"
}
```

## 🧪 Testing API

### Menggunakan cURL

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @test_customer.json
```

### Menggunakan Python

```python
import requests

# Single prediction
url = "http://localhost:8000/predict"
data = {
    "age": 56,
    "job": "housemaid",
    "marital": "married",
    # ... semua field lainnya
}

response = requests.post(url, json=data)
print(response.json())
```

### Menggunakan Swagger UI

Buka `http://localhost:8000/docs` dan test langsung dari browser!

## 📊 Response Interpretation

### Lead Score

-   **0.0 - 1.0**: Probabilitas nasabah akan deposit
-   **> 0.7**: High confidence
-   **0.4 - 0.7**: Medium confidence
-   **< 0.4**: Low confidence

### Prediction

-   **0**: No Deposit (predicted)
-   **1**: Deposit (predicted)

### Recommendations

API memberikan rekomendasi aksi untuk sales team berdasarkan score:

-   **High priority**: Contact immediately dengan personalized offer
-   **Medium-High priority**: Contact dalam 24 jam
-   **Medium priority**: Follow up dalam 2-3 hari
-   **Low priority**: Consider nurturing campaign atau newsletter

## 🚢 Production Deployment

### Environment Variables (Optional)

Buat file `.env`:

```
LOG_LEVEL=info
MODEL_DIR=saved_models
PORT=8000
```

### Reverse Proxy (Nginx)

Contoh konfigurasi Nginx:

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Production Server

Untuk production, gunakan Gunicorn dengan multiple workers:

```bash
pip install gunicorn

gunicorn main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --access-logfile - \
  --error-logfile -
```

## 🔧 Troubleshooting

### Model tidak ter-load

```
Error: Model not found at saved_models/lead_scoring_model.h5
```

**Solution**: Pastikan sudah menjalankan notebook dan folder `saved_models/` ada.

### Port sudah digunakan

```
Error: Address already in use
```

**Solution**: Gunakan port lain dengan flag `--port 8001` atau kill process yang menggunakan port 8000.

### TensorFlow warning

```
Warning: TensorFlow not compiled with CPU optimizations
```

**Solution**: Warning ini normal dan tidak mempengaruhi functionality. Untuk production, gunakan TensorFlow yang dicompile dengan optimizations.

## 📁 Project Structure

```
mltots/
├── api/
│   └── schemas.py          # Pydantic models
├── saved_models/
│   ├── lead_scoring_model.h5
│   ├── preprocessor.pkl
│   └── model_metadata.pkl
├── main.py                 # FastAPI application
├── requirements.txt        # Dependencies
├── Dockerfile              # Docker configuration
├── docker-compose.yml      # Docker Compose
├── README.md              # This file
└── Copy_of_CS_FIX.ipynb   # Training notebook
```

## 🔐 Security Considerations

1. **CORS**: Update `allow_origins` di `main.py` untuk production
2. **Rate Limiting**: Consider using middleware untuk rate limiting
3. **Authentication**: Add API key atau JWT authentication jika diperlukan
4. **HTTPS**: Gunakan HTTPS di production (via Nginx/Traefik)
5. **Input Validation**: Sudah ter-handle oleh Pydantic schemas

## 📈 Performance Tips

1. **Batch Processing**: Gunakan `/predict/batch` untuk multiple predictions
2. **Caching**: Consider caching untuk frequent predictions
3. **Load Balancing**: Deploy multiple instances dengan load balancer
4. **GPU**: Untuk throughput lebih tinggi, deploy di server dengan GPU

## 📞 Support

Untuk pertanyaan atau issues, silakan buat issue di repository ini.

## 📄 License

[Your License Here]

---

**Built with ❤️ using FastAPI and TensorFlow**
