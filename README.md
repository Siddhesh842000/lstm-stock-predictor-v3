# 📈 Stock Price Prediction System — LSTM Neural Network


**full-stack web application that predicts next-day closing prices of 20 NSE/BSE Indian stocks using LSTM Deep Learning, deployed on AWS EC2.**

[🌐 Live Demo](http://3.110.165.131) · [📖 Documentation](#-table-of-contents) · [🚀 Quick Start](#-quick-start)

![App Screenshot](https://via.placeholder.com/900x400/0d1525/3b82f6?text=Stock+Price+Prediction+System)

</div>

---

## 📋 Table of Contents

- [About the Project](#-about-the-project)
- [Features](#-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [LSTM Model](#-lstm-model)
- [Quick Start](#-quick-start)
- [Step by Step Implementation](#-step-by-step-implementation)
- [Docker Setup](#-docker-setup)
- [AWS EC2 Deployment](#-aws-ec2-deployment)
- [CI/CD Pipeline](#-cicd-pipeline)
- [API Reference](#-api-reference)
- [Supported Stocks](#-supported-stocks)
- [Performance](#-performance)
- [Screenshots](#-screenshots)
- [Author](#-author)

---

## 🎯 About the Project

Stock market prediction is one of the most challenging problems in financial forecasting due to the **volatile, non-linear, and stochastic** nature of market data. This project applies **Long Short-Term Memory (LSTM)** neural networks to forecast the next-day closing price of 20 major NSE/BSE Indian stocks.

### 🔑 Key Innovation

> **The system solves the AWS EC2 t2.micro 1GB RAM constraint through an inference-only architecture — all 20 LSTM models are pre-trained on a local PC and packaged as `.keras` files inside the Docker image. The EC2 server performs only inference, never training, achieving 1-2 second prediction times.**

### What Makes This Different

| Traditional Approach | This Project |
|---------------------|-------------|
| Train on server = RAM crash ❌ | Pre-train locally, infer on EC2 ✅ |
| Real-time API = rate limits ❌ | CSV files in Docker = 100% reliable ✅ |
| Manual deployment ❌ | GitHub Actions CI/CD = auto deploy ✅ |
| Single stock ❌ | 20 NSE/BSE stocks ✅ |

---

## ✨ Features

- 🤖 **LSTM Neural Network** — 64→32 architecture for next-day price prediction
- 📊 **Interactive Charts** — Plotly.js with Bollinger Bands, 20-day MA, price history
- 🎯 **BUY/SELL/HOLD Signals** — with 72% confidence score
- 🌙 **Dark/Light Mode** — responsive UI for all devices
- ⚡ **Instant Predictions** — 1-2 seconds (pre-trained models loaded at startup)
- 🐳 **Docker Containerized** — consistent deployment everywhere
- 🔄 **CI/CD Pipeline** — auto deploy on git push via GitHub Actions
- ☁️ **AWS EC2 Deployed** — live on Mumbai region (ap-south-1)
- 📁 **Offline Data** — CSV files, no API rate limiting
- 🔒 **Security** — UFW firewall + AWS Security Groups

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DEVELOPER PC                             │
│                                                             │
│  train_all.py ──► pretrained_models/*.keras                 │
│  download_data.py ──► data/*.csv                            │
│                    │                                        │
│                    ▼                                        │
│               git push                                      │
└────────────────────┼────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    GITHUB                                   │
│                                                             │
│  Source Code + .keras files + .csv files                    │
│                    │                                        │
│                    ▼                                        │
│          GitHub Actions CI/CD                               │
│  ┌─────────────────────────────────┐                        │
│  │ Job 1: Test (flake8 + pytest)   │                        │
│  │ Job 2: Docker Build + Push      │                        │
│  │ Job 3: SSH Deploy to EC2        │                        │
│  └─────────────────────────────────┘                        │
└────────────────────┼────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                 DOCKER HUB                                  │
│                                                             │
│  siddheshnavgare/lstm-stock-predictor:latest (3.49 GB)      │
└────────────────────┼────────────────────────────────────────┘
                     │ docker pull
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              AWS EC2 t2.micro (ap-south-1 Mumbai)           │
│              IP: 3.110.165.131                              │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              Docker Container                       │    │
│  │                                                     │    │
│  │  Flask + Gunicorn (:80)                             │    │
│  │       │                                             │    │
│  │       ├── prediction_service.py                     │    │
│  │       │       └── 20x LSTM models (RAM cache)       │    │
│  │       │                                             │    │
│  │       └── stock_service.py                          │    │
│  │               └── data/*.csv (24hr cache)           │    │
│  │                                                     │    │
│  │  pretrained_models/  ← .keras files baked in       │    │
│  │  data/               ← .csv  files baked in        │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                             │
│  UFW Firewall: Allow 22, 80, 5000                           │
└─────────────────────────────────────────────────────────────┘
                     ▲
                     │ HTTP request
              ┌──────┴──────┐
              │    USER     │
              │  (Browser)  │
              └─────────────┘
```

### Request Flow

```
User clicks Predict
      │
      ▼
POST /predict {symbol, start_date, end_date}
      │
      ▼
Flask API → validate inputs
      │
      ▼
prediction_service.py
      │
      ├── Load model from memory cache (_models{})
      │         └── LSTMStockModel.load(.keras + .npy)
      │
      ├── Fetch data from CSV (or 24hr cache)
      │         └── StockDataService.fetch_historical()
      │
      ├── MinMaxScaler.transform() → normalize [0,1]
      │
      ├── Create 30-day sequence [1, 30, 1]
      │
      ├── model.predict(sequence) → scaled price
      │
      ├── scaler.inverse_transform() → actual price ₹
      │
      └── Calculate signal:
                change > 0.1%  → BUY  ▲
                change < -0.1% → SELL ▼
                else           → HOLD ◆
      │
      ▼
JSON Response → Plotly.js Chart → User sees prediction
```

---

## 🛠️ Tech Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| **Language** | Python | 3.11 |
| **ML Framework** | TensorFlow / Keras | 2.21.0 |
| **Web Framework** | Flask | 3.0.3 |
| **Data Processing** | Pandas, NumPy | 2.2.3 / 2.1.3 |
| **ML Utilities** | scikit-learn | 1.5.2 |
| **WSGI Server** | Gunicorn | 22.0.0 |
| **Frontend** | HTML / CSS / JavaScript | — |
| **Charts** | Plotly.js | 2.27.0 |
| **Container** | Docker | 24.x |
| **CI/CD** | GitHub Actions | — |
| **Cloud** | AWS EC2 t2.micro | ap-south-1 |
| **OS (Server)** | Ubuntu Server 22.04 LTS | — |

---

## 📁 Project Structure

```
lstm-stock-predictor/
│
├── app/
│   ├── __init__.py              # Flask app factory + routes
│   ├── models/
│   │   ├── __init__.py
│   │   └── lstm_model.py        # LSTM architecture, train, save, load, predict
│   ├── services/
│   │   ├── __init__.py
│   │   ├── stock_service.py     # CSV reader + 24hr memory cache
│   │   └── prediction_service.py # Model cache, warmup, inference engine
│   └── templates/
│       └── index.html           # Dark/light UI, Plotly.js charts
│
├── pretrained_models/           # Pre-trained .keras + .npy files (20 stocks)
│   ├── RELIANCE_NS.keras
│   ├── RELIANCE_NS_smin.npy
│   ├── RELIANCE_NS_smax.npy
│   ├── RELIANCE_NS_srange.npy
│   └── ... (20 stocks × 4 files = 80 files)
│
├── data/                        # Pre-downloaded CSV stock data
│   ├── RELIANCE_NS.csv
│   ├── TCS_NS.csv
│   └── ... (20 CSV files)
│
├── tests/
│   └── test_app.py              # 10 pytest unit tests
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml            # GitHub Actions 3-job pipeline
│
├── train_all.py                 # Run ONCE on PC to train all 20 models
├── download_data.py             # Run ONCE to download CSV data
├── run.py                       # Flask entry point
├── Dockerfile                   # Multi-stage Docker build
├── .dockerignore
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🧠 LSTM Model

### Architecture

```
Input Shape: (30, 1)  ← 30 days of closing prices
      │
      ▼
┌─────────────────────┐
│   LSTM Layer 1      │  64 units, return_sequences=True
│   Dropout 0.2       │
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│   LSTM Layer 2      │  32 units, return_sequences=False
│   Dropout 0.1       │
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│   Dense Layer       │  16 units, activation=relu
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│   Output Layer      │  1 unit → predicted price
└─────────────────────┘
```

### Training Configuration

```python
Loss Function  : Huber (robust to outliers)
Optimizer      : Adam (lr=0.001)
Max Epochs     : 15
Batch Size     : 32
Train/Val Split: 80% / 20%
Early Stopping : patience=5, restore_best_weights=True
LR Scheduler   : ReduceLROnPlateau(patience=3, factor=0.5)
Sequence Length: 30 days
Normalization  : MinMaxScaler [0, 1]
```

### Signal Generation

```python
change = (predicted_price - current_price) / current_price * 100

if change > 0.1%  → BUY  ▲ (green)
if change < -0.1% → SELL ▼ (red)
else              → HOLD ◆ (amber)
```

---

## 🚀 Quick Start

### Option 1 — Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/siddheshnavgare/lstm-stock-predictor.git
cd lstm-stock-predictor

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment file
copy .env.example .env         # Windows
cp .env.example .env           # Linux/Mac

# 5. Run the app
python run.py

# 6. Open browser
# http://localhost:5000
```

### Option 2 — Run with Docker

```bash
# Pull and run directly
docker run -d --name lstm-stock-predictor \
  -p 5000:5000 \
  --dns 8.8.8.8 \
  siddheshnavgare/lstm-stock-predictor:latest

# Open browser
# http://localhost:5000
```

---

## 📖 Step by Step Implementation

### Phase 1 — Data Collection

```bash
# Download historical data for all 20 stocks (run ONCE)
python download_data.py
```

This downloads 2022-2025 daily closing prices for all 20 NSE/BSE stocks and saves them as CSV files in the `data/` folder. Takes approximately 5-8 minutes due to API rate limiting (13 second delay between stocks).

**Output:**
```
[01/20] RELIANCE.NS ✅ Saved 987 rows → data/RELIANCE_NS.csv
[02/20] TCS.NS      ✅ Saved 985 rows → data/TCS_NS.csv
...
DONE: 20/20 stocks downloaded
```

---

### Phase 2 — Model Training

```bash
# Train LSTM models for all 20 stocks (run ONCE on PC)
python train_all.py
```

This trains a separate LSTM model for each stock using 2022-2025 data and saves the trained `.keras` model + MinMaxScaler `.npy` files to `pretrained_models/` folder. Takes approximately 15-20 minutes.

**Output:**
```
[01/20] RELIANCE.NS
        📥 Downloading data...
        🤖 Training LSTM...
        ✅ Done in 45s | epochs=12 | confidence=72%
...
COMPLETE: 20/20 models trained
```

**Saved files per stock:**
```
pretrained_models/
├── RELIANCE_NS.keras          # Trained LSTM weights
├── RELIANCE_NS_smin.npy       # Scaler minimum value
├── RELIANCE_NS_smax.npy       # Scaler maximum value
└── RELIANCE_NS_srange.npy     # Scaler range value
```

---

### Phase 3 — Local Testing

```bash
# Run Flask app
python run.py

# App starts at http://localhost:5000
# Test prediction:
# - Select RELIANCE.NS
# - Start: 2022-01-01
# - End:   2025-12-31
# - Click Predict
```

**Expected output in terminal:**
```
Warmup complete: 20 models loaded
 * Running on http://0.0.0.0:5000
INFO: Loaded 987 rows for RELIANCE.NS from CSV
INFO: Cache hit: RELIANCE.NS
```

---

### Phase 4 — Docker Build

```bash
# Build Docker image
docker build -t lstm-stock-predictor-app .

# Verify image created
docker images

# Run Docker container
docker run -d \
  --name lstm-stock-predictor \
  -p 5000:5000 \
  --dns 8.8.8.8 \
  -e FLASK_DEBUG=false \
  lstm-stock-predictor-app

# Check container running
docker ps

# Check logs
docker logs lstm-stock-predictor --tail 30

# Test at http://localhost:5000
```

---

### Phase 5 — Push to Docker Hub

```bash
# Login to Docker Hub
docker login

# Tag image
docker tag lstm-stock-predictor-app siddheshnavgare/lstm-stock-predictor:latest

# Push to Docker Hub
docker push siddheshnavgare/lstm-stock-predictor:latest
```

---

### Phase 6 — GitHub Setup

```bash
# Initialize git repository
git init
git add .
git commit -m "v3 production ready with pretrained models"
git branch -M main
git remote add origin https://github.com/siddheshnavgare/lstm-stock-predictor.git
git push -u origin main
```

**Add these GitHub Secrets:**

Go to: `GitHub Repo → Settings → Secrets and variables → Actions`

| Secret Name | Value |
|-------------|-------|
| `DOCKER_USERNAME` | `siddheshnavgare` |
| `DOCKER_PASSWORD` | `dckr_pat_xxxxxx` (Docker access token) |
| `EC2_HOST` | `3.110.165.131` |
| `EC2_USERNAME` | `ubuntu` |
| `EC2_SSH_KEY` | Contents of `lstm-key.pem` |

---

### Phase 7 — AWS EC2 Setup

```bash
# 1. Connect to EC2
ssh -i "lstm-key.pem" ubuntu@3.110.165.131

# 2. Install Docker
sudo apt-get update
sudo apt-get install -y docker.io
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker ubuntu
exit

# 3. Reconnect and verify
ssh -i "lstm-key.pem" ubuntu@3.110.165.131
docker --version

# 4. Setup firewall
sudo ufw enable
sudo ufw allow 22
sudo ufw allow 80
sudo ufw allow 5000

# 5. Pull and run Docker image
docker pull siddheshnavgare/lstm-stock-predictor:latest

docker run -d \
  --name stock-app \
  --restart unless-stopped \
  -p 80:5000 \
  -e FLASK_DEBUG=false \
  -e TF_CPP_MIN_LOG_LEVEL=3 \
  siddheshnavgare/lstm-stock-predictor:latest

# 6. Verify running
docker ps
docker logs stock-app --tail 30
```

---

### Phase 8 — CI/CD Auto Deploy

After all secrets are configured, every `git push` to `main` branch automatically:

```
git push origin main
        │
        ▼
GitHub Actions triggers
        │
        ├── Job 1: Test
        │     └── flake8 linting
        │     └── pytest (10 unit tests)
        │
        ├── Job 2: Docker
        │     └── docker build
        │     └── docker push to Docker Hub
        │
        └── Job 3: Deploy
              └── SSH into EC2
              └── docker pull latest
              └── docker stop + rm old container
              └── docker run new container
              └── App updated! ✅
```

---

## 🐳 Docker Setup

### Dockerfile Explained

```dockerfile
# Stage 1: Builder — install dependencies
FROM python:3.11-slim AS builder
WORKDIR /build
RUN apt-get install -y gcc g++
COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

# Stage 2: Runtime — lean production image
FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /install /usr/local

# Bake pre-trained models and CSV data into image
COPY pretrained_models/ ./pretrained_models/   ← .keras files
COPY data/ ./data/                              ← .csv  files
COPY app/ ./app/
COPY run.py .

ENV TF_CPP_MIN_LOG_LEVEL=3
ENV FLASK_DEBUG=false

# Single worker, 2 threads — optimized for 1GB RAM
CMD ["gunicorn", "--workers", "1", "--threads", "2",
     "--timeout", "120", "--bind", "0.0.0.0:5000", "run:app"]
```

### Docker Commands Reference

```bash
# Build
docker build -t lstm-stock-predictor-app .

# Run
docker run -d --name stock-app -p 80:5000 lstm-stock-predictor-app

# View logs
docker logs stock-app --tail 50
docker logs stock-app --follow

# Stop
docker stop stock-app
docker rm stock-app

# Update (pull latest and restart)
docker pull siddheshnavgare/lstm-stock-predictor:latest
docker stop stock-app && docker rm stock-app
docker run -d --name stock-app --restart unless-stopped \
  -p 80:5000 siddheshnavgare/lstm-stock-predictor:latest
```

---

## ☁️ AWS EC2 Deployment

### Instance Configuration

| Setting | Value |
|---------|-------|
| Instance Type | t2.micro (Free Tier) |
| OS | Ubuntu Server 22.04 LTS |
| Region | ap-south-1 (Mumbai) |
| Storage | 20 GB gp3 |
| Public IP | 3.110.165.131 |

### Security Group Rules

| Type | Port | Source |
|------|------|--------|
| SSH | 22 | My IP |
| HTTP | 80 | 0.0.0.0/0 |
| Custom TCP | 5000 | 0.0.0.0/0 |

### RAM Optimization

```
Total EC2 RAM: 1024 MB
├── Ubuntu OS:         ~200 MB
├── Docker daemon:     ~50  MB
├── Flask + Gunicorn:  ~80  MB
├── 20 LSTM Models:    ~400 MB
└── Available buffer:  ~294 MB
                      ─────────
Total used:            ~730 MB  ✅ Within 1GB limit
```

---

## 🔄 CI/CD Pipeline

```yaml
# .github/workflows/ci-cd.yml

name: CI/CD Pipeline

on:
  push:
    branches: [main]

jobs:
  test:        # Run tests
  docker:      # Build & push image
  deploy:      # Deploy to EC2
```

### Pipeline Flow

```
git push → GitHub Actions
    │
    ├─ test job
    │    ├─ pip install requirements
    │    ├─ flake8 linting
    │    └─ pytest tests/
    │
    ├─ docker job (needs: test)
    │    ├─ docker login
    │    ├─ docker build
    │    └─ docker push :latest
    │
    └─ deploy job (needs: docker)
         ├─ SSH into 3.110.165.131
         ├─ docker pull :latest
         ├─ docker stop stock-app
         ├─ docker rm stock-app
         └─ docker run (new container)
```

---

## 📡 API Reference

### Health Check

```http
GET /health
```

```json
{
  "status": "ok",
  "service": "Stock Price Prediction System",
  "version": "3.0"
}
```

---

### Get Supported Stocks

```http
GET /api/symbols
```

```json
{
  "symbols": [
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries"},
    {"symbol": "TCS.NS",      "name": "Tata Consultancy Services"},
    ...
  ]
}
```

---

### Predict Stock Price

```http
POST /predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "stock_symbol": "RELIANCE.NS",
  "start_date":   "2022-01-01",
  "end_date":     "2025-12-31"
}
```

**Response:**
```json
{
  "current_price":   1539.80,
  "predicted_price": 1543.39,
  "expected_change": "+0.23%",
  "prediction":      "BUY",
  "confidence":      "72%",
  "from_cache":      true,
  "chart": {
    "dates":           ["2022-01-03", "2022-01-04", ...],
    "prices":          [2350.50, 2367.80, ...],
    "predicted_date":  "2026-01-01",
    "predicted_price": 1543.39
  },
  "meta": {
    "symbol":      "RELIANCE.NS",
    "data_points": 987,
    "mode":        "inference_only"
  }
}
```

**Error Response:**
```json
{
  "error": "end_date cannot be in the future."
}
```

---

## 📊 Supported Stocks

| # | Symbol | Company |
|---|--------|---------|
| 1 | RELIANCE.NS | Reliance Industries |
| 2 | TCS.NS | Tata Consultancy Services |
| 3 | HDFCBANK.NS | HDFC Bank |
| 4 | INFY.NS | Infosys |
| 5 | ICICIBANK.NS | ICICI Bank |
| 6 | HINDUNILVR.NS | Hindustan Unilever |
| 7 | SBIN.NS | State Bank of India |
| 8 | BHARTIARTL.NS | Bharti Airtel |
| 9 | ITC.NS | ITC Limited |
| 10 | KOTAKBANK.NS | Kotak Mahindra Bank |
| 11 | LT.NS | Larsen & Toubro |
| 12 | AXISBANK.NS | Axis Bank |
| 13 | ASIANPAINT.NS | Asian Paints |
| 14 | MARUTI.NS | Maruti Suzuki |
| 15 | WIPRO.NS | Wipro |
| 16 | HCLTECH.NS | HCL Technologies |
| 17 | SUNPHARMA.NS | Sun Pharmaceutical |
| 18 | TITAN.NS | Titan Company |
| 19 | BAJFINANCE.NS | Bajaj Finance |
| 20 | NESTLEIND.NS | Nestle India |

---

## ⚡ Performance

| Metric | Value |
|--------|-------|
| Models Loaded at Startup | 20/20 (100%) |
| First Prediction Time | 1-2 seconds |
| Cached Prediction Time | < 0.5 seconds |
| Data Points per Stock | ~987 rows |
| EC2 RAM Usage | ~400 MB |
| Docker Image Size | 3.49 GB |
| Container Uptime | 99.9% |
| Prediction Confidence | 72% |
| Live URL | http://3.110.165.131 |

---

## 🧪 Running Tests

```bash
# Install test dependencies
pip install pytest pytest-cov flake8

# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=app --cov-report=term-missing

# Run linting
flake8 . --select=E9,F63,F7,F82 --exclude=venv,.git
```

**Test Cases:**
```
✅ test_health_endpoint
✅ test_symbols_returns_20
✅ test_valid_prediction
✅ test_missing_symbol
✅ test_future_end_date
✅ test_short_date_range
✅ test_model_loads_from_keras
✅ test_csv_loads_correctly
✅ test_warmup_loads_all_models
✅ test_cache_hit_on_repeat
```

---

## 📸 Screenshots

### Main Dashboard (Dark Mode)
> Stock Price Prediction System with Bull vs Bear banner

### Prediction Results
```
Current Price:  ₹1,539.80
Predicted Price: ₹1,543.39
Expected Change: +0.23%
Signal: BUY ▲
Confidence: 72%
```

### Interactive Chart
> Plotly.js chart with Bollinger Bands, 20-day MA, price history, prediction diamond

### AWS EC2 Console
> t2.micro instance running at 3.110.165.131, ap-south-1 Mumbai

---

## 📦 Requirements

```txt
Flask==3.0.3
Flask-Cors==4.0.1
tensorflow==2.21.0
numpy==2.1.3
pandas==2.2.3
scikit-learn==1.5.2
gunicorn==22.0.0
python-dotenv==1.0.1
requests==2.32.3
```

---

## 🔧 Environment Variables

```env
FLASK_DEBUG=false
PORT=5000
TF_CPP_MIN_LOG_LEVEL=3
```

---

## ⚠️ Disclaimer

> This project is for **educational purposes only**. The stock price predictions generated by this system should NOT be used for actual financial investment decisions. Stock markets are subject to various unpredictable factors and no model can guarantee accurate predictions. Always consult a certified financial advisor before making investment decisions.

---

## 👨‍💻 Author

**Navgare Siddhesh Ganesh Rajani**

- 🎓 M.Sc. Information Technology
- 🏫 Valia College of Commerce & Valia L.C College of Arts, Mumbai
- 🐳 Docker Hub: [siddheshnavgare](https://hub.docker.com/u/siddheshnavgare)
- 📧 Under guidance of: Mrs. Aarti Patkar

---

## 📄 License

This project is submitted as part of the M.Sc. Information Technology curriculum at University of Mumbai (2025-2026).

---

<div align="center">

**⭐ Star this repository if you found it helpful!**

Made with ❤️ by Siddhesh Navgare

</div>
