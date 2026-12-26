# Fire and Smoke Detection System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-ef4444?style=for-the-badge)](https://nishakarcodes.github.io/fire-smoke-detection-system/)

**🚀 Live Deployed App:** [https://nishakarcodes.github.io/fire-smoke-detection-system/](https://nishakarcodes.github.io/fire-smoke-detection-system/)

**Minor Progressive Project** — Technocrats Institute of Technology and Science (TIT)

- **Presented By:** Nishakar Kumar (`0192CS251098`) & Nishikant Patel (`0192CS251099`)
- **Branch / Semester:** B.Tech CSE, 3rd Semester
- **Guided By:** Prof. Sana Khan

---

## Project Overview

Traditional smoke and heat sensors react late and cover only small areas. This project uses a **visible-light camera** (webcam or IP camera) and **YOLOv8** deep learning to detect both **`fire`** and **`smoke`** in real time, verify detections over **5 consecutive frames** to minimize false alarms, and immediately trigger a **buzzer alarm + Telegram alert with an annotated snapshot**.

### Pipeline (from Presentation Slide 5 & Slide 7)

```text
Video Input -> Pre-process (Resize) -> YOLOv8 Model -> Verify (5 Frames) -> Alert (Buzzer + Telegram + Snapshot)
```

Verification rule:

```python
for frame in video:
    res = model(frame)
    if fire_or_smoke(res):
        count += 1
    else:
        count = 0
    if count >= 5:
        send_alert()
```

---

## Repository Structure

```text
fire-smoke-detection/
├── app/
│   └── dashboard.py                  # Interactive Streamlit web dashboard
├── configs/
│   ├── config.py                     # Central configuration loader (.env + defaults)
│   └── data.yaml                     # YOLOv8 dataset config (2 classes: fire, smoke)
├── docs/
│   └── index.html                    # Standalone browser app (deploy to GitHub Pages / Cloudflare / Vercel)
├── .streamlit/
│   └── config.toml                   # Dark theme & server config for Streamlit Cloud
├── Dockerfile                        # Container deployment config
├── Procfile                          # Heroku / Railway / PaaS entrypoint
├── render.yaml                       # One-click Render Blueprint config
├── models/                           # Place trained best.pt here
├── notebooks/
│   └── train_yolov8_colab.ipynb      # Google Colab notebook (Roboflow + YOLOv8n, 50 epochs)
├── outputs/
│   ├── logs/                         # alerts.jsonl event log
│   └── snapshots/                    # Saved alert snapshots
├── scripts/
│   ├── detect.py                     # Main real-time webcam / IP camera / video CLI
│   ├── train.py                      # Local YOLOv8n training script (50 epochs)
│   ├── evaluate.py                   # Evaluation metrics JSON + Slide 8 bar chart
│   ├── test_telegram.py              # Verify Telegram Bot token & chat ID
│   └── generate_sample_frames.py     # Generate synthetic fire/smoke test frames & MP4
├── src/
│   ├── alerts.py                     # AlertManager, Buzzer (winsound/console/GPIO), TelegramNotifier
│   ├── detector.py                   # YOLOv8Detector + HeuristicDemoDetector fallback
│   ├── metrics.py                    # Precision/Recall/mAP@0.5 chart generator
│   ├── pipeline.py                   # Full FireSmokePipeline orchestration
│   ├── types.py                      # Detection, VerificationState, AlertEvent, FrameResult
│   ├── verifier.py                   # ConsecutiveFrameVerifier (5-frame rule + cooldown)
│   └── video_io.py                   # Frame reader, resizer, and HUD/bounding-box drawing
├── tests/                            # Automated unit & end-to-end tests
├── .env.example                      # Environment config template
├── requirements.txt                  # Lightweight cloud dashboard dependencies
├── requirements-yolo.txt             # Full YOLOv8 + PyTorch + OpenCV local dependencies
└── requirements-dashboard.txt        # Alias for dashboard dependencies
```

---

## Technologies Used (Matches PPT Slide 6)

| Area | Tools |
| --- | --- |
| AI / ML | YOLOv8 (`ultralytics`), PyTorch |
| Computer Vision | OpenCV, NumPy |
| Language | Python (3.10–3.12 recommended for PyTorch/Ultralytics) |
| Training | Google Colab, Roboflow (labelled fire & smoke / D-Fire dataset) |
| Alerts | Telegram Bot API (`sendPhoto`), Buzzer (`winsound`, console bell, Raspberry Pi GPIO hook) |
| Hardware | Webcam / IP camera (RTSP or HTTP stream) |

---

## Quick Start

### 1. Create a virtual environment and install dependencies

```powershell
cd C:\Users\prati\.gemini\antigravity\scratch\fire-smoke-detection
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-yolo.txt
```

> **Tip:** If you are using Python 3.14 and `torch` / `ultralytics` wheels are unavailable for your platform, install Python 3.11 or 3.12 for local inference, or train on Google Colab using `notebooks/train_yolov8_colab.ipynb`.

### 2. Configure environment variables (optional, for Telegram alerts)

```powershell
Copy-Item .env.example .env
```

Edit `.env` to set:
- `TELEGRAM_ENABLED=true`
- `TELEGRAM_BOT_TOKEN=<token from @BotFather>`
- `TELEGRAM_CHAT_ID=<your chat or group ID>`

Verify Telegram works:

```powershell
python scripts/test_telegram.py
```

### 3. Train YOLOv8n (Google Colab — Recommended)

1. Open `notebooks/train_yolov8_colab.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Set your Roboflow API key and dataset details (search Roboflow Universe for a **D-Fire** or **fire & smoke** dataset in YOLOv8 format with classes `fire` and `smoke`).
4. Run all cells to train **YOLOv8n for 50 epochs**, generate the evaluation chart, and download `best.pt`.
5. Place `best.pt` inside `models/best.pt`.

Local training is also available:

```powershell
python scripts/train.py --data configs/data.yaml --epochs 50 --batch 16
```

### 4. Run Real-Time Detection

```powershell
# Default webcam (0) with trained YOLOv8 weights
python scripts/detect.py --source 0 --weights models/best.pt

# IP camera (RTSP or HTTP stream)
python scripts/detect.py --source rtsp://user:pass@192.168.1.10:554/stream --weights models/best.pt

# Video file (saves annotated MP4 headlessly)
python scripts/detect.py --source test_clip.mp4 --weights models/best.pt --no-display --save-video

# Single image test
python scripts/detect.py --source candle.jpg --weights models/best.pt

# Demo mode (tests full pipeline without trained weights using color heuristics)
python scripts/detect.py --source 0 --demo
```

> **Note:** `--demo` uses a lightweight color/brightness heuristic (`HeuristicDemoDetector`) purely to test the pipeline before placing `models/best.pt`. It is **not** YOLOv8 and can be fooled by warm-colored objects or gray backgrounds.

### 5. Launch the Interactive Streamlit Dashboard (Optional)

```powershell
pip install -r requirements.txt
streamlit run app/dashboard.py
```

The dashboard provides:
- Live browser webcam scanner with 5-frame verification & Web Audio buzzer alarm
- Single image upload & built-in sample frame detection
- 15-frame synthetic sequence simulation illustrating the **5-frame verification counter** + timeline chart
- Alert log, CSV export, Telegram test, & latest snapshot viewer
- Evaluation chart (`Precision`, `Recall`, `mAP@0.5` for Fire vs Smoke) and PPT report summary

### 6. Deploy Publicly (Get a Shareable Link)

This repository includes ready-to-deploy configs for free cloud hosting:

- **Streamlit Community Cloud (recommended):** Push this folder to a GitHub repo → open [share.streamlit.io](https://share.streamlit.io/) → select `app/dashboard.py` (uses lightweight root `requirements.txt` automatically).
- **Render:** Push to GitHub → New **Blueprint** → select repo (`render.yaml` is already configured).
- **Static Browser App (`docs/index.html`):** Enable GitHub Pages pointing to `/docs` or drop `docs/` onto Cloudflare Pages / Netlify / Vercel for an instant static URL with live webcam + buzzer detection.
- **Docker:** `docker build -t fire-smoke-app . && docker run -p 8501:8501 fire-smoke-app`

### 7. Generate Evaluation Results & Chart

```powershell
# Real evaluation after training
python scripts/evaluate.py --weights models/best.pt --data configs/data.yaml --split test

# Preview chart format with PPT Slide 8 sample values
python scripts/evaluate.py --plot-sample
```

### 7. Run Automated Tests

```powershell
python -m unittest discover -s tests -v
```

---

## Known Limitations & Future Scope (Matches PPT Slides 8 & 9)

- **Current Limitations:** Steam, sunsets, and bright orange lights can cause false positives; very small or distant smoke plumes can be missed.
- **Future Enhancements:**
  1. Expand dataset with more night-time and outdoor scenes.
  2. Deploy on **Raspberry Pi** (export to ONNX with `scripts/train.py --export-onnx` and set `BUZZER_MODE=gpio` in `.env`).
  3. Add a dedicated mobile companion app for live push alerts and camera preview.

---

## References

1. T.-H. Chen et al., "An early fire-detection method based on image processing," *IEEE ICIP*, 2004.
2. B. U. Töreyin et al., "Computer vision based method for real-time fire and flame detection," *Pattern Recognition Letters*, 2006.
3. K. Muhammad et al., "Convolutional neural networks based fire detection in surveillance videos," *IEEE Access*, 2018.
4. P. V. A. de Venâncio et al., "An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices," *Neural Computing and Applications*, 2022.
5. G. Jocher et al., "Ultralytics YOLOv8," 2023. https://github.com/ultralytics/ultralytics
