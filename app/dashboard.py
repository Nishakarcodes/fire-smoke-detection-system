"""Complete Interactive Web Dashboard — Fire and Smoke Detection System.

Run locally:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import AppConfig
from scripts.generate_sample_frames import make_demo_frame
from src.alerts import AlertManager, Buzzer, TelegramNotifier
from src.detector import build_detector
from src.metrics import PPT_SAMPLE_METRICS
from src.pipeline import FireSmokePipeline
from src.verifier import ConsecutiveFrameVerifier


st.set_page_config(
    page_title="Fire & Smoke Detection System | TIT",
    page_icon="🔥",
    layout="wide",
)

# Subtle dark-theme hero styling
st.markdown(
    """
    <style>
      .hero-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-left: 5px solid #ef4444;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
      }
      .hero-title { font-size: 1.85rem; font-weight: 800; margin: 0 0 6px 0; color: #f8fafc; }
      .hero-sub { font-size: 0.94rem; color: #cbd5e1; margin: 0; }
      .pipeline-bar {
        display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
        margin-top: 12px; font-size: 0.84rem;
      }
      .pipe-step {
        background: #0f172a; border: 1px solid #334155; border-radius: 8px;
        padding: 6px 12px; color: #e2e8f0;
      }
      .pipe-step.active { border-color: #ef4444; color: #fca5a5; font-weight: 600; }
    </style>
    <div class="hero-card">
      <p class="hero-title">🔥 Fire and Smoke Detection System</p>
      <p class="hero-sub">
        Minor Progressive Project · <strong>Technocrats Institute of Technology and Science (TIT)</strong><br/>
        Presented by <strong>Nishakar Kumar</strong> (0192CS251098) &amp; <strong>Nishikant Patel</strong> (0192CS251099) ·
        Guided by <strong>Prof. Sana Khan</strong>
      </p>
      <div class="pipeline-bar">
        <span class="pipe-step">1. Video Input</span><span>→</span>
        <span class="pipe-step">2. Pre-process (Resize)</span><span>→</span>
        <span class="pipe-step active">3. YOLOv8 Model</span><span>→</span>
        <span class="pipe-step">4. Verify (5 Frames)</span><span>→</span>
        <span class="pipe-step">5. Alert (Buzzer + Telegram)</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

cfg = AppConfig.from_env()
cfg.ensure_output_dirs()
has_weights = cfg.model_path.exists()

with st.sidebar:
    st.header("⚙️ Pipeline Settings")
    mode_options = ["YOLOv8 (models/best.pt)", "Demo Heuristic (fallback)"]
    selected_mode = st.radio("Detector Mode", mode_options, index=0 if has_weights else 1)
    demo_mode = selected_mode.startswith("Demo")

    if not demo_mode and not has_weights:
        st.warning(
            f"Trained weights not found at `{cfg.model_path}`. "
            "Use **Demo Heuristic** for live browser/image testing, or train `best.pt` via "
            "`notebooks/train_yolov8_colab.ipynb`."
        )
    elif demo_mode:
        st.info(
            "Running **Demo Heuristic Mode** (color/brightness fallback — NOT YOLOv8). "
            "Warm-colored lights or sunsets can trigger false positives."
        )

    conf_threshold = st.slider("Confidence Threshold", 0.10, 0.95, float(cfg.conf_threshold), 0.05)
    required_frames = st.slider("Consecutive Frames to Alert", 1, 15, int(cfg.consecutive_frames), 1)
    enable_buzzer = st.checkbox("Enable Server Buzzer on Simulation", value=False)

    st.divider()
    st.caption(f"Weights status: {'✅ Found' if has_weights else '⏳ Not trained yet'}")
    st.caption(f"Telegram status: {'✅ Configured' if cfg.telegram_enabled and cfg.telegram_bot_token else '⚪ Disabled'}")


tab_live, tab_detect, tab_sequence, tab_alerts, tab_report = st.tabs(
    [
        "📹 Live Camera",
        "🖼️ Image Test",
        "🎞️ 5-Frame Simulator",
        "🚨 Alert Log",
        "📊 Results & Report",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Live Browser Webcam Scanner + Web Audio Buzzer + Native Camera Input
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Real-Time Camera Scanner (Runs Right in Your Browser)")
    st.write(
        "Click **Start Webcam** for live detection with **5-frame verification** and an **audio buzzer alarm**, "
        "or click **Run Fire/Smoke Simulation** to demo the full flow without a flame."
    )

    live_html_path = PROJECT_ROOT / "docs" / "index.html"
    if live_html_path.exists():
        # Embed standalone live webcam + simulation app directly inside Streamlit
        embed_html = live_html_path.read_text(encoding="utf-8")
        if hasattr(st, "iframe"):
            st.iframe(embed_html, height=700)
        else:
            components.html(embed_html, height=700, scrolling=True)

    st.divider()
    st.markdown("**Fallback Camera Snapshot (`st.camera_input`)** — works even if an iframe blocks webcam access:")
    cam_photo = st.camera_input("Take a snapshot to analyze with Python pipeline")
    if cam_photo is not None:
        pil_cam = Image.open(cam_photo).convert("RGB")
        bgr_cam = np.asarray(pil_cam, dtype=np.uint8)[:, :, ::-1].copy()
        try:
            detector = build_detector(
                model_path=cfg.model_path,
                demo_mode=demo_mode,
                img_size=cfg.img_size,
                conf_threshold=conf_threshold,
            )
            pipeline = FireSmokePipeline(
                detector=detector,
                verifier=ConsecutiveFrameVerifier(required_frames=1),
                alert_manager=None,
                preprocess_max_dim=cfg.img_size,
            )
            res = pipeline.process_frame(bgr_cam)
            c1, c2 = st.columns(2)
            c1.image(pil_cam, caption="Captured Frame", width="stretch")
            c2.image(res.annotated_frame[:, :, ::-1], caption=f"Detection ({res.detector_mode})", width="stretch")
            if res.detections:
                st.error("Detected: " + ", ".join(sorted({d.label.upper() for d in res.detections})))
            else:
                st.success("Safe — no fire or smoke detected.")
        except Exception as exc:
            st.error(str(exc))

# ---------------------------------------------------------------------------
# Tab 2: Image Upload or Built-in Sample Frame Test
# ---------------------------------------------------------------------------
with tab_detect:
    st.subheader("Test on Any Image or Built-In Sample Frame")
    source_choice = st.radio(
        "Image Source",
        ["Upload JPG / PNG / WEBP", "Built-in Fire & Smoke Sample", "Built-in Safe Room Sample"],
        horizontal=True,
    )

    bgr_input = None
    orig_rgb = None

    if source_choice == "Upload JPG / PNG / WEBP":
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            orig_rgb = np.asarray(pil_img, dtype=np.uint8)
            bgr_input = orig_rgb[:, :, ::-1].copy()
    elif source_choice == "Built-in Fire & Smoke Sample":
        bgr_input = make_demo_frame(6)
        orig_rgb = bgr_input[:, :, ::-1]
    else:
        bgr_input = make_demo_frame(0)
        orig_rgb = bgr_input[:, :, ::-1]

    if bgr_input is not None and orig_rgb is not None:
        try:
            detector = build_detector(
                model_path=cfg.model_path,
                demo_mode=demo_mode,
                img_size=cfg.img_size,
                conf_threshold=conf_threshold,
            )
            pipeline = FireSmokePipeline(
                detector=detector,
                verifier=ConsecutiveFrameVerifier(required_frames=1),
                alert_manager=None,
                preprocess_max_dim=cfg.img_size,
            )
            res = pipeline.process_frame(bgr_input)
            annotated_rgb = res.annotated_frame[:, :, ::-1]

            col1, col2 = st.columns(2)
            col1.image(orig_rgb, caption="Original Input", width="stretch")
            col2.image(annotated_rgb, caption=f"Annotated Output ({res.detector_mode})", width="stretch")

            if res.detections:
                st.error(
                    f"Detected {len(res.detections)} hazard region(s): "
                    + ", ".join(sorted({d.label.upper() for d in res.detections}))
                )
                st.dataframe(pd.DataFrame([d.to_dict() for d in res.detections]), width="stretch")
            else:
                st.success("Safe — no fire or smoke detected above the confidence threshold.")
        except Exception as exc:
            st.error(str(exc))

# ---------------------------------------------------------------------------
# Tab 3: 15-Frame Consecutive Verification Simulator
# ---------------------------------------------------------------------------
with tab_sequence:
    st.subheader("5-Frame Consecutive Verification Simulator (Slide 5 & Slide 7)")
    st.write(
        "Runs a 15-frame scene (**Frames 0–2 Safe → Frames 3–11 Fire & Smoke → Frames 12–14 Safe**) "
        "through the real Python `FireSmokePipeline` and logs the verified alert snapshot automatically."
    )

    if st.button("▶ Run 15-Frame Pipeline Simulation", type="primary"):
        detector = build_detector(
            model_path=cfg.model_path,
            demo_mode=True,
            img_size=cfg.img_size,
            conf_threshold=conf_threshold,
        )
        verifier = ConsecutiveFrameVerifier(required_frames=required_frames, cooldown_seconds=30.0)
        alert_manager = AlertManager(
            snapshot_dir=cfg.snapshot_dir,
            log_dir=cfg.log_dir,
            buzzer=Buzzer(enabled=enable_buzzer, mode="auto"),
            telegram=TelegramNotifier(enabled=False),
            async_dispatch=False,
        )
        pipeline = FireSmokePipeline(
            detector=detector,
            verifier=verifier,
            alert_manager=alert_manager,
            preprocess_max_dim=cfg.img_size,
        )

        rows = []
        streaks = []
        gallery = []
        alert_frame = None

        for idx in range(15):
            res = pipeline.process_frame(make_demo_frame(idx))
            v = res.verification
            streaks.append(v.consecutive_count)
            if res.alert_event is not None:
                alert_frame = idx
            rows.append(
                {
                    "Frame": idx,
                    "Detected": ", ".join(v.detected_labels) or "none",
                    "Streak": f"{v.consecutive_count}/{v.threshold}",
                    "Alarm Active": "YES" if v.is_alarm_active else "no",
                    "Alert Fired": "🚨 FIRED" if res.alert_event is not None else "",
                }
            )
            if idx in (1, 4, 7, 13):
                gallery.append((idx, res.annotated_frame[:, :, ::-1], v.consecutive_count, v.is_alarm_active))

        if alert_frame is not None:
            st.success(f"Alert verified and logged on **Frame {alert_frame}** (after {required_frames} consecutive positive frames)!")
        else:
            st.info(f"No alert fired — fewer than {required_frames} consecutive hazard frames occurred.")

        # Plotly streak timeline
        tl_fig = go.Figure()
        tl_fig.add_trace(
            go.Scatter(
                x=list(range(15)),
                y=streaks,
                mode="lines+markers",
                name="Consecutive Streak",
                line=dict(color="#ef4444", width=3),
                marker=dict(size=8),
            )
        )
        tl_fig.add_hline(
            y=required_frames,
            line_dash="dash",
            line_color="#fbbf24",
            annotation_text=f"Alert Threshold ({required_frames} frames)",
        )
        tl_fig.update_layout(
            title="Verification Streak Across 15 Frames",
            xaxis_title="Frame Index",
            yaxis_title="Consecutive Hazard Frames",
            height=300,
            margin=dict(t=40, b=35),
        )
        st.plotly_chart(tl_fig, width="stretch")

        cols = st.columns(len(gallery))
        for col, (idx, img_rgb, streak, alarm) in zip(cols, gallery):
            caption = f"Frame {idx} · Streak {streak}/{required_frames}" + (" · 🚨 ALARM" if alarm else "")
            col.image(img_rgb, caption=caption, width="stretch")

        st.dataframe(pd.DataFrame(rows), width="stretch")

# ---------------------------------------------------------------------------
# Tab 4: Alert Log, Snapshots & Telegram Tester
# ---------------------------------------------------------------------------
with tab_alerts:
    st.subheader("Logged Alerts & Snapshots")
    log_file = cfg.log_dir / "alerts.jsonl"

    if not log_file.exists():
        st.info("No alerts logged yet. Run the **5-Frame Simulator** tab to generate a verified alert snapshot.")
    else:
        lines = [line.strip() for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        events = [json.loads(line) for line in lines][::-1]
        st.metric("Total Verified Alerts Recorded", len(events))

        df_alerts = pd.DataFrame(
            [
                {
                    "Timestamp (UTC)": ev.get("timestamp"),
                    "Frame": ev.get("frame_index"),
                    "Classes": ", ".join(ev.get("labels", [])),
                    "Max Conf": ev.get("max_confidence"),
                    "Streak": ev.get("consecutive_count"),
                    "Buzzer": ev.get("buzzer_triggered"),
                    "Telegram": ev.get("telegram_sent"),
                }
                for ev in events[:50]
            ]
        )
        st.dataframe(df_alerts, width="stretch")
        st.download_button(
            "Download Alerts CSV",
            data=df_alerts.to_csv(index=False).encode("utf-8"),
            file_name="fire_smoke_alerts.csv",
            mime="text/csv",
        )

        latest_snap = next(
            (ev["snapshot_path"] for ev in events if ev.get("snapshot_path") and Path(ev["snapshot_path"]).exists()),
            None,
        )
        if latest_snap:
            st.image(latest_snap, caption="Latest Captured Alert Snapshot", width=580)

    st.divider()
    st.subheader("Test Telegram Bot Alert")
    with st.expander("Send a test notification to your Telegram Bot"):
        tg_token = st.text_input("Bot Token (from @BotFather)", value=cfg.telegram_bot_token, type="password")
        tg_chat = st.text_input("Chat ID", value=cfg.telegram_chat_id)
        if st.button("Send Test Telegram Message"):
            notifier = TelegramNotifier(bot_token=tg_token, chat_id=tg_chat, enabled=True)
            ok, err = notifier.send_alert("Test alert from Fire & Smoke Detection System (TIT Minor Project).")
            if ok:
                st.success("Delivered! Check your Telegram chat.")
            else:
                st.error(f"Failed: {err}")

# ---------------------------------------------------------------------------
# Tab 5: Evaluation Metrics & PPT Report Summary
# ---------------------------------------------------------------------------
with tab_report:
    st.subheader("Evaluation Metrics (PPT Slide 8)")
    real_metrics_path = PROJECT_ROOT / "outputs" / "metrics.json"
    if real_metrics_path.exists():
        metrics = json.loads(real_metrics_path.read_text(encoding="utf-8"))
        st.success(f"Loaded real evaluation results from `{real_metrics_path}`.")
    else:
        metrics = PPT_SAMPLE_METRICS
        st.warning(
            "Showing **sample placeholder values from PPT Slide 8**. "
            "Run `python scripts/evaluate.py --weights models/best.pt` after Colab training to replace with real results."
        )

    categories = ["Precision", "Recall", "mAP@0.5"]
    fire_vals = [metrics["fire"]["precision"], metrics["fire"]["recall"], metrics["fire"]["map50"]]
    smoke_vals = [metrics["smoke"]["precision"], metrics["smoke"]["recall"], metrics["smoke"]["map50"]]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Fire",
                x=categories,
                y=fire_vals,
                marker_color="#f29b91",
                text=[f"{v:.2f}" for v in fire_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Smoke",
                x=categories,
                y=smoke_vals,
                marker_color="#9cb6e0",
                text=[f"{v:.2f}" for v in smoke_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 1.1], title="Score"),
        height=400,
        margin=dict(t=25, b=35),
    )
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Literature Review (Slide 4)")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Work": "Chen et al., 2004", "Method": "Colour rules on flame pixels", "Limitation": "Fire-coloured objects fool it"},
                    {"Work": "Töreyin et al., 2006", "Method": "Motion and wavelet analysis", "Limitation": "Affected by lighting"},
                    {"Work": "Muhammad et al., 2018", "Method": "CNN on surveillance video", "Limitation": "No location of fire"},
                    {"Work": "Venâncio et al., 2022", "Method": "Deep detectors, D-Fire dataset", "Limitation": "Small, far smoke is hard"},
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    with c2:
        st.markdown("### Technologies Used (Slide 6)")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Area": "AI / ML", "Tools": "YOLOv8, PyTorch"},
                    {"Area": "Computer Vision", "Tools": "OpenCV, NumPy"},
                    {"Area": "Language", "Tools": "Python"},
                    {"Area": "Training", "Tools": "Google Colab, Roboflow"},
                    {"Area": "Alerts", "Tools": "Telegram Bot, Buzzer"},
                    {"Area": "Hardware", "Tools": "Webcam / IP camera"},
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    st.markdown("### Limitations & Future Scope (Slides 8 & 9)")
    st.markdown(
        "- **Limitations:** Steam, sunsets, and warm lighting can look like smoke/fire; small or distant smoke can be missed.\n"
        "- **Future Enhancements:** Add more night and outdoor training data, deploy on **Raspberry Pi** (with GPIO buzzer), and add a dedicated **mobile app**."
    )
