from __future__ import annotations

import base64
import html
import io
import random
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageEnhance, ImageOps
from tensorflow.keras.models import load_model


ROOT_DIR = Path(__file__).resolve().parents[1]
CSS_PATH = Path(__file__).resolve().parent / "app.css"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MODEL_PATH = ROOT_DIR / "models" / "plant_model.h5"

BRAND_ICON_PATH = ASSETS_DIR / "brand-icon.svg"
LEAF_PATTERN_PATH = ASSETS_DIR / "leaf-pattern.svg"
LEAF_ICON_PATH = ASSETS_DIR / "leaf-icon.svg"
CUP_ICON_PATH = ASSETS_DIR / "cup-icon.svg"

TEST_HEALTHY_DIR = ROOT_DIR / "data" / "test" / "healthy"
TEST_DISEASED_DIR = ROOT_DIR / "data" / "test" / "diseased"

SAMPLE_HEALTHY = ROOT_DIR / "data" / "test" / "healthy" / "42b68a7a-ffb1-4d0a-ac06-e357b63ce3ca___RS_HL 2398.JPG"
SAMPLE_DISEASED = ROOT_DIR / "data" / "test" / "diseased" / "c6fc37bf-8462-49c9-ac5c-a5f078e34ea4___Com.G_TgS_FL 7958.JPG"

IMG_SIZE = (128, 128)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")
    return load_model(MODEL_PATH)


def to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    ext = path.suffix.lower().replace(".", "")
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/{mime};base64,{encoded}"


def svg_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/svg+xml;base64,{encoded}"


def image_bytes_to_data_uri(image_bytes: bytes) -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def preprocess_image(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def score_image(img: Image.Image) -> float:
    model = get_model()
    pred = float(model.predict(preprocess_image(img), verbose=0).flatten()[0])
    return float(np.clip(pred, 0.0, 1.0))


def score_image_tta(img: Image.Image) -> float:
    """Average multiple simple augmentations for more stable inference."""
    base = ImageOps.exif_transpose(img).convert("RGB")
    variants = [
        base,
        ImageOps.mirror(base),
        base.rotate(-8, resample=Image.Resampling.BILINEAR),
        base.rotate(8, resample=Image.Resampling.BILINEAR),
        ImageEnhance.Contrast(base).enhance(1.1),
    ]
    scores = [score_image(v) for v in variants]
    return float(np.mean(scores))


def sample_model_mean(folder: Path, max_images: int = 64, seed: int = 42) -> float | None:
    if not folder.exists():
        return None

    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS]
    if not files:
        return None

    rnd = random.Random(seed)
    rnd.shuffle(files)
    files = files[:max_images]

    scores: list[float] = []
    for path in files:
        try:
            with Image.open(path) as img:
                scores.append(score_image_tta(img))
        except Exception:
            continue

    if not scores:
        return None
    return float(np.mean(scores))


@st.cache_resource
def resolve_label_mapping() -> bool:
    """
    Returns True if model output corresponds to healthy probability,
    False if model output corresponds to diseased probability.
    """
    healthy_mean = sample_model_mean(TEST_HEALTHY_DIR)
    diseased_mean = sample_model_mean(TEST_DISEASED_DIR)

    if healthy_mean is None or diseased_mean is None:
        # Default based on train.py folder sorting: diseased=0, healthy=1.
        return True

    return healthy_mean > diseased_mean


def make_prediction(uploaded_bytes: bytes, filename: str) -> dict[str, float | str]:
    with Image.open(io.BytesIO(uploaded_bytes)) as img:
        score = score_image_tta(img)
        preview = ImageOps.exif_transpose(img).convert("RGB").resize((420, 320))

    healthy_is_positive = resolve_label_mapping()
    healthy_prob = score if healthy_is_positive else (1.0 - score)
    diseased_prob = 1.0 - healthy_prob

    label = "Healthy Leaf" if healthy_prob >= diseased_prob else "Diseased Leaf"
    confidence = max(healthy_prob, diseased_prob)

    out = io.BytesIO()
    preview.save(out, format="PNG")

    leaf_name = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    if not leaf_name:
        leaf_name = "Uploaded Leaf"

    tips = (
        "Keep monitoring, maintain balanced watering, and continue preventive care."
        if label == "Healthy Leaf"
        else "Remove affected leaves, improve airflow, avoid overwatering, and apply a suitable fungicide/bactericide."
    )

    return {
        "label": label,
        "confidence": confidence * 100,
        "healthy": healthy_prob * 100,
        "diseased": diseased_prob * 100,
        "tips": tips,
        "leaf_name": leaf_name,
        "image_uri": image_bytes_to_data_uri(out.getvalue()),
    }


def data_uri_to_bytes(uri: str) -> bytes:
    if not uri or "," not in uri:
        return b""
    try:
        return base64.b64decode(uri.split(",", 1)[1])
    except Exception:
        return b""


def inject_css() -> None:
    base_css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    st.markdown(f"<style>{base_css}</style>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <style>
        :root {{
          --brand-icon: url('{svg_to_data_uri(BRAND_ICON_PATH)}');
          --leaf-pattern: url('{svg_to_data_uri(LEAF_PATTERN_PATH)}');
          --leaf-icon: url('{svg_to_data_uri(LEAF_ICON_PATH)}');
          --cup-icon: url('{svg_to_data_uri(CUP_ICON_PATH)}');
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <header class="topbar">
          <div class="logo-box"></div>
          <div class="brand-title">Plant Disease Classifier</div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_intro() -> None:
    st.markdown(
        """
        <section class="intro">
          <h1>Plant Disease Classifier</h1>
          <p>Upload a leaf image and let AI check if it's <span>healthy</span> or <span>diseased</span></p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_upload_state() -> None:
    left_col, right_col = st.columns([1.0, 1.2], gap="large")

    with left_col:
        st.markdown('<div class="cup-preview"></div>', unsafe_allow_html=True)

    with right_col:
        st.markdown('<section class="upload-card">', unsafe_allow_html=True)
        st.markdown('<h2 class="upload-title">Upload a leaf image</h2>', unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Upload a leaf image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
            key="upload_leaf_image",
        )

        st.markdown('<div class="support-text">Supports JPG, PNG, JPEG (Max 5MB)</div>', unsafe_allow_html=True)

        classify = st.button("Classify Disease →", use_container_width=True, key="classify_btn")
        if classify:
            if uploaded is None:
                st.warning("Please upload a leaf image first.")
            else:
                try:
                    st.session_state.prediction = make_prediction(uploaded.getvalue(), uploaded.name)
                    st.session_state.view = "result"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

        st.markdown("</section>", unsafe_allow_html=True)

    healthy = to_data_uri(SAMPLE_HEALTHY)
    diseased = to_data_uri(SAMPLE_DISEASED)

    st.markdown(
        f"""
        <section class="example-card">
          <div class="example-head">💡 Example: Healthy vs. Diseased Leaf</div>
          <div class="example-sub">Try an example like these!</div>
          <div class="example-row">
            <div class="leaf-pill">
              <img src="{healthy}" alt="Healthy sample leaf">
              <div class="leaf-label healthy">Healthy</div>
            </div>
            <div class="leaf-pill">
              <img src="{diseased}" alt="Diseased sample leaf">
              <div class="leaf-label diseased">Diseased</div>
            </div>
          </div>
        </section>
        <section class="result-placeholder">🖥️ Results will appear here after classification...</section>
        <div class="footer-note">✨ AI will analyze your leaf and show results! <span class="leaf-badge"></span></div>
        """,
        unsafe_allow_html=True,
    )


def render_result_state(prediction: dict[str, float | str]) -> None:
    label = str(prediction["label"])
    confidence = float(prediction["confidence"])
    healthy = float(prediction["healthy"])
    diseased = float(prediction["diseased"])
    tips = html.escape(str(prediction["tips"]))
    leaf_name = html.escape(str(prediction["leaf_name"]))
    image_uri = str(prediction["image_uri"])

    state_class = "bad" if label == "Diseased Leaf" else "good"
    state_icon = "⚠️" if label == "Diseased Leaf" else "✅"
    safe_label = html.escape(label)

    st.markdown(f'<div class="result-panel result-{state_class}">', unsafe_allow_html=True)
    st.markdown('<div class="result-panel-title">🔎 Prediction Result</div>', unsafe_allow_html=True)

    img_col, text_col = st.columns([1.0, 1.12], gap="medium")
    with img_col:
        image_bytes = data_uri_to_bytes(image_uri)
        if image_bytes:
            st.image(image_bytes, use_container_width=True)
        st.markdown(f'<div class="leaf-name">{leaf_name}</div>', unsafe_allow_html=True)

    with text_col:
        st.markdown(
            f'<div class="result-text"><h3>{state_icon} {safe_label}</h3><p>{tips}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="confidence-head"><span>📊 Model Confidence</span><strong>{confidence:.1f}%</strong></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="confidence-box"><div class="confidence-fill" style="width:{confidence:.1f}%;"></div>'
        '<div class="confidence-scale"><span>0%</span><span>100%</span></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="probs">Healthy: {healthy:.1f}% | Diseased: {diseased:.1f}%</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="result-actions-title">🌿 Test Another Image</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        if st.button("↻ Restart App", use_container_width=True, key="restart"):
            st.session_state.clear()
            st.rerun()
    with col2:
        if st.button("↩ Back to Upload", use_container_width=True, key="back_upload"):
            st.session_state.view = "upload"
            st.session_state.prediction = None
            st.rerun()

def main() -> None:
    st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌿", layout="wide")
    inject_css()

    if "view" not in st.session_state:
        st.session_state.view = "upload"
    if "prediction" not in st.session_state:
        st.session_state.prediction = None

    pred = st.session_state.prediction
    if pred is not None:
        required = {"label", "confidence", "healthy", "diseased", "tips", "leaf_name", "image_uri"}
        if not isinstance(pred, dict) or not required.issubset(pred.keys()):
            st.session_state.prediction = None
            st.session_state.view = "upload"

    render_header()
    render_intro()

    if st.session_state.view == "result" and st.session_state.prediction:
        render_result_state(st.session_state.prediction)
    else:
        render_upload_state()


if __name__ == "__main__":
    main()
