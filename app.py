import io
import streamlit as st
from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title="Deteksi Penyakit Daun Tomat", page_icon="🍅", layout="wide")
BASE = Path(__file__).parent

@st.cache_resource
def load_model(path):
    return YOLO(path)

models = {p.name: str(p) for p in sorted(BASE.glob("*.pt"))}
if not models:
    st.error("Model belum ada. Letakkan best.pt satu folder dengan app.py.")
    st.stop()

with st.sidebar:
    st.title("Ultralytic Model Aplication")
    st.header("Detect Object")
    use_camera = st.checkbox("Detect From Camera 📷")
    name = st.selectbox("Select your model...", list(models))
    conf = st.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.01)
    iou = st.slider("IoU Threshold", 0.0, 1.0, 0.70, 0.01)
    upload = None
    if not use_camera:
        upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

model = load_model(models[name])

st.title("🍅 Deteksi Penyakit Daun Tomat")
st.caption("Object Detection menggunakan Ultralytics YOLO11")
st.divider()

file = st.camera_input("Ambil foto daun") if use_camera else upload

if file is None:
    st.info("Unggah atau foto daun tomat lewat sidebar untuk memulai.", icon="👈")
    with st.expander("Kelas yang bisa dideteksi", expanded=True):
        cols = st.columns(2)
        for i, label in enumerate(model.names.values()):
            cols[i % 2].markdown(f"- {label}")
    st.stop()

image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
with st.spinner("Mendeteksi..."):
    result = model.predict(image, conf=conf, iou=iou, verbose=False)[0]
predicted = Image.fromarray(result.plot()[..., ::-1])

left, right = st.columns(2)
with left.container(border=True):
    st.subheader("Original Image")
    st.image(image, use_container_width=True)
with right.container(border=True):
    st.subheader("Predict Image")
    st.image(predicted, use_container_width=True)

boxes = sorted(result.boxes, key=lambda b: -float(b.conf))
if not boxes:
    st.warning("Tidak ada objek terdeteksi. Coba turunkan Confidence Threshold.")
    st.stop()

st.subheader("Hasil Deteksi")
a, b, c = st.columns(3)
a.metric("Hasil utama", result.names[int(boxes[0].cls)])
b.metric("Confidence", f"{float(boxes[0].conf):.1%}")
c.metric("Jumlah objek", len(boxes))

st.dataframe(
    [{"No": i, "Kelas": result.names[int(x.cls)], "Confidence": float(x.conf) * 100}
     for i, x in enumerate(boxes, 1)],
    column_config={"Confidence": st.column_config.ProgressColumn(
        format="%.1f%%", min_value=0, max_value=100)},
    use_container_width=True, hide_index=True)

buffer = io.BytesIO()
predicted.save(buffer, format="PNG")
st.download_button("⬇️ Unduh hasil deteksi", buffer.getvalue(), "hasil_deteksi.png", "image/png")