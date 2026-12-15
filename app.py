import json, shutil, tempfile, zipfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from skimage.feature import hog

st.set_page_config(page_title="MangoCare | Fruit Disease Classifier", page_icon="🥭", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');
.stApp{background:#f5f8f2;color:#20392b}
.block-container{max-width:900px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(125deg,#123b29,#286b43 72%,#a8792d);padding:30px 32px;border-radius:24px;color:#fff;margin-bottom:22px;box-shadow:0 14px 35px #163e2b18}
.hero small{font-size:10px;letter-spacing:2px;font-weight:800;color:#d6ead9}
.hero h1{font-family:Manrope,sans-serif;color:white;font-size:34px;line-height:1.15;margin:10px 0}
.hero p{color:#e7f1e8;font-size:14px;margin:0}
.panel{background:white;border:1px solid #e5ece3;border-radius:18px;padding:20px;margin:12px 0}
.result{background:#eaf6ec;border:1px solid #cce7d1;border-radius:18px;padding:22px;text-align:center}
.reject{background:#fff0ed;border:1px solid #f2d0c8;border-radius:18px;padding:20px}
.muted{color:#758278;font-size:13px}
.stButton>button[kind="primary"]{background:#1e633e;border:0;border-radius:13px;min-height:48px;font-weight:800}
.stButton>button[kind="primary"]:hover{background:#174c30;border:0}
div[data-testid="stFileUploader"] section{border-radius:14px;border-color:#cad9ca;background:#fbfdfb}
.footer{text-align:center;color:#89958c;font-size:11px;padding-top:22px}
</style>
""",unsafe_allow_html=True)

st.markdown("""
<div class="hero">
 <small>MANGO FRUIT HEALTH · AI CLASSIFIER</small>
 <h1>Check your mango.<br/>Understand its health.</h1>
 <p>Upload a clear mango fruit photo to identify its condition with your trained MangoDHDS models.</p>
</div>
""",unsafe_allow_html=True)

@st.cache_resource
def load_models(folder_text):
    folder=Path(folder_text)
    required=["metadata.json","mango_fruit_vs_nonmango_verifier.keras",
              "mango_fruit_disease_mobilenetv2.keras","svm_model.joblib"]
    missing=[f for f in required if not (folder/f).is_file()]
    if missing: raise FileNotFoundError("Missing files: "+", ".join(missing))
    meta=json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
    verifier=tf.keras.models.load_model(folder/"mango_fruit_vs_nonmango_verifier.keras",compile=False)
    dl_model=tf.keras.models.load_model(folder/"mango_fruit_disease_mobilenetv2.keras",compile=False)
    svm_model=joblib.load(folder/"svm_model.joblib")
    return meta,verifier,dl_model,svm_model

def unpack_model_zip(upload):
    root=Path(tempfile.gettempdir())/"mangocare_fixed_model_bundle"
    if root.exists(): shutil.rmtree(root)
    root.mkdir(parents=True)
    archive_path=root/"models.zip"
    archive_path.write_bytes(upload.getvalue())
    extracted=root/"extracted"
    extracted.mkdir()
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            target=(extracted/name).resolve()
            if extracted.resolve() not in target.parents and target!=extracted.resolve():
                raise ValueError("The ZIP contains an invalid file path.")
        archive.extractall(extracted)
    for folder in [extracted]+[p for p in extracted.rglob("*") if p.is_dir()]:
        if (folder/"metadata.json").is_file():
            return folder
    raise FileNotFoundError("metadata.json was not found. Upload MangoDHDS_Models_Updated.zip.")

def make_dl_input(image, image_size):
    # Notebook Cell 14: PIL RGB -> resize to 224x224 -> float32 0..255.
    rgb=image.convert("RGB")
    return np.asarray(rgb.resize((image_size,image_size)),dtype=np.float32)[None,...]

def make_svm_features(image, feature_size=128):
    # Exact same preprocessing as notebook Cell 11 get_features():
    # cv2 BGR->RGB, cv2.resize(128,128), grayscale HOG, HSV histogram.
    rgb=np.asarray(image.convert("RGB"))
    rgb=cv2.resize(rgb,(feature_size,feature_size))
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    hog_feature=hog(
        gray, orientations=9, pixels_per_cell=(8,8),
        cells_per_block=(2,2), block_norm="L2-Hys"
    )
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    hist=cv2.calcHist(
        [hsv],[0,1,2],None,[8,8,8],
        [0,180,0,256,0,256]
    )
    hist=cv2.normalize(hist,hist).flatten()
    return np.concatenate([hog_feature,hist]).astype(np.float64).reshape(1,-1)

def predict(image, selected_model, assets):
    meta,verifier,dl_model,svm_model=assets
    class_names=meta["disease_classes"]
    verify_names=meta.get("verification_classes",["Mango_Fruit","Non_Mango"])
    image_size=int(meta.get("image_size",224))
    threshold=float(meta.get("verification_threshold",0.70))

    dl_input=make_dl_input(image,image_size)
    verify_probs=verifier.predict(dl_input,verbose=0)[0]
    mango_idx=verify_names.index("Mango_Fruit")
    verify_idx=int(np.argmax(verify_probs))
    mango_score=float(verify_probs[mango_idx])

    if verify_names[verify_idx]!="Mango_Fruit" or mango_score<threshold:
        return {"accepted":False,"mango_score":mango_score,"threshold":threshold}

    if selected_model=="MobileNetV2 (Deep Learning)":
        probabilities=dl_model.predict(dl_input,verbose=0)[0]
        predicted_id=int(np.argmax(probabilities))
        if predicted_id>=len(class_names):
            raise ValueError("MobileNetV2 output count does not match metadata disease_classes.")
        return {
            "accepted":True,"disease":class_names[predicted_id],
            "confidence":float(probabilities[predicted_id]),
            "mango_score":mango_score,"model":"MobileNetV2"
        }

    # The saved SVM is a sklearn Pipeline(StandardScaler, SVC).
    # Do not add another scaler or change feature normalization here.
    feature_size=int(meta.get("ml_image_size",128))
    svm_features=make_svm_features(image,feature_size)
    expected=int(getattr(svm_model,"n_features_in_",svm_features.shape[1]))
    if svm_features.shape[1]!=expected:
        raise ValueError(
            f"SVM feature-size mismatch: website created {svm_features.shape[1]} "
            f"features, but trained SVM expects {expected}. Use the matching notebook model."
        )
    predicted_id=int(svm_model.predict(svm_features)[0])
    if predicted_id<0 or predicted_id>=len(class_names):
        raise ValueError(f"SVM predicted class index {predicted_id}, but metadata has {len(class_names)} classes.")
    confidence=None
    # The notebook trained SVC without probability=True. Do not fabricate a probability.
    if hasattr(svm_model,"predict_proba"):
        try:
            probs=svm_model.predict_proba(svm_features)[0]
            confidence=float(np.max(probs))
        except Exception:
            confidence=None
    return {
        "accepted":True,"disease":class_names[predicted_id],
        "confidence":confidence,"mango_score":mango_score,"model":"SVM"
    }

with st.expander("Connect your trained model (first time)",expanded=True):
    model_zip=st.file_uploader(
        "Upload MangoDHDS_Models_Updated.zip",
        type=["zip"],help="Upload the ZIP downloaded from the final cell of your Colab notebook."
    )
    st.caption("The ZIP should contain metadata.json, both .keras models and svm_model.joblib.")

assets=None
if model_zip:
    try:
        model_folder=unpack_model_zip(model_zip)
        assets=load_models(str(model_folder))
        st.success("Trained MangoDHDS models connected successfully.")
    except Exception as exc:
        st.error(f"Model loading failed: {exc}")

st.markdown('<div class="panel"><h3 style="color:#183d2b;margin:0 0 5px">🥭 Upload mango fruit image</h3><p class="muted">Use a clear photo of one mango fruit · JPG, PNG or WEBP</p></div>',unsafe_allow_html=True)
image_file=st.file_uploader("Choose mango image",type=["jpg","jpeg","png","webp"],label_visibility="collapsed")
if image_file:
    try:
        image=Image.open(image_file).convert("RGB")
        st.image(image,caption="Selected image",use_container_width=True)
        selected=st.selectbox("Choose classifier",["MobileNetV2 (Deep Learning)","SVM (Machine Learning)"])
        if st.button("🌿 Identify Mango Condition",type="primary",use_container_width=True,disabled=assets is None):
            with st.spinner("Verifying image and classifying disease..."):
                result=predict(image,selected,assets)
            if not result["accepted"]:
                st.markdown('<div class="reject"><h3 style="margin:0;color:#8b3024">Image not accepted as mango fruit</h3><p style="margin:7px 0 0;color:#8b5149">The verifier did not reach the required mango confidence. Disease classification was not run.</p></div>',unsafe_allow_html=True)
                st.metric("Mango verification score",f'{result["mango_score"]:.1%}')
                st.caption(f"Required threshold: {result['threshold']:.0%}")
            else:
                st.markdown(
                    f'<div class="result"><div style="font-size:12px;letter-spacing:1.5px;font-weight:800;color:#39734a">MANGO FRUIT IDENTIFIED</div><div style="font-size:34px;margin:8px">🥭</div><div style="font-size:13px;color:#52735b">Predicted condition</div><div style="font-size:28px;font-weight:800;color:#173e2a;margin-top:4px">{result["disease"]}</div><div style="color:#52735b;font-size:12px;margin-top:8px">Model: {result["model"]}</div></div>',
                    unsafe_allow_html=True
                )
                a,b=st.columns(2)
                a.metric("Mango verification",f'{result["mango_score"]:.1%}')
                b.metric("Disease confidence",f'{result["confidence"]:.1%}' if result["confidence"] is not None else "Not available for this SVM")
                if result["confidence"] is not None:
                    st.progress(result["confidence"])
                else:
                    st.info("Your saved SVM was trained without probability calibration. It predicts the disease class correctly as a label, but does not produce a trustworthy confidence percentage. MobileNetV2 can show its softmax score.")
                st.caption("For educational use. Model predictions are not a confirmed agricultural diagnosis.")
    except Exception as exc:
        st.error(f"Prediction error: {exc}")
elif assets is None:
    st.info("Connect your trained model ZIP above first, then upload a mango fruit image.")

st.markdown('<div class="footer">MangoCare · Mango fruit disease classification</div>',unsafe_allow_html=True)
