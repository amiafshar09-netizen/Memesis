"""Memesis: educational image fingerprinting + small machine-learning demo."""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st
from PIL import Image

from memesis_core import (
    TRANSFORMS, compare, create_demo_image, evaluate, evaluation_rows,
    modify, train_demo_model,
)

st.set_page_config(page_title="memesis | Image Safety Scanner", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1050px; padding-top:2rem;}
h1, h2, h3 {letter-spacing:-.03em;}
[data-testid="stMetricValue"] {font-size:1.6rem;}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ memesis")
st.caption("A student research prototype · Recognizing altered copies of known images while measuring false positives")
st.info("**Safety:** This demonstration uses harmless artwork, not real abuse reports. A visual match does **not** establish that an image is AI-generated, harmful, or non-consensual. Do not upload private or intimate photographs.")

@st.cache_resource(show_spinner="Training a lightweight ML example on harmless synthetic images...")
def model():
    return train_demo_model()

ml = model()
scan_tab, study_tab, design_tab = st.tabs(["🔎 Try the scanner", "📊 Test accuracy", "⚙️ Architecture & next steps"])

with scan_tab:
    st.subheader("Step 1: Register a known reference (simulated report)")
    st.write("For a real service, reports would need proper verification. Here we use a fictional reference image for safe testing.")
    c1,c2=st.columns(2)
    with c1:
        reference_choice=st.selectbox("Reference image", ["Sample artwork A", "Sample artwork B", "Upload my own harmless image"])
        if reference_choice=="Upload my own harmless image":
            ref_file=st.file_uploader("Reference", type=["png","jpg","jpeg"], key="ref", help="Only non-sensitive test images")
            ref_img=Image.open(io.BytesIO(ref_file.getvalue())).convert("RGB") if ref_file else create_demo_image(41)
        else:
            ref_img=create_demo_image(41 if reference_choice=="Sample artwork A" else 42)
        st.image(ref_img, caption="Reference image (fictional)", use_container_width=True)
    with c2:
        st.subheader("Step 2: Simulate a new upload")
        mode=st.radio("Choose a safe test", ["Automatically modify the reference", "Upload a different harmless image"], horizontal=False)
        if mode=="Automatically modify the reference":
            kind=st.selectbox("Image modification", TRANSFORMS+["Unrelated image"], index=1)
            scan_img=modify(ref_img,kind)
        else:
            scan_file=st.file_uploader("Image to scan", type=["png","jpg","jpeg"], key="scan")
            scan_img=Image.open(io.BytesIO(scan_file.getvalue())).convert("RGB") if scan_file else create_demo_image(99)
        st.image(scan_img, caption="Image submitted for screening", use_container_width=True)
    st.subheader("Step 3: Compare fingerprints")
    st.caption("These scores estimate whether the images are copies. They do not detect AI origin or establish that material is harmful.")
    c3,c4=st.columns(2)
    with c3:
        threshold=st.slider("Simple pHash distance threshold (max)", 0,32,12)
    with c4:
        ml_threshold=st.slider("ML match threshold (min)",.50,.99,.90,.01)
    try:
        res=compare(ref_img,scan_img,ml)
        simple = res["phash_distance"]<=threshold
        learned = res["ml_match_score"]>=ml_threshold
        m1,m2,m3=st.columns(3)
        m1.metric("pHash distance (0–64)",res["phash_distance"])
        m2.metric("ML match score",f'{res["ml_match_score"]:.1%}')
        m3.metric("Methods flagging copy",f'{int(simple)+int(learned)} of 2')
        if simple and learned:
            st.warning("**Likely copy of the reference.** In a real system, action would still depend on a verified abuse report and platform policy.")
        elif simple or learned:
            st.info("**Uncertain match — review recommended.** The methods disagree.")
        else:
            st.success("**No known copy match at these thresholds.** This does not verify authenticity or safety.")
    except Exception as ex:
        st.error(f"Couldn't process the image: {ex}")

with study_tab:
    st.subheader("Compare a fingerprint baseline against learned matching")
    st.write("A small supervised model learns from features including perceptual hash differences, a crop-aware distance, and color histograms. Test images come from separate synthetic originals not seen during training.")
    st.caption("This is a classroom-scale experiment on generated art, **not** validated performance on real social media, authentic deepfakes, or abuse cases.")
    exp_p=st.slider("Baseline pHash max distance",0,32,12,key="exp_p")
    exp_m=st.slider("Learned-model minimum score",.50,.99,.90,.01,key="exp_m")
    rows=evaluation_rows(exp_p,exp_m)
    base=evaluate(rows,"baseline_match")
    learned=evaluate(rows,"hybrid_ml_match")
    summary=pd.DataFrame([
        {"Method":"pHash baseline","Precision":base["precision"],"Recall":base["recall"],"False positive rate":base["false_positive_rate"],"False positives":base["FP"],"Missed copies":base["FN"]},
        {"Method":"ML-assisted matching","Precision":learned["precision"],"Recall":learned["recall"],"False positive rate":learned["false_positive_rate"],"False positives":learned["FP"],"Missed copies":learned["FN"]},
    ])
    st.dataframe(summary.style.format({"Precision":"{:.1%}","Recall":"{:.1%}","False positive rate":"{:.1%}"}),hide_index=True,use_container_width=True)
    st.caption(f"Held-out evaluation: {len(rows)} image pairs; {sum(x['actual_copy'] for x in rows)} modified copies and {sum(not x['actual_copy'] for x in rows)} unrelated images.")
    by_transform=[]
    for transform in TRANSFORMS:
        selected=[r for r in rows if r["transformation"]==transform]
        by_transform.append({"Modification":transform,"pHash detected":sum(r["baseline_match"] for r in selected),"ML detected":sum(r["hybrid_ml_match"] for r in selected),"Total copies":len(selected)})
    st.write("**Copies detected, by modification**")
    st.dataframe(pd.DataFrame(by_transform),hide_index=True,use_container_width=True)
    with st.expander("See all test cases"):
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    st.download_button("Download results (CSV)", pd.DataFrame(rows).to_csv(index=False),"memesis_experiment_results.csv","text/csv")
    st.write("**Discussion:** Try different thresholds. Can you increase detection without creating false positives? What additional images or tests would you need before trusting these results?")

with design_tab:
    st.subheader("How a future platform integration could work")
    st.markdown("""
    1. **Image submitted:** a participating service sends the uploaded image to a screening API.
    2. **Reference matching:** memesis computes fingerprint features and searches an index of previously *verified* abuse reports.
    3. **ML-assisted comparison:** an independently evaluated model checks whether the new upload is a modified copy.
    4. **Decision:** the platform allows, requests review, or takes policy-governed action; a false match must be appealable.
    5. **Separate future module:** AI-origin detection and C2PA validation can supply additional evidence but **cannot establish consent**.
    """)
    st.subheader("What's real in this prototype?")
    st.write("✅ Working local image comparison; ✅ trained machine-learning classifier; ✅ safe synthetic image experiments; ✅ false-positive metrics; ✅ CSV export.")
    st.write("🚧 Not yet implemented: real report verification, persistent case database, live third-party API, robust privacy protections, PDQ/SSCD, C2PA, or reliable new-AI-image detection.")
    st.warning("Real reporting systems must use appropriate safeguards, avoid retaining intimate imagery, protect minors, verify abuse claims, and support human review and appeals. This demo is NOT suitable for real moderation decisions.")
    st.markdown("""
    **Research starting points:**
    - [Meta ThreatExchange / PDQ](https://github.com/meta/ThreatExchange)
    - [Meta SSCD copy detection](https://github.com/facebookresearch/sscd-copy-detection)
    - [C2PA specifications](https://spec.c2pa.org/)
    - [StopNCII](https://stopncii.org/how-it-works/)
    - [Presidential SI Challenge requirements](https://orise.orau.gov/si-challenge/complete-the-challenge/requirements.html)
    """)

st.divider()
st.caption("memesis • Student prototype • No paid APIs or external model keys required • Code and limitations should be disclosed in the competition submission")
