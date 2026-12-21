"""memesis: educational prototype for recognizing altered copies of known images."""
from __future__ import annotations

import io

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from memesis_core import (
    TRANSFORMS, compare, create_demo_image, evaluate, evaluation_rows,
    modify, train_demo_model,
)

st.set_page_config(page_title="memesis | Image copy screening", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1160px; padding-top:2rem; padding-bottom:2rem;}
h1,h2,h3 {letter-spacing:-.035em;}
[data-testid="stMetricValue"] {font-size:1.65rem;}
[data-testid="stMetricLabel"] {font-size:.86rem;}
[data-testid="stImage"] img {border-radius:10px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px;}
.memesis-brand {display:flex;align-items:center;gap:10px;margin-bottom:.8rem;}
.memesis-symbol {width:30px;height:30px;display:inline-grid;place-items:center;
  background:#0c746b;color:#fff;font-weight:800;border-radius:9px;}
.memesis-wordmark {font-size:1.7rem;letter-spacing:-.055em;font-weight:800;}
.memesis-caption {font-size:.78rem;opacity:.72;margin-left:auto;letter-spacing:.025em;}
.memesis-hero {background:#132c32;color:#f8faf9;border-radius:20px;padding:32px 36px;
  margin-top:.35rem;margin-bottom:1.25rem;border:1px solid #32635f;}
.memesis-hero h1 {color:#fff!important;font-size:clamp(2rem,4.2vw,3.5rem);
  margin:.2rem 0 .8rem;line-height:1.05;max-width:850px;}
.memesis-hero p {color:#d7e7e3;font-size:1.07rem;line-height:1.55;max-width:790px;margin:0;}
.memesis-eyebrow {color:#9fe4d2;font-weight:700;font-size:.78rem;letter-spacing:.09em;}
@media(max-width:650px) {.memesis-hero {padding:22px;}.memesis-caption {display:none;}}
/* The measured-score dot stays fixed; the threshold line moves. */
.memesis-gauge {margin:.25rem 0 .5rem;}
.memesis-gauge-track {position:relative;height:12px;margin:14px 7px 5px;background:#e5e9ed;border-radius:8px;}
.memesis-gauge-zone {position:absolute;top:0;height:100%;background:#b9dcf8;border-radius:8px;}
.memesis-gauge-threshold {position:absolute;top:-6px;height:24px;border-left:2px dashed #0068c9;transform:translateX(-50%);z-index:2;}
.memesis-gauge-point {position:absolute;top:50%;width:13px;height:13px;background:#25354a;border:2px solid white;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 0 1px #25354a;z-index:3;}
.memesis-gauge-ends {display:flex;justify-content:space-between;font-size:.8rem;}
.memesis-gauge-legend {display:flex;gap:8px 16px;flex-wrap:wrap;align-items:center;font-size:.84rem;margin:.7rem 0 .1rem;}
.memesis-gauge-legend .dot {display:inline-block;width:10px;height:10px;background:#25354a;border-radius:50%;margin-right:6px;}
.memesis-gauge-legend .cutoff {display:inline-block;width:9px;height:12px;border-left:2px dashed #0068c9;margin-right:3px;vertical-align:middle;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="memesis-brand">
  <span class="memesis-symbol" aria-hidden="true">m</span>
  <span class="memesis-wordmark">memesis.</span>
  <span class="memesis-caption">Student research prototype</span>
</div>
""", unsafe_allow_html=True)

PAGES = ["Home", "Scanner", "Accuracy lab", "Architecture"]
if "page" not in st.session_state:
    st.session_state.page = "Home"
page = st.radio("Navigate", PAGES, horizontal=True, key="page",
                label_visibility="collapsed")
st.divider()


def go_to(name):
    st.session_state.page = name


@st.cache_resource(show_spinner="Training the demonstration model on synthetic artwork…")
def model():
    return train_demo_model()


@st.cache_data(show_spinner="Evaluating held-out synthetic image pairs…")
def cached_evaluation(phash_max, ml_min):
    return evaluation_rows(phash_max, ml_min)


def read_test_image(file):
    """Display a helpful error rather than silently replacing an invalid upload."""
    if file is None:
        return None
    try:
        if file.size > 20 * 1024 * 1024:
            st.error("Please choose a test image smaller than 20 MB.")
            return None
        with Image.open(io.BytesIO(file.getvalue())) as image:
            if image.width * image.height > 16_000_000:
                st.error("Please choose a smaller test image (under 16 megapixels).")
                return None
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("This file could not be read as an image. Try another PNG or JPEG.")
        return None


def render_home():
    st.markdown("""
    <section class="memesis-hero">
      <div class="memesis-eyebrow">IMAGE SAFETY RESEARCH</div>
      <h1>Recognize harmful images when they reappear in altered form.</h1>
      <p>memesis investigates whether image fingerprinting and machine learning can
      recognize modified copies of previously reported images, helping protect
      young people and others affected by harmful deepfakes while minimizing
      incorrect matches.</p>
    </section>
    """, unsafe_allow_html=True)
    a, b = st.columns([1, 1], gap="large")
    with a:
        st.subheader("The problem")
        st.write("A harmful deepfake can keep circulating even after it has been reported. A repost may be cropped, compressed, or otherwise changed, making exact-file matching insufficient.")
        st.write("Our goal is to help people affected by image-based abuse by investigating a method for recognizing previously reported material when it is uploaded again.")
        st.button("Open the scanner", type="primary", use_container_width=True,
                  on_click=go_to, args=("Scanner",))
    with b:
        with st.container(border=True):
            st.markdown("**Same image, different appearance**")
            orig = create_demo_image(41)
            left, right = st.columns(2)
            left.image(orig, caption="Known reference", use_container_width=True)
            right.image(modify(orig, "Crop + resize"), caption="Modified test copy", use_container_width=True)
            st.caption("Harmless generated artwork represents the copy-matching problem.")

    st.divider()
    st.subheader("Our research question")
    st.markdown("How can ML-assisted image fingerprinting improve recognition of modified copies of known images while minimizing false positives?")
    st.subheader("How it works")
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        with st.container(border=True):
            st.markdown("### 1. Fingerprint")
            st.write("Extract compact patterns that represent an image's visual information.")
    with col2:
        with st.container(border=True):
            st.markdown("### 2. Compare")
            st.write("Measure differences between a known reference and a test image.")
    with col3:
        with st.container(border=True):
            st.markdown("### 3. Evaluate")
            st.write("Use a small trained model, compare methods, and measure incorrect matches.")

    st.button("Explore the accuracy lab", use_container_width=True,
              on_click=go_to, args=("Accuracy lab",))
    st.info("**Current scope:** This is an educational image-copy screening prototype, not an AI-origin detector or real moderation system. It uses harmless synthetic artwork. It cannot establish consent, harm, or authenticity.")



def matching_gauge(score, cutoff, max_value, lower_is_closer):
    """Show the measured score and movable decision cutoff on one scale."""
    score_pct = max(0.0, min(100.0, score / max_value * 100))
    cutoff_pct = max(0.0, min(100.0, cutoff / max_value * 100))
    if lower_is_closer:
        left, width = 0.0, cutoff_pct
        left_label, right_label = "0", str(int(max_value))
        cutoff_label = f"Threshold ≤ {int(cutoff)}"
        margin = cutoff - score
        difference = (f"{abs(margin):g} below the maximum" if margin > 0
                      else f"{abs(margin):g} above the maximum" if margin < 0
                      else "Exactly at the maximum")
        description = f"Measured distance {score:g} out of {max_value:g}; {cutoff_label}."
    else:
        left, width = cutoff_pct, 100.0 - cutoff_pct
        left_label, right_label = "0%", "100%"
        cutoff_label = f"Threshold ≥ {cutoff:.0%}"
        margin = (score - cutoff) * 100
        difference = (f"{abs(margin):.1f} percentage points above the minimum" if margin > 1e-8
                      else f"{abs(margin):.1f} percentage points below the minimum" if margin < -1e-8
                      else "Exactly at the minimum")
        description = f"Measured model score {score:.1%}; {cutoff_label}."
    st.markdown(f"""
<div class="memesis-gauge" role="img" aria-label="{description} {difference}.">
    <div class="memesis-gauge-track">
        <div class="memesis-gauge-zone" style="left:{left:.5f}%;width:{width:.5f}%;"></div>
        <div class="memesis-gauge-threshold" style="left:{cutoff_pct:.5f}%;"></div>
        <div class="memesis-gauge-point" style="left:{score_pct:.5f}%;"></div>
    </div>
    <div class="memesis-gauge-ends"><span>{left_label}</span><span>{right_label}</span></div>
    <div class="memesis-gauge-legend"><span><i class="dot"></i>Measured score</span><span><i class="cutoff"></i>{cutoff_label}</span></div>
</div>
""", unsafe_allow_html=True)
    st.caption(f"{difference}. The blue region represents scores that flag a copy.")


def render_scanner():
    st.header("Image scanner")
    st.write("Choose a reference image and a test image. Compare their visual features to investigate whether they are copies.")
    st.caption("Use only harmless, non-sensitive images. The samples are fictional artwork; do not upload personal, private, or intimate photographs.")
    c1, c2 = st.columns(2, gap="large")
    ref_img = scan_img = None
    with c1:
        with st.container(border=True):
            st.subheader("1. Select a reference")
            st.caption("This stands in for a previously reported and verified image.")
            ref_choice = st.selectbox("Reference image", ["Sample artwork A", "Sample artwork B", "Upload harmless test image"], key="reference_choice")
            if ref_choice == "Upload harmless test image":
                ref_file = st.file_uploader("Upload reference", type=["png", "jpg", "jpeg"], key="ref",
                                            help="Only harmless, non-sensitive artwork.")
                ref_img = read_test_image(ref_file)
            else:
                ref_img = create_demo_image(41 if ref_choice == "Sample artwork A" else 42)
            if ref_img is not None:
                st.image(ref_img, caption="Known reference", use_container_width=True)
            else:
                st.caption("Choose a valid reference image to continue.")
    with c2:
        with st.container(border=True):
            st.subheader("2. Select a test image")
            st.caption("Simulate an altered repost or select a different image.")
            mode = st.radio("Test source", ["Use a simulated modification", "Upload a harmless test image"], key="scanner_mode")
            if mode == "Use a simulated modification":
                options = ["Original (no change)", *TRANSFORMS, "Unrelated image"]
                kind = st.selectbox("Modification", options, index=2, key="modification")
                if ref_img is not None:
                    scan_img = modify(ref_img, kind)
            else:
                scan_file = st.file_uploader("Upload test image", type=["png", "jpg", "jpeg"], key="scan")
                scan_img = read_test_image(scan_file)
            if scan_img is not None:
                st.image(scan_img, caption="Test submission", use_container_width=True)
            else:
                st.caption("Select or upload a test image to continue.")

    st.subheader("3. View matching results")
    st.caption("Change the images to change the measured scores. Move the thresholds to change the cutoff markers and matching decisions.")
    threshold = st.session_state.get("scanner_phash", 12)
    ml_threshold = st.session_state.get("scanner_ml", .90)
    with st.expander("Matching thresholds", expanded=True):
        p_col, m_col = st.columns(2)
        with p_col:
            threshold = st.slider("pHash maximum distance", 0, 32, 12, key="scanner_phash",
                                  help="Lower means stricter. An image is flagged when its distance is at or below this limit.")
        with m_col:
            ml_threshold = st.slider("ML minimum match score", .50, .99, .90, .01, key="scanner_ml",
                                     format="%.2f", help="Higher means stricter. An image is flagged when its score is at or above this limit.")
        st.caption("The two thresholds work in opposite directions: pHash is a distance (lower is closer); ML is a learned match score (higher is closer).")

    if ref_img is None or scan_img is None:
        st.info("Select two valid test images to see the result.")
        return

    try:
        res = compare(ref_img, scan_img, model())
    except Exception:
        st.error("The comparison could not be completed. Please try another harmless test image.")
        return
    simple = res["phash_distance"] <= threshold
    learned = res["ml_match_score"] >= ml_threshold

    if simple and learned:
        st.warning("**Potential copy detected.** Both methods flag the test image at the selected thresholds. A real platform would still require a verified report and human or policy-governed review.")
    elif simple or learned:
        st.info("**Uncertain match.** One method flags the image and the other does not. Further review is needed.")
    else:
        st.success("**No copy detected at these settings.** Neither method flags the test image. This does not establish that it is authentic or safe.")

    p, m = st.columns(2, gap="medium")
    with p:
        with st.container(border=True):
            st.markdown("**Fingerprint baseline**")
            st.metric("pHash distance (lower is closer)", f'{res["phash_distance"]} / 64')
            matching_gauge(res["phash_distance"], threshold, 64, True)
            st.caption(f'{res["phash_distance"]} of 64 fingerprint positions differ. Flag threshold: ≤ {threshold}.')
            st.write("**Flags a copy**" if simple else "**Does not flag a copy**")
    with m:
        with st.container(border=True):
            st.markdown("**ML-assisted method**")
            st.metric("Learned match score (higher is closer)", f'{res["ml_match_score"]:.1%}')
            matching_gauge(res["ml_match_score"], ml_threshold, 1, False)
            st.caption(f'Flag when score ≥ {ml_threshold:.0%}. This is a model score, not verified real-world probability.')
            st.write("**Flags a copy**" if learned else "**Does not flag a copy**")

    st.caption(f'{int(simple)+int(learned)} of 2 methods flag a copy. The score measures visual correspondence only; it cannot determine whether the image is harmful or AI-generated.')
    st.button("See how the methods perform across many test images", on_click=go_to,
              args=("Accuracy lab",), use_container_width=True)


def render_accuracy():
    st.header("Accuracy lab")
    st.write("Compare a perceptual-fingerprint baseline with ML-assisted matching using separate, held-out synthetic artwork. Change the thresholds to see the trade-off between detecting copies and avoiding incorrect flags.")
    st.caption("These results are a small synthetic-image experiment, not validated accuracy on real deepfakes, people, or social media.")
    p_col, m_col = st.columns(2)
    with p_col:
        exp_p = st.slider("pHash maximum distance", 0, 32, 12, key="exp_p",
                          help="Lower is stricter: fewer images pass.")
    with m_col:
        exp_m = st.slider("ML minimum match score", .50, .99, .90, .01, key="exp_m",
                          format="%.2f", help="Higher is stricter: fewer images pass.")

    rows = cached_evaluation(exp_p, exp_m)
    base = evaluate(rows, "baseline_match")
    learned = evaluate(rows, "hybrid_ml_match")
    num_pos = sum(r["actual_copy"] for r in rows)
    num_neg = len(rows) - num_pos
    a, b, c = st.columns(3)
    a.metric("Test pairs", len(rows))
    b.metric("Actual copies", num_pos)
    c.metric("Unrelated pairs", num_neg)

    st.subheader("Performance comparison")
    summary = pd.DataFrame([
        {"Method": "pHash baseline", "Precision": base["precision"], "Recall": base["recall"],
         "False positive rate": base["false_positive_rate"], "False positives": base["FP"], "Missed copies": base["FN"]},
        {"Method": "ML-assisted matching", "Precision": learned["precision"], "Recall": learned["recall"],
         "False positive rate": learned["false_positive_rate"], "False positives": learned["FP"], "Missed copies": learned["FN"]},
    ])
    st.dataframe(summary.style.format({"Precision": "{:.1%}", "Recall": "{:.1%}", "False positive rate": "{:.1%}"}),
                 hide_index=True, use_container_width=True)
    if base["TP"] + base["FP"] == 0 or learned["TP"] + learned["FP"] == 0:
        st.caption("A method with no flagged pairs has mathematically undefined precision; the existing evaluation function reports it as 0%.")
    st.caption("Precision is measured among flagged pairs; recall among actual copies. False-positive rate is measured among unrelated pairs.")
    st.bar_chart(summary.set_index("Method")[["Precision", "Recall", "False positive rate"]])
    st.caption("Higher precision and recall are better; lower false-positive rate is better.")

    with st.expander("What do these metrics mean?", expanded=True):
        d, e, f = st.columns(3)
        with d:
            st.markdown("**Precision**")
            st.write("Of the pairs flagged as copies, how many actually were copies?")
            st.caption("Example: 8 correct flags out of 10 flags = 80%.")
        with e:
            st.markdown("**Recall**")
            st.write("Of all the actual copies, how many did the scanner find?")
            st.caption("Example: 8 found out of 10 actual copies = 80%.")
        with f:
            st.markdown("**False positives**")
            st.write("Unrelated images that the scanner incorrectly identifies as copies.")
            st.caption("Example: 2 flagged out of 20 unrelated pairs = 10% false-positive rate.")
        st.markdown("**Missed copy (false negative):** A real copy that was not flagged.")
        st.write("A stricter threshold can reduce false positives, but may also miss true copies. A looser threshold may find more copies, but can flag more unrelated images.")

    by_transform = []
    for transform in TRANSFORMS:
        selected = [r for r in rows if r["transformation"] == transform]
        by_transform.append({
            "Modification": transform,
            "pHash detected": sum(r["baseline_match"] for r in selected),
            "ML detected": sum(r["hybrid_ml_match"] for r in selected),
            "Total copies": len(selected),
        })
    breakdown = pd.DataFrame(by_transform)
    st.subheader("Detection by modification")
    # Side-by-side bars compare methods on the same copies, avoiding stacked totals.
    chart_data = breakdown.melt(
        id_vars=["Modification", "Total copies"],
        value_vars=["pHash detected", "ML detected"],
        var_name="Method", value_name="Detected copies",
    )
    chart_data["Method"] = chart_data["Method"].map({
        "pHash detected": "pHash baseline", "ML detected": "ML-assisted matching",
    })
    methods = ["pHash baseline", "ML-assisted matching"]
    detection_chart = alt.Chart(chart_data).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("Modification:N", title="Image modification", sort=list(TRANSFORMS),
                axis=alt.Axis(labelAngle=-25, labelFontSize=14, titleFontSize=15,
                              labelLimit=180, labelPadding=8, titlePadding=14)),
        xOffset=alt.XOffset("Method:N", sort=methods),
        y=alt.Y("Detected copies:Q", title="Copies detected",
                scale=alt.Scale(domain=[0, int(breakdown["Total copies"].max())]),
                axis=alt.Axis(labelFontSize=14, titleFontSize=15, tickMinStep=1,
                              titlePadding=12, labelPadding=6)),
        color=alt.Color("Method:N", sort=methods,
                        scale=alt.Scale(domain=methods, range=["#83C9FF", "#0068C9"]),
                        legend=alt.Legend(title=None, orient="top", labelFontSize=13,
                                          symbolSize=130, labelLimit=200)),
        tooltip=["Modification:N", "Method:N", "Detected copies:Q", "Total copies:Q"],
    ).properties(height=330)
    st.altair_chart(detection_chart, use_container_width=True)
    st.dataframe(breakdown, hide_index=True, use_container_width=True)
    st.caption("Each modification has the same number of held-out copies in this experiment.")

    with st.expander("Confusion counts and all test cases"):
        confusion = pd.DataFrame([
            {"Method": "pHash baseline", "Correct flags": base["TP"], "Incorrect flags": base["FP"],
             "Missed copies": base["FN"], "Correct rejections": base["TN"]},
            {"Method": "ML-assisted matching", "Correct flags": learned["TP"], "Incorrect flags": learned["FP"],
             "Missed copies": learned["FN"], "Correct rejections": learned["TN"]},
        ])
        st.dataframe(confusion, hide_index=True, use_container_width=True)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.download_button("Download test results (CSV)", pd.DataFrame(rows).to_csv(index=False),
                       "memesis_experiment_results.csv", "text/csv")
    st.caption("Try different thresholds, then record both the settings and the resulting metrics. Thresholds chosen by testing this dataset cannot establish performance on unseen real-world images.")


def render_architecture():
    st.header("Architecture & next steps")
    st.subheader("How the existing prototype works")
    st.markdown("""
    - **Perceptual hashing (pHash):** turns an image into a compact 64-bit representation of visual patterns. The baseline counts positions that differ.
    - **Difference hashing (dHash):** measures neighboring brightness changes as another visual feature.
    - **Crop-aware distance:** compares full-image and centrally cropped fingerprints.
    - **Color histogram distance:** compares the distribution of red, green, and blue intensities.
    - **ML-assisted comparison:** a logistic regression model learns how the four features distinguish copies from unrelated images in generated training artwork.
    """)
    st.subheader("A possible future platform workflow")
    st.markdown("""
    1. **Verified report:** a platform receives and verifies a report.
    2. **Screen new upload:** a screening API compares visual features against an authorized index of reported images.
    3. **Flag potential copies:** a separately validated model identifies possible matches for policy-governed review.
    4. **Review and appeal:** protect privacy, evaluate evidence, and allow incorrect flags to be challenged.
    """)
    live, future = st.columns(2)
    with live:
        with st.container(border=True):
            st.markdown("### Implemented today")
            st.markdown("""
            - Local image comparison
            - Trained demonstration classifier
            - Synthetic evaluation and threshold controls
            - False-positive metrics and CSV export
            """)
    with future:
        with st.container(border=True):
            st.markdown("### Future research")
            st.markdown("""
            - Verified reporting and secure reference index
            - Platform API and privacy safeguards
            - Evaluation with more diverse authorized examples
            - PDQ, SSCD, C2PA, and separate AI-origin detection
            """)
    st.warning("This demonstration is not appropriate for real moderation decisions. A visual match, AI-origin classifier, or content credential cannot establish consent. Real systems require safeguards, privacy protections, verified reports, human review, and appeals.")
    st.markdown("""
    **Research starting points:**
    - [Meta ThreatExchange / PDQ](https://github.com/meta/ThreatExchange)
    - [Meta SSCD copy detection](https://github.com/facebookresearch/sscd-copy-detection)
    - [C2PA specifications](https://spec.c2pa.org/)
    - [StopNCII](https://stopncii.org/how-it-works/)
    - [Presidential SI Challenge requirements](https://orise.orau.gov/si-challenge/complete-the-challenge/requirements.html)
    """)


if page == "Home":
    render_home()
elif page == "Scanner":
    render_scanner()
elif page == "Accuracy lab":
    render_accuracy()
else:
    render_architecture()

st.divider()
st.caption("memesis · Student research prototype · Synthetic test artwork · No paid APIs or external model keys required")
