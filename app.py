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
