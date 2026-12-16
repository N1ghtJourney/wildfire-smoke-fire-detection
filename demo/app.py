"""demo/app.py - Streamlit demo styled after the Figma mockup.
Run from the project root:  streamlit run demo/app.py
Live models (checkpoints, quick model, custom hooks) work on uploads; every <name>_preds.csv written by the team's
models appears as a stored-prediction model that works on test images. Check the wiring with demo/check_connections.py."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

import streamlit as st
from PIL import Image

from demo import connect, ui
from demo.inference import available_backends
from utils.io import load_split

CLASS_NAMES = connect.CLASS_NAMES
OFFLINE_SUFFIX = " (stored predictions)"

st.set_page_config(page_title="Wildfire smoke & fire detector", page_icon="🔥", layout="wide",initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)
cfg = connect.load_cfg()


@st.cache_resource
def get_preds():
    return connect.discover_preds(cfg)


@st.cache_resource
def get_specs():
    return available_backends(cfg)


@st.cache_resource
def get_model(name):
    return get_specs()[name]["factory"]()


@st.cache_data
def get_test_table():
    return load_split("test")


preds, specs = get_preds(), get_specs()
live_names = list(specs)
offline_map = {n + OFFLINE_SUFFIX: n for n in preds}
options = live_names + list(offline_map)

if not options:
    st.markdown(ui.header_html("NO MODEL FOUND"), unsafe_allow_html=True)
    st.markdown(ui.empty_html("No model and no *_preds.csv found. Run python demo/train_quick_model.py, "
                              "or python demo/check_connections.py to see what is missing."), unsafe_allow_html=True)
    st.stop()


def scores_for(choice):
    if choice in offline_map:
        return connect.scores_for(preds, offline_map[choice])
    spec = specs[choice]
    if spec.get("preds_name") in preds:
        return connect.scores_for(preds, spec["preds_name"])
    mf = spec.get("metrics_file")
    return json.loads(mf.read_text()) if mf and mf.exists() else None


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown(ui.sidebar_head_html(), unsafe_allow_html=True)
    choice = st.selectbox("Active classifier", options)
    st.markdown(ui.scores_html(scores_for(choice), CLASS_NAMES), unsafe_allow_html=True)
    thr_fire = st.slider("Fire alarm threshold", 0.05, 0.95, 0.50, 0.05)
    thr_smoke = st.slider("Smoke alarm threshold", 0.05, 0.95, 0.50, 0.05)
    st.markdown('<div class="side-note">P(fire) = p(fire only) + p(fire + smoke). '
                'P(smoke) = p(smoke) + p(fire + smoke). Choose thresholds on the validation set, not on test.</div>',
                unsafe_allow_html=True)
    st.markdown(ui.status_html(f"{len(live_names)} live, {len(preds)} stored"), unsafe_allow_html=True)

st.markdown(ui.header_html(f"{len(live_names)} LIVE · {len(preds)} STORED MODELS"), unsafe_allow_html=True)
# tab_live, tab_models, tab_figs = st.tabs(["Live analysis", "All models", "Evaluation figures"])
tab_live, tab_models, tab_figs = st.tabs(["Live analysis", "", ""])

# ================= tab 1: live analysis =================
with tab_live:
    with st.container(border=True):
        c1, c2 = st.columns([1, 1.3])
        c1.markdown(ui.step_html("01", "Input channel", "Select an image feed"), unsafe_allow_html=True)
        source = c2.radio("Image source", ["Upload", "Random test image"], index=1,
                          horizontal=True, label_visibility="collapsed")

    img, tag, truth, image_id = None, "", None, None
    if source == "Upload":
        f = st.file_uploader("Drop a JPG or PNG image", type=["jpg", "jpeg", "png"])
        if f:
            img, tag = Image.open(f).convert("RGB"), f"UPLOAD · {f.name}"
    else:
        s1, s2 = st.columns([1, 1])
        cls_choice = s1.selectbox("Class to sample from", ["any"] + CLASS_NAMES)
        clicked = s2.button("New random image", use_container_width=True)
        try:
            test = get_test_table()
            if clicked or st.session_state.get("sample_for") != cls_choice:
                pool = test if cls_choice == "any" else test[test["label"] == CLASS_NAMES.index(cls_choice)]
                st.session_state["sample"] = pool.sample(1).iloc[0].to_dict()
                st.session_state["sample_for"] = cls_choice
            row = st.session_state["sample"]
            if Path(row["filepath"]).exists():
                img = Image.open(row["filepath"]).convert("RGB")
                image_id = str(row["image_id"])
                tag, truth = f"TEST · {image_id}", CLASS_NAMES[int(row["label"])]
            else:
                st.warning("Image not found. Put D-Fire in data/raw/dfire/ and run from the project root.")
        except Exception as e:
            st.warning(f"Cannot load the test set: {e}")

    probs, ms, note = None, None, None
    if img is not None:
        if choice in offline_map:
            if image_id is None:
                note = "This model is a file of stored predictions: it only works on test images. Choose a live model to analyse an upload."
            else:
                probs = connect.stored_probs(preds[offline_map[choice]]["test"], image_id)
                if probs is None:
                    note = "This test image is not in the model's prediction file."
        else:
            t0 = time.perf_counter()
            try:
                probs = get_model(choice).predict(img)
            except Exception as e:
                note = f"Could not run this model: {e}"
            ms = (time.perf_counter() - t0) * 1000

    if img is None:
        st.markdown(ui.analysis_header_html(None), unsafe_allow_html=True)
        st.markdown(ui.empty_html("No image yet. Upload one or draw a random test image."), unsafe_allow_html=True)
    else:
        st.markdown(ui.analysis_header_html(ms, None if choice not in offline_map else "STORED PREDICTION"),
                    unsafe_allow_html=True)
        left, right = st.columns([1.15, 1])
        with left:
            correct = None if (truth is None or probs is None) else (CLASS_NAMES[int(probs.argmax())] == truth)
            st.markdown(ui.image_card_html(img, tag, truth, correct), unsafe_allow_html=True)
        with right:
            if probs is not None:
                st.markdown(ui.result_card_html(probs, CLASS_NAMES, thr_fire, thr_smoke), unsafe_allow_html=True)
            else:
                st.markdown(ui.empty_html(note or "No result."), unsafe_allow_html=True)

        if image_id is not None and preds:       # what every teammate's model said about this same image
            rows = []
            for name, d in preds.items():
                p = connect.stored_probs(d["test"], image_id)
                if p is not None:
                    rows.append({"name": name, "probs": p,
                                 "truth_idx": CLASS_NAMES.index(truth) if truth else None})
            # st.markdown(ui.models_on_image_html(rows, CLASS_NAMES), unsafe_allow_html=True)

# ================= tab 2: all models =================
# with tab_models:
#     st.markdown(ui.step_html("03", "Model comparison", "Scores computed from the stored prediction files"),
#                 unsafe_allow_html=True)
#     st.markdown("<br>", unsafe_allow_html=True)
#     st.markdown(ui.leaderboard_html(connect.leaderboard(preds)), unsafe_allow_html=True)

# ================= tab 3: figures =================
# with tab_figs:
#     st.markdown(ui.step_html("04", "Evaluation figures", f"Images found in {cfg['figures_dir']}"),
#                 unsafe_allow_html=True)
#     st.markdown("<br>", unsafe_allow_html=True)
#     st.markdown(ui.gallery_html(connect.discover_figures(cfg)), unsafe_allow_html=True)

st.markdown('<div class="foot">Research prototype trained on D-Fire (Master 2 RFVI project). '
            '<b>Not a certified safety system.</b></div>', unsafe_allow_html=True)
