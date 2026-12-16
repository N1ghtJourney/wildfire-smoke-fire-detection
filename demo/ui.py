"""demo/ui.py - styling and HTML building blocks (matches the Figma mockup)."""
import base64
import html
import io

from PIL import Image

RED, AMBER, GREEN = "#d9453d", "#d98a2b", "#2f8f5b"
# none, smoke, fire only, fire + smoke
CLASS_COLORS = [GREEN, AMBER, RED, RED]

FLAME = ('<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
         'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
         '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.07-2.14-.22-4.05 2-6 .5 2.5 2 4.9 4 6.5 '
         '2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.15.43-2.3 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>')

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: #f4f3ee; }
#MainMenu, footer, [data-testid="stDeployButton"] { visibility: hidden; display: none; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; max-width: 1180px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #17211d; }
[data-testid="stSidebar"] * { color: #e9efe9; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div, [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"] { background: #1e2b26 !important; border: 1px solid #2c3b35 !important; border-radius: 12px; color: #e9efe9 !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] .react-aria-ComboBox,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] { background: #1e2b26 !important; border: 1px solid #2c3b35 !important; border-radius: 12px !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] input { background: transparent !important; color: #e9efe9 !important; -webkit-text-fill-color: #e9efe9; border: 0 !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg { fill: #aab8b0; }
[data-testid="stSidebar"] label p { font-size: 13px; font-weight: 500; color: #aab8b0 !important; }
.side-eyebrow { font-size: 11px; letter-spacing: .14em; color: #8fa196; font-weight: 600; margin: 4px 0 6px; }
.side-title { font-size: 34px; line-height: 1.05; font-weight: 700; color: #fff; margin-bottom: 22px; }
.score-card { border: 1px solid #2c3b35; border-radius: 14px; padding: 14px; margin: 8px 0 14px; background: #1a2621; }
.score-card h4 { margin: 0 0 4px; font-size: 15px; color: #fff; }
.score-card .sub { font-size: 12px; color: #8fa196; margin-bottom: 10px; }
.score-pair { display: grid; grid-template-columns: 1fr 1fr; border: 1px solid #2c3b35; border-radius: 10px; margin-bottom: 12px; }
.score-pair div { padding: 8px 10px; }
.score-pair div + div { border-left: 1px solid #2c3b35; }
.score-pair small { display: block; font-size: 10px; letter-spacing: .08em; color: #8fa196; }
.score-pair b { font-size: 22px; color: #fff; font-weight: 600; }
.rec-row { display: flex; justify-content: space-between; font-size: 12px; margin-top: 8px; }
.rec-bar { height: 3px; border-radius: 2px; background: #2c3b35; margin-top: 4px; }
.rec-bar i { display: block; height: 3px; border-radius: 2px; }
.side-note { font-size: 11px; color: #7f9a8a; line-height: 1.5; margin-top: 6px; }
.side-status { display: flex; align-items: center; gap: 10px; border-top: 1px solid #2c3b35; padding-top: 14px; margin-top: 14px; font-size: 12px; }
.side-status .dot { width: 12px; height: 12px; border-radius: 50%; background: #4fbf84; box-shadow: 0 0 0 4px #4fbf8433; }
.side-status small { color: #8fa196; display: block; }

/* ---------- header ---------- */
.hdr { display: flex; align-items: center; gap: 16px; margin-bottom: 18px; }
.logo { width: 56px; height: 56px; border-radius: 50%; background: #253b32; color: #fff; display: flex; align-items: center; justify-content: center; }
.ttl { font-size: 24px; font-weight: 700; color: #253b32; }
.sub { font-size: 11px; letter-spacing: .12em; color: #7c8a82; margin-top: 3px; }
.status { margin-left: auto; font-size: 11px; letter-spacing: .1em; color: #5a6a62; font-weight: 600; display: flex; align-items: center; gap: 8px; }
.status .dot { width: 9px; height: 9px; border-radius: 50%; background: #2f8f5b; }

/* ---------- steps ---------- */
.step { display: flex; align-items: center; gap: 14px; }
.step .num { width: 44px; height: 44px; border-radius: 50%; background: #253b32; color: #fff; font-weight: 600; display: flex; align-items: center; justify-content: center; font-size: 14px; }
.step.light .num { background: transparent; color: #253b32; border: 1px solid #cfd3cc; }
.step b { font-size: 15px; display: block; color: #253b32; }
.step small { color: #7c8a82; font-size: 12px; }
.chip { background: #e8e8e1; color: #6b786f; font-size: 10px; letter-spacing: .1em; font-weight: 600; padding: 7px 12px; border-radius: 8px; }
.row-between { display: flex; align-items: center; justify-content: space-between; margin: 18px 0 12px; }

[data-testid="stVerticalBlockBorderWrapper"] { background: #fbfbf7; border-radius: 22px; border: 1px solid #ecece4; box-shadow: 0 6px 24px #0000000d; }
div[role="radiogroup"] { background: #e8e8e1; border-radius: 12px; padding: 5px; gap: 4px; justify-content: center; }
div[role="radiogroup"] label { padding: 8px 18px; border-radius: 9px; }
div[role="radiogroup"] label:has(input:checked) { background: #253b32; }
div[role="radiogroup"] label:has(input:checked) p { color: #fff !important; }
label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
div[role="radiogroup"] label { color: #253b32 !important; }
div[role="radiogroup"] label p { color: #253b32 !important; }

/* ---------- image + result cards ---------- */
.img-card { position: relative; width: 100%; height: 0; border-radius: 22px; overflow: hidden; box-shadow: 0 10px 30px #0000001f; background-size: 100% 100%; background-repeat: no-repeat; }
.img-card .frame { position: absolute; inset: 18px; border: 1px solid #ffffff55; border-radius: 14px; pointer-events: none; }
.img-card .tag { position: absolute; top: 28px; left: 30px; background: #17211dd9; color: #fff; font-size: 11px; letter-spacing: .06em; font-weight: 600; padding: 8px 12px; border-radius: 8px; }
.truth { display: inline-flex; align-items: center; gap: 10px; background: #2b3532; color: #fff; padding: 10px 16px; border-radius: 10px; font-size: 13px; margin-top: 14px; }
.truth .ok { color: #6fd39a; font-weight: 600; } .truth .bad { color: #ff7d73; font-weight: 600; }
.res-card { background: #fbfbf7; border: 1px solid #ecece4; border-radius: 22px; padding: 14px; box-shadow: 0 6px 24px #0000000d; }
.alert { border-radius: 14px; padding: 18px; color: #fff; display: flex; align-items: center; gap: 14px; }
.alert.fire { background: #d9453d; } .alert.smoke { background: #d98a2b; } .alert.safe { background: #2f8f5b; }
.alert .ic { width: 46px; height: 46px; border-radius: 50%; background: #ffffff2e; display: flex; align-items: center; justify-content: center; }
.alert b { font-size: 16px; letter-spacing: .04em; display: block; } .alert small { font-size: 12px; opacity: .9; }
.alert .live { margin-left: auto; background: #ffffff26; font-size: 10px; letter-spacing: .1em; padding: 6px 10px; border-radius: 6px; font-weight: 600; }
.eyebrow { font-size: 10px; letter-spacing: .14em; color: #7c8a82; font-weight: 600; margin: 22px 0 6px 4px; }
.pred { font-size: 26px; font-weight: 300; line-height: 1.15; margin: 0 4px; color: #253b32; }
.pred b { font-weight: 700; font-size: 30px; display: block; }
.hint { font-size: 12px; color: #7c8a82; margin: 6px 4px 16px; }
.metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.metric { background: #f1f0ea; border: 1px solid #e6e6de; border-radius: 16px; padding: 14px 16px; }
.metric .lbl { display: flex; justify-content: space-between; font-size: 13px; color: #5a6a62; }
.metric .lbl i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-top: 4px; }
.metric .val { font-size: 34px; font-weight: 400; margin: 10px 0; color: #253b32; }
.bar { height: 5px; border-radius: 3px; background: #dcdcd3; } .bar i { display: block; height: 5px; border-radius: 3px; }
.probs { border-top: 1px solid #e6e6de; margin-top: 16px; padding: 14px 6px 4px; }
.probs .head { display: flex; justify-content: space-between; font-size: 14px; font-weight: 600; margin-bottom: 8px; }
.probs .head small { font-weight: 500; font-size: 10px; letter-spacing: .1em; color: #8b968f; }
.prow { display: grid; grid-template-columns: 80px 1fr 40px; align-items: center; gap: 12px; font-size: 12px; margin: 9px 0; color: #4a5a52; }
.prow .bar { height: 6px; } .prow span:last-child { text-align: right; }
.empty { border: 2px dashed #cfd3cc; border-radius: 22px; padding: 60px 20px; text-align: center; color: #7c8a82; }
.foot { text-align: center; font-size: 11px; color: #8b968f; margin: 22px 0 6px; }

/* ---------- tabs and tables ---------- */
button[role="tab"] p { font-weight: 600; font-size: 14px; }
.lb { width: 100%; border-collapse: collapse; font-size: 13px; background: #fbfbf7; border-radius: 14px; overflow: hidden; }
.lb th { text-align: left; font-size: 10px; letter-spacing: .08em; color: #7c8a82; padding: 10px 12px; background: #f1f0ea; font-weight: 600; }
.lb td { padding: 10px 12px; border-top: 1px solid #ecece4; }
.lb tr.best td { background: #e8f3ec; }
.lb .mini { height: 5px; border-radius: 3px; background: #dcdcd3; margin-top: 4px; width: 120px; } .lb .mini i { display: block; height: 5px; border-radius: 3px; background: #253b32; }
.lb-note { font-size: 11px; color: #7c8a82; margin: 8px 2px 16px; }
.pill { display: inline-block; padding: 2px 9px; border-radius: 10px; font-size: 11px; font-weight: 600; background: #e8e8e1; color: #253b32; }
.pill.ok { background: #e1f1e7; color: #1d6b43; } .pill.no { background: #fbe1de; color: #b3322b; }
.onimg { margin-top: 16px; background: #fbfbf7; border: 1px solid #ecece4; border-radius: 18px; padding: 14px 16px; }
.onimg h4 { margin: 0 0 8px; font-size: 14px; }
.gal { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }
.gal figure { margin: 0; background: #fbfbf7; border: 1px solid #ecece4; border-radius: 16px; overflow: hidden; }
.gal img { width: 100%; display: block; } .gal figcaption { font-size: 11px; color: #7c8a82; padding: 8px 12px; }



/* ---------- all Streamlit buttons ---------- */
.stButton > button,
.stButton > button[kind],
.stButton > button[data-testid] {
    background: #253b32 !important;
    border: 1px solid #253b32 !important;
    color: #ffffff !important;
    border-radius: 10px !important;
}
.stButton > button p,
.stButton > button span,
.stButton > button div {
    color: #ffffff !important;
}
.stButton > button:hover,
.stButton > button:focus,
.stButton > button:active {
    background: #1e3029 !important;
    border-color: #1e3029 !important;
    color: #ffffff !important;
}
.stButton > button:hover p,
.stButton > button:hover span,
.stButton > button:focus p,
.stButton > button:focus span,
.stButton > button:active p,
.stButton > button:active span {
    color: #ffffff !important;
}

/* ---------- main-area labels (fix invisible text) ---------- */
label, .stSelectbox label, [data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label, .stRadio label, .stFileUploader label {
    color: #253b32 !important;
}

/* ---------- main-area selectbox (clean white, dark green arrow) ---------- */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #cfd3cc !important;
    border-radius: 12px !important;
    color: #253b32 !important;
}
[data-testid="stSelectbox"] [role="combobox"],
[data-testid="stSelectbox"] [role="group"],
[data-testid="stSelectbox"] .react-aria-ComboBox {
    background: #ffffff !important;
    border: 0 !important;
    border-radius: 12px !important;
    color: #253b32 !important;
    box-shadow: none !important;
}
[data-testid="stSelectbox"] [role="combobox"] *,
[data-testid="stSelectbox"] [role="combobox"] span,
[data-testid="stSelectbox"] [role="combobox"] input {
    background: transparent !important;
    color: #253b32 !important;
    -webkit-text-fill-color: #253b32 !important;
}
/* The arrow button container that was black */
[data-testid="stSelectbox"] button,
[data-testid="stSelectbox"] [data-baseweb="select"] button {
    background: #ffffff !important;
    border: 0 !important;
    color: #253b32 !important;
}
[data-testid="stSelectbox"] svg,
[data-testid="stSelectbox"] button svg {
    fill: #253b32 !important;
    color: #253b32 !important;
}





/* Put label + selectbox on one line */
div[data-testid="stSelectbox"] {
    display: flex;
    align-items: center;
    gap: 12px;
}
div[data-testid="stSelectbox"] > label {
    margin-bottom: 0 !important;
    flex: 0 0 auto;
    white-space: nowrap;
}
div[data-testid="stSelectbox"] > div {
    flex: 1 1 auto;
}


</style>
"""


def flame(size=22):
    return FLAME.format(s=size)


def header_html(status):
    return (f'<div class="hdr"><div class="logo">{flame(26)}</div><div>'
            f'<div class="ttl">Wildfire smoke &amp; fire detector</div>'
            f'<div class="sub"></div></div>'
            f'<div class="status"><span class="dot"></span>{html.escape(status)}</div></div>')


def step_html(num, title, subtitle, light=False):
    return (f'<div class="step{" light" if light else ""}"><div class="num">{num}</div>'
            f'<div><b>{html.escape(title)}</b><small>{html.escape(subtitle)}</small></div></div>')


def analysis_header_html(ms, text=None):
    if text:
        chip = f'<span class="chip">{html.escape(text)}</span>'
    else:
        chip = f'<span class="chip">INFERENCE TIME &middot; {ms:.0f} MS</span>' if ms is not None else ""
    return f'<div class="row-between">{step_html("02", "Live analysis", "Classification and confidence", light=True)}{chip}</div>'


def sidebar_head_html():
    return (
        '<div class="side-title">Detection<br>setup</div>')


def _fmt(v):
    return "n/a" if v is None else f"{float(v):.3f}"


def scores_html(metrics, class_names):
    if not metrics:
        return ('<div class="score-card"><h4>Scores of this model</h4>'
                '<div class="sub">No saved scores for this model yet.</div></div>')
    rec = metrics.get("test_recall", {})
    rows = ""
    for i, n in enumerate(class_names):
        v = float(rec.get(n, 0.0))
        rows += (f'<div class="rec-row"><span>{html.escape(n.capitalize())}</span><b>{v:.0%}</b></div>'
                 f'<div class="rec-bar"><i style="width:{v*100:.0f}%;background:{CLASS_COLORS[i]}"></i></div>')
    return ('<div class="score-card"><h4>Scores of this model</h4>'
            '<div class="sub">D-Fire split v1 &middot; per-class recall on test</div>'
            '<div class="score-pair">'
            f'<div><small>VAL MACRO-F1</small><b>{_fmt(metrics.get("val_macro_f1"))}</b></div>'
            f'<div><small>TEST MACRO-F1</small><b>{_fmt(metrics.get("test_macro_f1"))}</b></div>'
            f'</div>{rows}</div>')


def status_html(device):
    return (f'<div class="side-status"><span class="dot"></span><div><b>System operational</b>'
            f'<small>{html.escape(device)}</small></div></div>')


def to_data_uri(img, max_side=900):
    """Returns (data URI, height/width in percent)."""
    im = img.convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return uri, 100.0 * im.height / im.width


def image_card_html(img, tag, truth=None, correct=None):
    uri, ratio = to_data_uri(img)
    out = (f'<div class="img-card" style="padding-top:{ratio:.2f}%;background-image:url({uri})">'
           f'<div class="frame"></div><div class="tag">{html.escape(tag)}</div></div>')
    if truth is not None:
        mark = ('<span class="ok">&#10003; correct</span>' if correct
                else '<span class="bad">&#10007; wrong</span>')
        out += f'<div class="truth">Ground truth: <b>{html.escape(truth)}</b> &nbsp;|&nbsp; {mark}</div>'
    return out


def result_card_html(probs, class_names, thr_fire, thr_smoke):
    p_fire, p_smoke = float(probs[2] + probs[3]), float(probs[1] + probs[3])
    pred = class_names[int(probs.argmax())]
    if p_fire >= thr_fire:
        kind, title, sub = "fire", "FIRE ALERT", f"P(fire) = {p_fire:.0%}"
    elif p_smoke >= thr_smoke:
        kind, title, sub = "smoke", "SMOKE DETECTED", f"P(smoke) = {p_smoke:.0%}"
    else:
        kind, title, sub = "safe", "NO FIRE OR SMOKE", f"P(fire) = {p_fire:.0%}, P(smoke) = {p_smoke:.0%}"
    rows = "".join(
        f'<div class="prow"><span>{html.escape(n.capitalize())}</span>'
        f'<div class="bar"><i style="width:{float(p)*100:.0f}%;background:{CLASS_COLORS[i]}"></i></div>'
        f'<span>{float(p):.0%}</span></div>' for i, (n, p) in enumerate(zip(class_names, probs)))
    return (
        '<div class="res-card">'
        f'<div class="alert {kind}"><div class="ic">{flame(24)}</div><div><b>{title}</b><small>{sub}</small></div>'
        '<span class="live">LIVE RESULT</span></div>'
        '<div class="eyebrow">PRIMARY CLASSIFICATION</div>'
        f'<div class="pred">Predicted class:<b>{html.escape(pred)}</b></div>'
        '<div class="hint">Decision taken from four mutually exclusive class scores.</div>'
        '<div class="metrics">'
        f'<div class="metric"><div class="lbl">P(fire)<i style="background:{RED}"></i></div>'
        f'<div class="val">{p_fire:.0%}</div><div class="bar"><i style="width:{p_fire*100:.0f}%;background:{RED}"></i></div></div>'
        f'<div class="metric"><div class="lbl">P(smoke)<i style="background:{AMBER}"></i></div>'
        f'<div class="val">{p_smoke:.0%}</div><div class="bar"><i style="width:{p_smoke*100:.0f}%;background:{AMBER}"></i></div></div>'
        '</div>'
        f'<div class="probs"><div class="head">Class probabilities<small>SOFTMAX OUTPUT</small></div>{rows}</div></div>')


def empty_html(message):
    return f'<div class="empty">{flame(34)}<div style="margin-top:10px">{html.escape(message)}</div></div>'


def leaderboard_html(rows):
    if not rows:
        return empty_html("No *_preds.csv files found yet (written by save_predictions).")
    best = rows[0]["model"]
    body = ""
    for r in rows:
        lf = "n/a" if r["f1_leak_free"] is None else f"{r['f1_leak_free']:.3f}"
        body += (f'<tr class="{"best" if r["model"] == best else ""}"><td><b>{html.escape(r["model"])}</b></td>'
                 f'<td>{r["macro_f1"]:.3f}<div class="mini"><i style="width:{r["macro_f1"]*100:.0f}%"></i></div></td>'
                 f'<td>{r["acc"]:.3f}</td><td>{r["recall"][1]:.0%}</td><td>{r["recall"][2]:.0%}</td>'
                 f'<td>{lf}</td><td>{r["n"]:,}</td></tr>')
    return ('<table class="lb"><tr><th>MODEL</th><th>TEST MACRO-F1</th><th>TEST ACCURACY</th>'
            '<th>SMOKE RECALL</th><th>FIRE-ONLY RECALL</th><th>LEAK-FREE MACRO-F1</th><th>ROWS</th></tr>'
            f'{body}</table><div class="lb-note">Computed here from each model\'s *_preds.csv on the test rows. '
            'Best macro-F1 is highlighted. Accuracy alone is misleading with 8:1 class imbalance. '
            'A model far below chance (about 0.25) usually has its class columns in the wrong order: run python demo/check_connections.py.</div>')


def models_on_image_html(rows, class_names):
    """rows: list of dict(name, probs, truth_idx or None)."""
    if not rows:
        return ""
    body = ""
    for r in rows:
        p = r["probs"]
        pred = int(p.argmax())
        mark = ""
        if r.get("truth_idx") is not None:
            mark = ' <span class="pill ok">correct</span>' if pred == r[
                "truth_idx"] else ' <span class="pill no">wrong</span>'
        body += (f'<tr><td>{html.escape(r["name"])}</td><td><span class="pill">{html.escape(class_names[pred])}</span>{mark}</td>'
                 f'<td>{float(p[2] + p[3]):.0%}</td><td>{float(p[1] + p[3]):.0%}</td></tr>')
    return ('<div class="onimg"><h4>What every stored model said about this image</h4>'
            '<table class="lb"><tr><th>MODEL</th><th>PREDICTED CLASS</th><th>P(FIRE)</th><th>P(SMOKE)</th></tr>'
            f'{body}</table></div>')


def gallery_html(paths):
    if not paths:
        return empty_html("No figures found in the evaluation results folder yet.")
    items = ""
    for p in paths:
        try:
            uri, _ = to_data_uri(Image.open(p), max_side=1100)
        except Exception:
            continue
        items += f'<figure><img src="{uri}"><figcaption>{html.escape(p.name)}</figcaption></figure>'
    return f'<div class="gal">{items}</div>'
