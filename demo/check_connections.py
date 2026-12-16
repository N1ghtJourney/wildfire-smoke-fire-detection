"""demo/check_connections.py - shows what the demo found of the team's work, and what is missing or inconsistent.
Run from the project root:  python demo/check_connections.py"""
import sys
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np

from demo import connect

OK, WARN, BAD = "[ OK ]", "[WARN]", "[MISS]"
cfg = connect.load_cfg()
problems = 0


def line(tag, msg):
    global problems
    problems += tag == BAD
    print(f"{tag} {msg}")


print("=== core files (data person) ===")
for p, why in [("utils/io.py", "load_split / save_predictions"), ("data/split/split_v1.csv", "the split (or the file in config split_file)"),
               ("data/processed/emb_resnet18.npy", "only needed to build the quick model")]:
    line(OK if Path(p).exists() else (WARN if "quick" in why else BAD), f"{p}  ({why})")

try:
    from utils.io import load_split
    test = load_split("test")
    line(OK, f"split loaded: {len(test)} test rows")
    img_ok = Path(test["filepath"].iloc[0]).exists()
    line(OK if img_ok else WARN, "D-Fire images found at the paths in the split" if img_ok
         else "D-Fire images NOT found (only the 'Random test image' mode needs them): put them in data/raw/dfire/")
except Exception as e:
    test = None
    line(BAD, f"cannot load the split: {e}")

print("\n=== live models ===")
line(OK if Path("demo/models/logreg_resnet18.joblib").exists() else WARN,
     "quick model demo/models/logreg_resnet18.joblib (python demo/train_quick_model.py)")
ckpts = connect.discover_checkpoints(cfg)
if not ckpts:
    line(WARN, f"no best*.pth in {cfg['checkpoints_dir']} (fine-tuned model not available yet)")
for c in ckpts:
    try:
        import torch
        from demo.inference import detect_arch
        ck = torch.load(c, map_location="cpu", weights_only=True)
        st = ck
        if isinstance(ck, dict):
            for k in ("model_state_dict", "state_dict", "model"):
                if isinstance(ck.get(k), dict):
                    st = ck[k]
                    break
        arch, head = detect_arch({k: v.shape for k, v in st.items()})
        line(OK, f"{c}  ->  {arch}, head '{head}', 4 outputs")
        if isinstance(ck, dict):
            print("        keys in the file:", [k for k in ck if not hasattr(ck[k], "shape")][:8])
    except Exception as e:
        line(BAD, f"{c}: {e}")
for e in cfg.get("custom_backends") or []:
    try:
        connect.load_callable(e["callable"])
        line(OK, f"custom backend '{e['name']}' -> {e['callable']}")
    except Exception as ex:
        line(BAD, f"custom backend '{e['name']}': {ex}")

print("\n=== stored predictions (*_preds.csv from save_predictions) ===")
preds = connect.discover_preds(cfg)
if not preds:
    line(WARN, f"no valid *_preds.csv in {cfg['preds_dirs']}")
PERMS = {"as is": [0, 1, 2, 3], "teammate order (fire, smoke, both, neither), names swapped": [3, 0, 1, 2],
         "teammate order, names correct": [3, 1, 0, 2]}
for name, d in preds.items():
    df = d["test"]
    P = df[["p0", "p1", "p2", "p3"]].to_numpy()
    msgs = [f"{len(df)} rows", "val file found" if d["val"] is not None else "no _val file"]
    if not np.allclose(P.sum(1), 1, atol=1e-2):
        msgs.append("probabilities do not sum to 1")
    tag = OK
    if test is not None:
        m = test.set_index(test["image_id"].astype(str))
        common = df.index.intersection(m.index)
        if len(common) < len(df):
            msgs.append(f"{len(df) - len(common)} ids are NOT in the current test split (another split version?)")
            tag = WARN
        agree = float((df.loc[common, "label"].to_numpy() == m.loc[common, "label"].to_numpy()).mean()) if len(common) else 0.0
        msgs.append(f"labels agree with the split: {agree:.1%}")
        if agree < 0.99:
            tag = BAD
        # does the probability order match the labels? try the known permutations
        y = df["label"].to_numpy()
        accs = {k: float((P[:, v].argmax(1) == y).mean()) for k, v in PERMS.items()}
        best = max(accs, key=accs.get)
        if best != "as is" and accs[best] > accs["as is"] + 0.05:
            msgs.append(f"columns look like the '{best}' (accuracy {accs[best]:.2f} vs {accs['as is']:.2f}): "
                        f"convert with probs[:, {PERMS[best]}]")
            tag = WARN if tag == OK else tag
    line(tag, f"{name}: " + "; ".join(msgs))

print("\n=== evaluation figures ===")
figs = connect.discover_figures(cfg)
line(OK if figs else WARN, f"{len(figs)} figure(s) in {cfg['figures_dir']}" + (f": {', '.join(f.name for f in figs[:5])}" if figs else ""))

print("\n" + ("Everything required was found." if problems == 0 else f"{problems} required item(s) missing, see [MISS] above."))
