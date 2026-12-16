# Demo interface (Streamlit, styled after the Figma mockup)

Three tabs:
1. **Live analysis**: upload an image or draw a random test image, get the class, P(fire), P(smoke), an alert, and (for test
   images) what every stored model said about the same image.
2. **All models**: leaderboard computed from every `<name>_preds.csv` (macro-F1, accuracy, smoke / fire-only recall,
   leak-free macro-F1).
3. **Evaluation figures**: every PNG found in `evaluation/results/`.

## How the team's work is connected (no file names needed, formats only)
| Source | What the demo looks for | Used for |
|---|---|---|
| Baseline / ensembles | `baseline/results/<name>_preds.csv` (+ `<name>_val_preds.csv`) written with `utils.io.save_predictions` | "stored" models: dropdown, leaderboard, per-image table |
| Representation / SSL | `representation/results/*_preds.csv` and `representation/checkpoints/best*.pth` (torchvision ResNet, 4-output head) | stored model **and** live model on uploads |
| Evaluation | PNG files in `evaluation/results/` | figures tab |
| Data | `utils/io.py`, `data/split/<split_file>`, D-Fire images, `data/processed/emb_resnet18.npy` | split, test images, quick model |

Files ending in `_quick` are ignored. Anything can be overridden in `demo/connect.yaml`.
A teammate's own code can be plugged in as a *custom backend* (`module:function`, takes a PIL image, returns 4 probabilities).

## Run (from the project root)
    pip install -r demo/requirements-demo.txt
    python demo/train_quick_model.py        # frozen ResNet18 + logistic regression, takes seconds
    python demo/check_connections.py        # shows what was found / what is missing or inconsistent
    streamlit run demo/app.py               # http://localhost:8501

Or: `python demo/run_pipeline.py --launch`. The theme file `.streamlit/config.toml` must stay in the folder where you run `streamlit`.

## Class order (the most common bug)
The demo expects probabilities in the order **0 none, 1 smoke, 2 fire only, 3 fire + smoke** (columns `p_none, p_smoke, p_fire, p_both`).
A model trained with another label order shows far below-chance scores. `check_connections.py` tests the known orders and prints the
fix (`probs[:, [..]]`); for a checkpoint put the same list in `class_permutation` in `demo/connect.yaml`.

## Files
| File | Role |
|---|---|
| `app.py` | the page (sidebar, three tabs) |
| `ui.py` | CSS and HTML blocks |
| `connect.py` / `connect.yaml` | finds and reads the team's outputs / optional overrides |
| `inference.py` | live backends: quick model, ResNet checkpoints (resnet18/34/50, head `fc` or `fc.1`), custom hooks |
| `train_quick_model.py` | builds the quick model, writes `demo/models/metrics.json` |
| `check_connections.py` | wiring report |
| `run_pipeline.py` | data check, class table, quick model, wiring report, optional launch |

## Limits
Research prototype; not a safety system. Stored-prediction models cannot analyse uploads. Only torchvision ResNets are loaded
automatically; other architectures need a custom backend. The styling targets Streamlit's internal DOM and may need small fixes after
a major Streamlit upgrade. The Figma dark-mode toggle is not implemented.
