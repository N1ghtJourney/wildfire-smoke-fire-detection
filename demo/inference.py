"""demo/inference.py - live model backends.
Each backend has .predict(PIL.Image) -> 4 probabilities in the order [none, smoke, fire only, fire + smoke].
torch is imported lazily, so the stored-predictions part of the demo works without it."""
from pathlib import Path

import numpy as np

CLASS_NAMES = ["none", "smoke", "fire only", "fire + smoke"]
LOGREG_PATH = Path("demo/models/logreg_resnet18.joblib")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def _tf(size=224):
    from torchvision import transforms
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def detect_arch(shapes):
    """shapes: {parameter name: shape tuple} of a checkpoint. Returns (arch, head) or raises a clear error."""
    shapes = {(k[7:] if k.startswith("module.") else k): tuple(v) for k, v in shapes.items()}
    if "fc.weight" in shapes:
        head, (out, feat) = "linear", shapes["fc.weight"]
    elif "fc.1.weight" in shapes:
        head, (out, feat) = "dropout_linear", shapes["fc.1.weight"]
    else:
        raise ValueError("No ResNet head ('fc.weight' or 'fc.1.weight') in this checkpoint. "
                         "Only torchvision ResNets are supported; for another model add a custom backend "
                         "in demo/connect.yaml.")
    if out != 4:
        raise ValueError(f"The head has {out} outputs but the demo needs 4 (none, smoke, fire only, fire + smoke).")
    if feat == 2048:
        return "resnet50", head
    if feat == 512:
        return ("resnet34" if "layer1.2.conv1.weight" in shapes else "resnet18"), head
    raise ValueError(f"Unexpected feature size {feat} (expected 512 or 2048).")


class FrozenResNetLogReg:
    def __init__(self):
        import joblib
        import torch.nn as nn
        from torchvision import models
        self.net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.net.fc = nn.Identity()
        self.net.eval()
        self.clf = joblib.load(LOGREG_PATH)
        assert list(self.clf.classes_) == [0, 1, 2, 3]
        self.tf = _tf(224)

    def predict(self, img):
        import torch
        x = self.tf(img.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            e = self.net(x)[0].numpy()
        e = e / np.linalg.norm(e)          # same L2 normalisation as emb_resnet18.npy
        return self.clf.predict_proba(e[None])[0]


class FineTunedResNet:
    def __init__(self, ckpt_path, cfg):
        import torch
        import torch.nn as nn
        from torchvision import models
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = ckpt
        if isinstance(ckpt, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if isinstance(ckpt.get(key), dict):
                    state = ckpt[key]
                    break
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        arch, head = detect_arch({k: v.shape for k, v in state.items()})
        if cfg.get("arch", "auto") != "auto":
            arch = cfg["arch"]
        net = getattr(models, arch)(weights=None)
        feat = net.fc.in_features
        net.fc = nn.Linear(feat, 4) if head == "linear" else nn.Sequential(nn.Dropout(0.2), nn.Linear(feat, 4))
        net.load_state_dict(state)                      # fails loudly if the structure differs
        self.net = net.eval()
        self.tf = _tf(int(cfg.get("img_size", 224)))
        self.perm = cfg.get("class_permutation")

    def predict(self, img):
        import torch
        x = self.tf(img.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(self.net(x), dim=1)[0].numpy()
        return p[self.perm] if self.perm else p


class CustomBackend:
    def __init__(self, fn):
        self.fn = fn

    def predict(self, img):
        p = np.asarray(self.fn(img.convert("RGB")), dtype=float).ravel()
        assert p.shape == (4,), f"custom backend must return 4 probabilities, got {p.shape}"
        return p


def available_backends(cfg):
    """name -> {"factory": callable, "preds_name": str|None, "metrics_file": Path|None}"""
    from demo import connect
    out = {}
    if LOGREG_PATH.exists():
        out["Frozen ResNet18 + logistic regression"] = {
            "factory": FrozenResNetLogReg, "preds_name": None, "metrics_file": Path("demo/models/metrics.json")}
    ckpts = connect.discover_checkpoints(cfg)
    for c in ckpts:
        name = "Fine-tuned ResNet" if len(ckpts) == 1 else f"Fine-tuned: {c.stem}"
        out[name] = {"factory": (lambda c=c: FineTunedResNet(c, cfg)),
                     "preds_name": cfg.get("finetuned_preds_name") or None,
                     "metrics_file": Path("demo/models/metrics_finetuned.json")}
    for entry in cfg.get("custom_backends") or []:
        out[entry["name"]] = {"factory": (lambda e=entry: CustomBackend(connect.load_callable(e["callable"]))),
                              "preds_name": entry.get("preds_name"), "metrics_file": None}
    return out
