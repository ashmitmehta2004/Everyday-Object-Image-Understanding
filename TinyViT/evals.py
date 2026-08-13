"""
Evaluation script for TinyViT model trained in train.py
Performs:
  - Classification metrics (accuracy, F1, confusion matrix)
  - Image–image retrieval (R@1/5/10)
  - Text–image retrieval (R@1/5/10)
  - t-SNE visualization
  - Misclassified sample logging
"""

import os, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import timm

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# ===================== CONFIG =====================
USE = "B"   # "A" for dataset_A, "B" for dataset_B

if USE == "A":
    BASE = Path("/home/prashant/Desktop/DL/DLP/TinyViT")
    DATA_ROOT = BASE / "data" / "dataset_A"
    MODEL_DIR = BASE / "models_A"
    OUT = BASE / "analysis_A"
else:
    BASE = Path("/home/prashant/Desktop/DL/DLP/TinyViT")
    DATA_ROOT = BASE / "data" / "dataset_B"
    MODEL_DIR = BASE / "models_B"
    OUT = BASE / "analysis_B"

MODEL_FILE = "tinyvit_dataset.pth"
OUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMSIZE = 96

# ===================== TRANSFORMS =====================
tf = T.Compose([T.Resize((IMSIZE, IMSIZE)), T.ToTensor()])

# ===================== UTILS =====================
def load_labels_csv(root: Path) -> pd.DataFrame:
    p1, p2 = root / "labels_resolved.csv", root / "labels.csv"
    if p1.exists():
        df = pd.read_csv(p1)
    elif p2.exists():
        df = pd.read_csv(p2)
    else:
        raise FileNotFoundError(f"No labels file found in {root}")
    df.columns = [c.strip() for c in df.columns]
    df["image_path"] = df["image_path"].astype(str).str.replace("\\", "/", regex=False)
    while True:
        newp = df["image_path"].str.replace("images/images", "images", regex=False)
        if (newp == df["image_path"]).all():
            break
        df["image_path"] = newp
    return df

def pil_loader(root: Path, rel: str):
    return Image.open(root / rel).convert("RGB")

def confusion_plot(cm, labels, out_png):
    import numpy as np
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    # use a light colormap so text is visible
    im = plt.imshow(cm, interpolation='nearest', cmap='YlGnBu')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    # set tick labels
    plt.xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    plt.yticks(range(len(labels)), labels, fontsize=8)

    # show the value in each cell
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, f"{cm[i, j]}",
                ha="center", va="center",
                color="black" if cm[i, j] < thresh else "white",
                fontsize=7, fontweight="bold"
            )

    # colorbar and layout
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
()

def tsne_plot(feats, y, labels, out_png):
    if len(y) < 5: return
    perpl = min(30, max(5, len(y)//20))
    tsne = TSNE(n_components=2, init="pca", learning_rate="auto",
                perplexity=perpl, random_state=42)
    xy = tsne.fit_transform(feats)
    plt.figure(figsize=(7,6))
    for ci, name in enumerate(labels):
        mask = (y == ci)
        if mask.sum() == 0: continue
        plt.scatter(xy[mask,0], xy[mask,1], s=10, alpha=0.7, label=name)
    plt.legend(loc="best", fontsize=7, ncol=2)
    plt.title("t-SNE of Validation Features")
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()

# ===================== LOAD META =====================
meta = json.loads((MODEL_DIR / "meta.json").read_text())
class_names = meta["class_names"]
attr_heads = meta["attr_heads"]
MODEL_NAME = meta["model_name"]
EMB_DIM = meta["emb_dim"]

# ===================== LOAD MODEL =====================
ckpt = torch.load(MODEL_DIR / MODEL_FILE, map_location="cpu")
tfidf = pickle.load(open(MODEL_DIR / "tfidf.pkl", "rb"))

# Detect EMB_DIM from checkpoint in case meta mismatch
if "img_proj" in ckpt and "2.weight" in ckpt["img_proj"]:
    detected_dim = ckpt["img_proj"]["2.weight"].shape[0]
    if detected_dim != EMB_DIM:
        print(f"[INFO] Overriding EMB_DIM from {EMB_DIM} → {detected_dim}")
        EMB_DIM = detected_dim

# Build components exactly as in train.py
backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
feat_dim = backbone.num_features
clf_head = nn.Linear(feat_dim, len(class_names))
attr_modules = nn.ModuleDict({k: nn.Linear(feat_dim, len(spec["values"])) for k, spec in attr_heads.items()})
img_proj = nn.Sequential(nn.Linear(feat_dim, 256), nn.ReLU(), nn.Linear(256, EMB_DIM))
text_proj = nn.Sequential(nn.Linear(len(tfidf.vocabulary_), 256), nn.ReLU(), nn.Linear(256, EMB_DIM))

# Load weights
backbone.load_state_dict(ckpt["backbone"], strict=False)
clf_head.load_state_dict(ckpt["clf_head"], strict=False)
attr_modules.load_state_dict(ckpt["attr_modules"], strict=False)
img_proj.load_state_dict(ckpt["img_proj"], strict=False)
text_proj.load_state_dict(torch.load(MODEL_DIR / "text_proj.pth", map_location="cpu"), strict=False)

backbone, clf_head, attr_modules, img_proj, text_proj = \
    backbone.to(device), clf_head.to(device), attr_modules.to(device), img_proj.to(device), text_proj.to(device)
for m in [backbone, clf_head, attr_modules, img_proj, text_proj]:
    m.eval()

# ===================== LOAD VAL DATA =====================
df = load_labels_csv(DATA_ROOT)
df = df[df["split"] == "val"].reset_index(drop=True)
paths_val = df["image_path"].tolist()
captions_val = df["caption"].fillna("").astype(str).tolist()
y_true = pd.Categorical(df["class_label"], categories=class_names).codes.astype(int)

# ===================== CLASSIFICATION =====================
feats, preds = [], []
with torch.no_grad():
    for rel in paths_val:
        x = tf(pil_loader(DATA_ROOT, rel)).unsqueeze(0).to(device)
        f = backbone(x)
        logits = clf_head(f)
        pred = logits.argmax(1).item()
        preds.append(pred)
        feats.append(f.squeeze(0).cpu().numpy())

feats = np.stack(feats)
y_pred = np.array(preds)

# ===================== CLASSIFICATION REPORT =====================
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

pd.DataFrame(report).to_csv(OUT / "cls_report.csv")
confusion_plot(cm, class_names, OUT / "confusion_matrix.png")
tsne_plot(feats, y_true, class_names, OUT / "tsne_val.png")

# ===================== MISCLASSIFIED EXAMPLES =====================
wrong_idx = np.where(y_true != y_pred)[0].tolist()
mis_examples = [{
    "path": paths_val[i],
    "true": class_names[y_true[i]],
    "pred": class_names[y_pred[i]]
} for i in wrong_idx[:20]]
json.dump(mis_examples, open(OUT / "misclassified_examples.json", "w"), indent=2)

# ===================== RETRIEVAL EVALUATION =====================
with torch.no_grad():
    img_embs = F.normalize(img_proj(torch.from_numpy(feats).to(device)), p=2, dim=1).cpu().numpy()

# --- Text → Image retrieval ---
caps_vec = tfidf.transform(captions_val).astype(np.float32)
with torch.no_grad():
    txt_embs = F.normalize(text_proj(torch.from_numpy(caps_vec.toarray()).to(device)), p=2, dim=1).cpu().numpy()

sims_t2i = txt_embs @ img_embs.T
order_t2i = np.argsort(-sims_t2i, axis=1)
M = sims_t2i.shape[0]
r_text = {}
for K in (1,5,10):
    hits = sum(1 for i in range(M) if i in order_t2i[i,:K])
    r_text[f"R@{K}"] = hits / max(1,M)

# --- Image → Image retrieval ---
sims_i2i = img_embs @ img_embs.T
np.fill_diagonal(sims_i2i, -1.0)
order_i2i = np.argsort(-sims_i2i, axis=1)
N = sims_i2i.shape[0]
r_img = {}
for K in (1,5,10):
    hits = 0
    for i in range(N):
        topk = order_i2i[i,:K]
        if any(y_true[j] == y_true[i] for j in topk):
            hits += 1
    r_img[f"R@{K}"] = hits / max(1,N)

json.dump(r_text, open(OUT / "retrieval_text2img.json", "w"), indent=2)
json.dump(r_img, open(OUT / "retrieval_img2img.json", "w"), indent=2)

# ===================== SUMMARY =====================
summary = {
    "dataset_root": str(DATA_ROOT),
    "num_val": int(len(paths_val)),
    "accuracy": float(report.get("accuracy", 0.0)),
    "macro_f1": float(report["macro avg"]["f1-score"]),
    "weighted_f1": float(report["weighted avg"]["f1-score"]),
    "retrieval_text2img": r_text,
    "retrieval_img2img": r_img
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(f"[OK] Wrote outputs to {OUT}")





