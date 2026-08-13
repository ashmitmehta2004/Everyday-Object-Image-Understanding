# /home/prashant/Desktop/DL/DLP/tools/eval_all.py

import os, json, pickle, math
from pathlib import Path
from collections import defaultdict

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

# ============ TOGGLE DATASET ============
USE = "A"  # "A" for datasetA, "B" for dataset_B

if USE == "A":
    DATA_ROOT = Path("/home/prashant/Desktop/DL/DLP/MobileViT/data/dataset_A")
    MODEL_DIR = Path("/home/prashant/Desktop/DL/DLP/MobileViT/models_A")
    MODEL_FILE = "mobilevit_dataset.pth"
    OUT = Path("/home/prashant/Desktop/DL/DLP/MobileViT/analysis_A")
else:
    DATA_ROOT = Path("/home/prashant/Desktop/DL/DLP/MobileViT/data/dataset_B")
    MODEL_DIR = Path("/home/prashant/Desktop/DL/DLP/MobileViT/models_B")
    MODEL_FILE = "mobilevit_dataset.pth"
    OUT = Path("/home/prashant/Desktop/DL/DLP/MobileViT/analysis_B")

OUT.mkdir(parents=True, exist_ok=True)

# ============ UTILS ============
IMSIZE = 96
tf = T.Compose([T.Resize((IMSIZE, IMSIZE)), T.ToTensor()])

def load_labels_csv(root: Path) -> pd.DataFrame:
    """Load labels_resolved.csv if present, else labels.csv. Normalize image_path."""
    p1 = root / "labels_resolved.csv"
    p2 = root / "labels.csv"
    if p1.exists():
        df = pd.read_csv(p1)
    elif p2.exists():
        df = pd.read_csv(p2)
    else:
        raise FileNotFoundError(f"No labels_resolved.csv or labels.csv in {root}")

    df.columns = [c.strip() for c in df.columns]
    # normalize paths
    df["image_path"] = df["image_path"].astype(str).str.strip().str.replace("\\", "/", regex=False)
    # collapse duplicate images/
    while True:
        newp = df["image_path"].str.replace("images/images", "images", regex=False)
        if (newp == df["image_path"]).all():
            break
        df["image_path"] = newp
    return df

def pil_loader(root: Path, rel: str) -> Image.Image:
    return Image.open(root / rel).convert("RGB")

def embed_images(backbone, img_proj, rel_paths, root):
    vecs = []
    for rel in rel_paths:
        im = pil_loader(root, rel)
        x = tf(im).unsqueeze(0)
        with torch.no_grad():
            f = backbone(x)
            z = F.normalize(img_proj(f), p=2, dim=1).squeeze(0).cpu().numpy()
        vecs.append(z)
    return np.stack(vecs, 0)

def features_images(backbone, rel_paths, root):
    vecs = []
    for rel in rel_paths:
        im = pil_loader(root, rel)
        x = tf(im).unsqueeze(0)
        with torch.no_grad():
            f = backbone(x).squeeze(0).cpu().numpy()
        vecs.append(f)
    return np.stack(vecs, 0)
    
    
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
    # guard tiny val sets
    if len(y) < 5:
        return
    perpl = min(30, max(5, len(y)//20))
    tsne = TSNE(n_components=2, init="pca", learning_rate="auto",
                perplexity=perpl, random_state=42)
    xy = tsne.fit_transform(feats)
    plt.figure(figsize=(7.5,6))
    for ci, name in enumerate(labels):
        mask = (y == ci)
        if mask.sum() == 0: continue
        plt.scatter(xy[mask,0], xy[mask,1], s=10, alpha=0.7, label=name)
    plt.legend(loc="best", fontsize=7, ncol=2)
    plt.title("t-SNE of Validation Features")
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()

# ============ LOAD MODEL / META ============
meta = json.loads((MODEL_DIR/"meta.json").read_text())
class_names = meta["class_names"]
attr_heads = meta["attr_heads"]
emb_dim = meta["emb_dim"]

ckpt = torch.load(MODEL_DIR / MODEL_FILE, map_location="cpu")
tfidf = pickle.load(open(MODEL_DIR/"tfidf.pkl","rb"))

text_proj = nn.Sequential(
    nn.Linear(len(tfidf.vocabulary_), 256), nn.ReLU(),
    nn.Linear(256, emb_dim)
)
text_proj.load_state_dict(torch.load(MODEL_DIR/"text_proj.pth", map_location="cpu"))

backbone = timm.create_model("mobilevit_s", pretrained=False, num_classes=0)
feat_dim = backbone.num_features
clf_head = nn.Linear(feat_dim, len(class_names))
img_proj = nn.Sequential(nn.Linear(feat_dim,256), nn.ReLU(), nn.Linear(256, emb_dim))

backbone.load_state_dict(ckpt["backbone"])
clf_head.load_state_dict(ckpt["clf_head"])
img_proj.load_state_dict(ckpt["img_proj"])

backbone.eval(); clf_head.eval(); img_proj.eval(); text_proj.eval()

# ============ LOAD VAL DATA ============
df = load_labels_csv(DATA_ROOT)
df = df[df["split"]=="val"].reset_index(drop=True)
assert len(df) > 0, f"Validation split is empty under {DATA_ROOT}. Check your labels."

paths_val = df["image_path"].tolist()
caps_val = df["caption"].fillna("").astype(str).tolist()

# Map y_true indices using class_names order
y_true_idx = pd.Categorical(df["class_label"], categories=class_names).codes

# ============ CLASSIFICATION METRICS ============
y_true, y_pred = [], []
feats_for_tsne = []

for rel in paths_val:
    im = pil_loader(DATA_ROOT, rel)
    x = tf(im).unsqueeze(0)
    with torch.no_grad():
        f = backbone(x)               # (1, F)
        logits = clf_head(f)          # (1, C)
        pred = logits.argmax(1).item()
        feats_for_tsne.append(f.squeeze(0).cpu().numpy())
    y_pred.append(pred)

y_true = y_true_idx.astype(int)
y_pred = np.array(y_pred, dtype=int)
feats_for_tsne = np.stack(feats_for_tsne, 0)

report = classification_report(y_true, y_pred, target_names=class_names,
                               output_dict=True, zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
pd.DataFrame(report).to_csv(OUT/"cls_report.csv")
confusion_plot(cm, class_names, OUT/"confusion_matrix.png")
tsne_plot(feats_for_tsne, y_true, class_names, OUT/"tsne_val.png")

# Misclassifications (up to 20)
wrong_idx = np.where(y_true != y_pred)[0].tolist()
err_examples = []
for i in wrong_idx[:20]:
    err_examples.append({
        "path": paths_val[i],
        "true": class_names[y_true[i]],
        "pred": class_names[y_pred[i]]
    })
json.dump(err_examples, open(OUT/"misclassified_examples.json","w"), indent=2)

# ============ RETRIEVAL METRICS ============
with torch.no_grad():
    img_embs = embed_images(backbone, img_proj, paths_val, DATA_ROOT)   # (N, D)
    img_embs = img_embs / np.linalg.norm(img_embs, axis=1, keepdims=True).clip(1e-9)

# Text -> Image Recall@K (gt = same index)
X = tfidf.transform(caps_val).astype(np.float32)
with torch.no_grad():
    txt_embs = F.normalize(text_proj(torch.from_numpy(X.toarray())), p=2, dim=1).cpu().numpy()  # (N, D)
sims_t2i = txt_embs @ img_embs.T
order_t2i = np.argsort(-sims_t2i, axis=1)
M = sims_t2i.shape[0]
r_text = {}
for K in (1,5,10):
    hits = sum(1 for i in range(M) if i in order_t2i[i,:K])
    r_text[f"R@{K}"] = hits / max(1,M)
json.dump(r_text, open(OUT/"retrieval_text2img.json","w"), indent=2)

# Image -> Image Recall@K (gt = any image of same class; exclude self)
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
json.dump(r_img, open(OUT/"retrieval_img2img.json","w"), indent=2)

# Best/Worst text->image examples by sim@1
diag_sim = (txt_embs * img_embs).sum(1)  # sim with own gt index
best_idx = np.argsort(-diag_sim)[:5].tolist()
worst_idx = np.argsort(diag_sim)[:5].tolist()
json.dump({
    "best": [{"path": paths_val[i], "caption": caps_val[i], "sim": float(diag_sim[i])} for i in best_idx],
    "worst": [{"path": paths_val[i], "caption": caps_val[i], "sim": float(diag_sim[i])} for i in worst_idx]
}, open(OUT/"retrieval_text_examples.json","w"), indent=2)

# ============ SUMMARY ============
summary = {
    "dataset_root": str(DATA_ROOT),
    "num_val": int(len(paths_val)),
    "accuracy": float(report.get("accuracy", 0.0)),
    "macro_f1": float(report["macro avg"]["f1-score"]),
    "weighted_f1": float(report["weighted avg"]["f1-score"]),
    "retrieval_text2img": r_text,
    "retrieval_img2img": r_img
}
json.dump(summary, open(OUT/"summary.json","w"), indent=2)
print(json.dumps(summary, indent=2))
print(f"[OK] Wrote outputs to: {OUT}")

