# /home/prashant/Desktop/DL/DLP/build_index.py
import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms as T
import timm
from urllib.parse import unquote

# --------- CONFIG (switch A/B here) ----------
BASE = Path("/home/prashant/Desktop/DL/DLP/TinyViT")
DATA_ROOT = BASE / "data" / "dataset_A"
MODEL_DIR = BASE / "models_A"
OUT_DIR   = BASE / "gallery_A"
MODEL_FILE = "tinyvit_dataset.pth"
META_FILE  = "meta.json"
TFIDF_FILE = "tfidf.pkl"
IMSIZE = 96

OUT_DIR.mkdir(parents=True, exist_ok=True)

# --------- LOAD MODEL / META ----------
meta = json.loads((MODEL_DIR / META_FILE).read_text())
emb_dim = meta["emb_dim"]; MODEL_NAME = meta.get("model_name", "tiny_vit_5m_224")

ckpt = torch.load(MODEL_DIR / MODEL_FILE, map_location="cpu")
tfidf = pickle.load(open(MODEL_DIR / TFIDF_FILE, "rb"))

backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
feat_dim = backbone.num_features
img_proj = nn.Sequential(nn.Linear(feat_dim,256), nn.ReLU(), nn.Linear(256, emb_dim))
backbone.load_state_dict(ckpt["backbone"]); img_proj.load_state_dict(ckpt["img_proj"])
backbone.eval(); img_proj.eval()

# --------- READ / CLEAN LABELS ----------
labels_path = DATA_ROOT / "labels_resolved.csv"
if not labels_path.exists():
    labels_path = DATA_ROOT / "labels.csv"
df = pd.read_csv(labels_path); df.columns = [c.strip() for c in df.columns]

def clean_str(s: str) -> str:
    if pd.isna(s): return ""
    s = str(s).strip().strip('"').strip("'").replace("\\","/").replace("//","/")
    while "images/images" in s: s = s.replace("images/images","images")
    try: s = unquote(s)
    except: pass
    return s

df["image_path"] = df["image_path"].astype(str).map(clean_str)

# --------- Resolve to existing files (simple) ----------
def rel_or_images(p: str) -> Path:
    p = clean_str(p)
    cand = (DATA_ROOT / p)
    if cand.is_file(): return cand
    cand2 = (DATA_ROOT / "images" / Path(p).name)
    return cand2

paths = []
for p in df["image_path"].tolist():
    rp = rel_or_images(p)
    if rp.is_file():
        try:
            paths.append(str(rp.relative_to(DATA_ROOT)))
        except Exception:
            paths.append("images/"+rp.name)

print(f"[info] Total to embed: {len(paths)}")

# --------- Embed all images ----------
tf = T.Compose([T.Resize((IMSIZE, IMSIZE)), T.ToTensor()])

def embed_one(rel_path: str):
    im = Image.open(DATA_ROOT / rel_path).convert("RGB")
    x = tf(im).unsqueeze(0)
    with torch.no_grad():
        f = backbone(x)
        z = F.normalize(img_proj(f), p=2, dim=1).squeeze(0).numpy()
    return z

embs, kept = [], []
for i, p in enumerate(paths):
    try:
        embs.append(embed_one(p)); kept.append(p)
    except Exception as e:
        print(f"[skip] {p}: {e}")
    if (i+1) % 100 == 0:
        print(f"Embedded {i+1}/{len(paths)}")

embs = np.stack(embs, axis=0)
np.save(OUT_DIR/"img_embeds.npy", embs)
np.save(OUT_DIR/"img_paths.npy", np.array(kept, dtype=object))
print("[done] Saved gallery embeds at", OUT_DIR)

