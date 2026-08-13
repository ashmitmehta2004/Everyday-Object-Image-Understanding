import os
import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch, torch.nn.functional as F
import torchvision.transforms as T
import timm
from urllib.parse import unquote

# =========================
# CONFIG (adjust names only if needed)
# =========================
BASE = Path("/home/prashant/Desktop/DL/DLP")
DATA_ROOT = BASE / "data" / "dataset_B"       # <— your dataset folder
MODEL_DIR = BASE / "models_B"                  # <— the model/checkpoints to use
OUT_DIR   = BASE / "gallery_B"
MODEL_FILE = "mobilevit_dataset.pth"          # change to A/B accordingly
META_FILE  = "meta.json"                       # saved by your train.py
TFIDF_FILE = "tfidf.pkl"                       # saved by your train.py

OUT_DIR.mkdir(exist_ok=True)

# =========================
# LOAD MODEL / META
# =========================
meta = json.loads((MODEL_DIR / META_FILE).read_text())
class_names = meta["class_names"]; emb_dim = meta["emb_dim"]; attr_heads = meta["attr_heads"]

checkpoint = torch.load(MODEL_DIR / MODEL_FILE, map_location="cpu")
tfidf = pickle.load(open(MODEL_DIR / TFIDF_FILE, "rb"))

backbone = timm.create_model("mobilevit_s", pretrained=False, num_classes=0)
feat_dim = backbone.num_features
img_proj = torch.nn.Sequential(
    torch.nn.Linear(feat_dim, 256), torch.nn.ReLU(),
    torch.nn.Linear(256, emb_dim)
)
backbone.load_state_dict(checkpoint["backbone"])
img_proj.load_state_dict(checkpoint["img_proj"])
backbone.eval(); img_proj.eval()

# =========================
# READ LABELS
# =========================
labels_path = DATA_ROOT / "labels.csv"
df = pd.read_csv(labels_path)
df.columns = [c.strip() for c in df.columns]

# =========================
# ROBUST PATH RESOLVER
# =========================
images_dir = DATA_ROOT  # allow paths anywhere inside dataset_B (often under dataset_B/images/)
valid_exts = [".jpg",".jpeg",".png",".JPG",".JPEG",".PNG"]

def clean_str(p: str) -> str:
    if pd.isna(p): return ""
    s = str(p)
    s = unquote(s)                 # decode URL-encoded spaces etc.
    s = s.strip().strip('"').strip("'")
    s = s.replace("\\", "/")       # windows -> posix
    s = s.replace("//", "/")
    # collapse duplicate 'images/'
    while "images/images" in s:
        s = s.replace("images/images", "images")
    return s

def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix in valid_exts

# Build a lowercased lookup for ALL images under DATA_ROOT (once)
# Map: lowercased full path -> actual Path
print("[info] Scanning dataset_B for images (one-time)…")
lower_map = {}
# Also map by lowercased basename for quick rescue
name_map = {}
for ext in ["*.jpg","*.jpeg","*.png","*.JPG","*.JPEG","*.PNG"]:
    for p in images_dir.rglob(ext):
        lp = str(p).lower()
        lower_map[lp] = p
        name_map.setdefault(p.name.lower(), []).append(p)
print(f"[info] Indexed {len(lower_map)} image files.")

def resolve_any(p_in: str) -> Path | None:
    """
    Try multiple strategies to resolve whatever the CSV gives to an actual file:
    1) Absolute path as-is
    2) DATA_ROOT / cleaned relative path
    3) case-insensitive direct full path match
    4) basename-only case-insensitive match (choose best by hinting subdirs if present)
    """
    if not p_in: 
        return None
    s = clean_str(p_in)

    # 1) absolute path
    p = Path(s)
    if p.is_absolute() and is_image(p):
        return p

    # 2) DATA_ROOT / s (relative)
    cand = images_dir / s.lstrip("./")
    if is_image(cand):
        return cand

    # common “images/filename.jpg” case
    cand = images_dir / "images" / Path(s).name
    if is_image(cand):
        return cand

    # 3) case-insensitive full path match
    #    try lowercasing the DATA_ROOT + s and look it up
    full_lower = str((images_dir / s).resolve()).lower()
    if full_lower in lower_map:
        return lower_map[full_lower]

    # 4) basename-only lookup (case-insensitive). If multiple, try to pick by hint words from original s
    base = Path(s).name.lower()
    matches = name_map.get(base, [])
    if len(matches) == 1:
        return matches[0]
    elif len(matches) > 1:
        # hint by any subdir tokens present in s
        tokens = [t for t in Path(s).parts if t not in ("", ".", "..")]
        tokens = [t.lower() for t in tokens]
        for m in matches:
            m_parts = [t.lower() for t in m.parts]
            if any(tok in m_parts for tok in tokens):
                return m
        # fallback: first match
        return matches[0]

    # not found
    return None

# Resolve all paths
resolved = []
unresolved = []
for i, rel in enumerate(df["image_path"].astype(str).tolist()):
    p = resolve_any(rel)
    if p is None:
        unresolved.append((i, rel))
        resolved.append(None)
    else:
        # store as relative to DATA_ROOT for consistency (e.g., "images/…/file.jpg")
        try:
            relpath = p.relative_to(DATA_ROOT)
        except ValueError:
            # if file is outside, keep only its basename in images/ (rare)
            relpath = Path("images") / p.name
        resolved.append(str(relpath))

if unresolved:
    print(f"[warn] {len(unresolved)} files not found. Showing up to 15 examples:")
    for i, rel in unresolved[:15]:
        print(f"  - row {i}: {rel}")

# Keep only resolved rows
df["image_path_resolved"] = resolved
df_ok = df.dropna(subset=["image_path_resolved"]).reset_index(drop=True)

# Optionally save a cleaned labels file you can reuse later
cleaned_labels = DATA_ROOT / "labels_resolved.csv"
df_out = df_ok.copy()
df_out["image_path"] = df_out["image_path_resolved"]
df_out.drop(columns=["image_path_resolved"], inplace=True)
df_out.to_csv(cleaned_labels, index=False)
print(f"[info] Wrote cleaned labels with resolved paths: {cleaned_labels}")

paths = df_ok["image_path_resolved"].tolist()
print(f"[info] Total images to embed: {len(paths)} (skipped: {len(unresolved)})")

# =========================
# EMBEDDING
# =========================
tf = T.Compose([T.Resize((96, 96)), T.ToTensor()])

def embed_image(rel_path: str):
    p = DATA_ROOT / rel_path
    im = Image.open(p).convert("RGB")
    x = tf(im).unsqueeze(0)
    with torch.no_grad():
        f = backbone(x)
        z = F.normalize(img_proj(f), p=2, dim=1).squeeze(0).numpy()
    return z

embs, kept = [], []
for i, p in enumerate(paths):
    try:
        z = embed_image(p)
        embs.append(z)
        kept.append(p)
    except Exception as e:
        print(f"[skip] {p}: {e}")
    if (i + 1) % 100 == 0:
        print(f"Embedded {i + 1}/{len(paths)}")

if not embs:
    raise RuntimeError("No embeddings produced. Check labels_resolved.csv and image files.")

embs = np.stack(embs, axis=0)
np.save(OUT_DIR / "img_embeds.npy", embs)
np.save(OUT_DIR / "img_paths.npy", np.array(kept, dtype=object))
print("Saved:", OUT_DIR / "img_embeds.npy", "and", OUT_DIR / "img_paths.npy")
print(f"Total embedded: {len(kept)}  (skipped at embed: {len(paths) - len(kept)})")

