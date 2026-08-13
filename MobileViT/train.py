import os, json, math, random, pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

# ------------------------------------------------------------
# Fixed base paths (your machine)
# ------------------------------------------------------------
BASE = Path("/home/prashant/Desktop/DL/DLP")  # repo root
DATA_ROOT = BASE / "data" / "dataset_B"
MODEL_DIR = BASE / "models_B"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Reproducibility (helps debugging)
# ------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ------------------------------------------------------------
# Load & normalize CSV
# ------------------------------------------------------------
df = pd.read_csv(DATA_ROOT / "labels.csv")
# normalize headers (strip trailing spaces)
df.columns = [c.strip() for c in df.columns]
# strip label whitespace
df["class_label"] = df["class_label"].astype(str).str.strip()

required = {"image_path","class_label","attributes","caption","split","instance_id"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"labels.csv missing columns: {missing}. Found {list(df.columns)}")

# Debug checks (leave on while developing)
print("Classes:", df["class_label"].nunique(), sorted(df["class_label"].unique()))
print("Split counts:", df["split"].value_counts(dropna=False).to_dict())

# Normalize image paths
df["image_path"] = df["image_path"].astype(str)

# Fix Windows slashes
df["image_path"] = df["image_path"].str.replace("\\", "/", regex=False)

# Remove duplicate 'images/' if present
df["image_path"] = df["image_path"].str.replace("images/images", "images", regex=False)

# Ensure path starts with "images/"
df["image_path"] = df["image_path"].apply(lambda p: f"images/{os.path.basename(p)}" if not p.startswith("images/") else p)

# Each class must appear in both splits
table = df.groupby(["class_label","split"]).size().unstack(fill_value=0)
print("\nPer-class train/val counts:\n", table)
assert df["class_label"].nunique() == 10, "Need exactly 10 classes."
assert (df["split"].isin(["train","val"])).all(), "Split must be 'train' or 'val' (lowercase)."
assert (table["val"] > 0).all(), "Every class must have at least one val sample."
assert (table["train"] > 0).all(), "Every class must have at least one train sample."

# ------------------------------------------------------------
# Map classes -> indices
# ------------------------------------------------------------
le = LabelEncoder()
df["class_idx"] = le.fit_transform(df["class_label"])
class_names = list(le.classes_)   # length should be 10

# ------------------------------------------------------------
# Attributes handling
# ------------------------------------------------------------
def parse_attr_str(s):
    kv = {}
    if isinstance(s, str) and s.strip():
        parts = [p for p in s.split(";") if p.strip()]
        for part in parts:
            if ":" in part:
                k, v = part.split(":", 1)
                kv[k.strip()] = v.strip()
    return kv

all_keys = set()
key_vals = defaultdict(set)
for s in df["attributes"].fillna(""):
    d = parse_attr_str(s)
    for k, v in d.items():
        all_keys.add(k)
        key_vals[k].add(v)

# Decide attribute heads from data (you can hardcode if you prefer)
attr_heads = {}
for k in sorted(all_keys):
    vals = sorted(list(key_vals[k]))
    if len(vals) == 0:
        continue
    if 1 < len(vals) <= 12:
        attr_heads[k] = {"type":"softmax","values":vals}
    else:
        attr_heads[k] = {"type":"bce","values":vals}

def encode_attrs(attr_str):
    d = parse_attr_str(attr_str)
    target = {}
    for k, spec in attr_heads.items():
        vals = spec["values"]
        if spec["type"] == "softmax":
            idx = 0
            if k in d and d[k] in vals:
                idx = vals.index(d[k])
            target[k] = idx
        else:
            vec = np.zeros(len(vals), dtype=np.float32)
            if k in d and d[k] in vals:
                vec[vals.index(d[k])] = 1.0
            target[k] = vec
    return target

df["_attr_target"] = df["attributes"].map(encode_attrs)

# ------------------------------------------------------------
# TF-IDF for captions (keep order as in df index)
# ------------------------------------------------------------
captions = df["caption"].fillna("").astype(str).tolist()
tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1,2), min_df=2)
X_tfidf = tfidf.fit_transform(captions).astype(np.float32)

TEXT_DIM = X_tfidf.shape[1]
EMB_DIM = 128
TAU = 0.07

# ------------------------------------------------------------
# Dataset & transforms (96x96, training from scratch)
# ------------------------------------------------------------
IMSIZE = 96

train_tf = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomResizedCrop(IMSIZE, scale=(0.85, 1.0)),
    T.ColorJitter(0.15, 0.15, 0.15, 0.05),
    T.ToTensor(),
    T.RandomErasing(p=0.25)
])
val_tf = T.Compose([
    T.Resize((IMSIZE, IMSIZE)),
    T.ToTensor()
])

class ObjDataset(Dataset):
    def __init__(self, frame, split, transform):
        sub = frame[frame["split"]==split].copy()
        # keep original df index for proper caption pairing
        sub["orig_idx"] = sub.index
        self.df = sub.reset_index(drop=True)
        self.transform = transform
        self.root = DATA_ROOT

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.loc[i]
        img = Image.open(self.root / r["image_path"]).convert("RGB")
        x = self.transform(img)
        y = int(r["class_idx"])
        attr_tgts = r["_attr_target"]
        # use ORIGINAL index to get the matching TF-IDF row
        cap_vec = X_tfidf[r["orig_idx"]].toarray().squeeze()
        return x, y, attr_tgts, torch.from_numpy(cap_vec), r["image_path"]

train_ds = ObjDataset(df, "train", train_tf)
val_ds   = ObjDataset(df, "val",   val_tf)

BATCH = 32
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)

# ------------------------------------------------------------
# Model: MobileViT (from scratch) + heads
# ------------------------------------------------------------
device = "cpu"

backbone = timm.create_model("mobilevit_s", pretrained=False, num_classes=0)  # no pretrained
feat_dim = backbone.num_features

# From scratch => train ALL layers
for p in backbone.parameters():
    p.requires_grad = True

clf_head = nn.Linear(feat_dim, len(class_names))

attr_modules = nn.ModuleDict()
for k, spec in attr_heads.items():
    out_dim = len(spec["values"])
    attr_modules[k] = nn.Linear(feat_dim, out_dim)

img_proj = nn.Sequential(
    nn.Linear(feat_dim, 256), nn.ReLU(),
    nn.Linear(256, EMB_DIM)
)

text_proj = nn.Sequential(
    nn.Linear(TEXT_DIM, 256), nn.ReLU(),
    nn.Linear(256, EMB_DIM)
)

# Optimizer includes backbone + heads
optimizer = torch.optim.AdamW(
    list(backbone.parameters()) +
    list(clf_head.parameters()) +
    list(attr_modules.parameters()) +
    list(img_proj.parameters()) +
    list(text_proj.parameters()),
    lr=5e-4, weight_decay=1e-4
)

# Cosine schedule with warmup
EPOCHS = 100
warmup_epochs = 5
def lr_lambda(epoch):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, EPOCHS - warmup_epochs)
    # cosine from 1.0 -> 0.1
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

# Losses
ce = nn.CrossEntropyLoss()  # you can add label_smoothing=0.05 later if desired
bce = nn.BCEWithLogitsLoss()

def info_nce(z, c, tau=TAU):
    # z, c normalized (B, D)
    logits = z @ c.t() / tau
    labels = torch.arange(z.size(0), device=z.device)
    return (ce(logits, labels) + ce(logits.t(), labels)) / 2

# ------------------------------------------------------------
# Eval helpers
# ------------------------------------------------------------
def eval_epoch(loader):
    backbone.eval(); clf_head.eval(); attr_modules.eval(); img_proj.eval(); text_proj.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x,y,attr_tgts,cap_vec,_ in loader:
            x = x.to(device); y = y.to(device)
            feats = backbone(x)
            logits = clf_head(feats)
            pred = logits.argmax(1)
            correct += (pred==y).sum().item()
            total   += y.numel()
    return correct/total if total else 0.0

# ------------------------------------------------------------
# Train
# ------------------------------------------------------------
best_val = -1.0

for epoch in range(1, EPOCHS+1):
    backbone.train(); clf_head.train(); attr_modules.train(); img_proj.train(); text_proj.train()
    tr_loss, steps = 0.0, 0

    # curriculum: enable retrieval after warmup (epoch > 10)
    use_retr = epoch > 10
    for x,y,attr_tgts,cap_vec,_ in train_loader:
        x = x.to(device); y = y.to(device)
        cap_vec = cap_vec.to(device).float()

        feats = backbone(x)
        logits = clf_head(feats)

        # Attribute losses
        loss_attr = 0.0
        if len(attr_modules) > 0:
            # default collate turns list[dict] into dict[list]; access per-key lists
            for k, head in attr_modules.items():
                spec = attr_heads[k]
                tg_list = attr_tgts[k]  # list of ints (softmax) or list of np arrays (bce)
                out = head(feats)
                if spec["type"] == "softmax":
                    # safer handling of tensor/list inputs
                    if isinstance(tg_list[0], torch.Tensor):
                        tg = torch.stack([t.long() for t in tg_list]).to(device)
                    else:
                        tg = torch.tensor(tg_list, dtype=torch.long, device=device)
                    loss_attr += ce(out, tg)
                else:
                    tg = torch.stack(
                        [torch.from_numpy(t.astype(np.float32)) if not isinstance(t, torch.Tensor) else t.float()
                         for t in tg_list]
                    ).to(device)
                    loss_attr += bce(out, tg)

        loss_cls = ce(logits, y)

        if use_retr:
            z = F.normalize(img_proj(feats), p=2, dim=1)
            c = F.normalize(text_proj(cap_vec), p=2, dim=1)
            loss_retr = info_nce(z, c)
            loss = loss_cls + 0.4*loss_attr + 0.2*loss_retr
        else:
            loss = loss_cls + 0.4*loss_attr

        optimizer.zero_grad()
        loss.backward()
        # gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) +
                                       list(clf_head.parameters()) +
                                       list(attr_modules.parameters()) +
                                       list(img_proj.parameters()) +
                                       list(text_proj.parameters()), max_norm=1.0)
        optimizer.step()

        tr_loss += loss.item(); steps += 1

    val_acc = eval_epoch(val_loader)
    scheduler.step()

    print(f"[{epoch:02d}] train_loss={tr_loss/max(1,steps):.4f}  val_acc={val_acc:.4f}")

    if val_acc > best_val:
        best_val = val_acc
        torch.save({
            "backbone": backbone.state_dict(),
            "clf_head": clf_head.state_dict(),
            "attr_modules": attr_modules.state_dict(),
            "img_proj": img_proj.state_dict()
        }, MODEL_DIR / "mobilevit_dataset.pth")
        with open(MODEL_DIR / "tfidf.pkl","wb") as f:
            pickle.dump(tfidf, f)
        torch.save(text_proj.state_dict(), MODEL_DIR / "text_proj.pth")
        meta = {
            "class_names": class_names,
            "attr_heads": attr_heads,
            "emb_dim": EMB_DIM
        }
        (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
        print("Saved best model to", MODEL_DIR / "mobilevit_dataset.pth")

