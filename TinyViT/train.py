# /home/prashant/Desktop/DL/DLP/train.py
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
# Fixed base paths (adjust dataset_A/B here)
# ------------------------------------------------------------
BASE = Path("/home/prashant/Desktop/DL/DLP/TinyViT")
DATA_ROOT = BASE / "data" / "dataset_A"   # <-- switch to datasetA if needed
MODEL_DIR = BASE / "models_A"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ------------------------------------------------------------
# Load & normalize CSV
# ------------------------------------------------------------
df = pd.read_csv(DATA_ROOT / "labels.csv")
df.columns = [c.strip() for c in df.columns]
df["class_label"] = df["class_label"].astype(str).str.strip()

required = {"image_path","class_label","attributes","caption","split","instance_id"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"labels.csv missing columns: {missing}. Found {list(df.columns)}")

print("Classes:", df["class_label"].nunique(), sorted(df["class_label"].unique()))
print("Split counts:", df["split"].value_counts(dropna=False).to_dict())

# Path cleanup
df["image_path"] = df["image_path"].astype(str)
df["image_path"] = df["image_path"].str.replace("\\", "/", regex=False)
df["image_path"] = df["image_path"].str.replace("images/images", "images", regex=False)
df["image_path"] = df["image_path"].apply(lambda p: f"images/{os.path.basename(p)}" if not p.startswith("images/") else p)

# Per-class sanity
table = df.groupby(["class_label","split"]).size().unstack(fill_value=0)
print("\nPer-class train/val counts:\n", table)
assert df["class_label"].nunique() == 10, "Need exactly 10 classes."
assert (df["split"].isin(["train","val"])).all(), "Split must be 'train' or 'val'."
assert (table["val"] > 0).all() and (table["train"] > 0).all(), "Each class needs train & val."

# ------------------------------------------------------------
# Label map
# ------------------------------------------------------------
le = LabelEncoder()
df["class_idx"] = le.fit_transform(df["class_label"])
class_names = list(le.classes_)

# ------------------------------------------------------------
# Attributes
# ------------------------------------------------------------
def parse_attr_str(s):
    kv = {}
    if isinstance(s, str) and s.strip():
        for part in [p for p in s.split(";") if p.strip()]:
            if ":" in part:
                k, v = part.split(":", 1)
                kv[k.strip()] = v.strip()
    return kv

all_keys = set(); key_vals = defaultdict(set)
for s in df["attributes"].fillna(""):
    d = parse_attr_str(s)
    for k, v in d.items():
        all_keys.add(k); key_vals[k].add(v)

attr_heads = {}
for k in sorted(all_keys):
    vals = sorted(list(key_vals[k]))
    if len(vals) == 0: continue
    attr_heads[k] = {"type":"softmax","values":vals} if 1 < len(vals) <= 12 else {"type":"bce","values":vals}

def encode_attrs(attr_str):
    d = parse_attr_str(attr_str)
    target = {}
    for k, spec in attr_heads.items():
        vals = spec["values"]
        if spec["type"] == "softmax":
            idx = 0
            if k in d and d[k] in vals: idx = vals.index(d[k])
            target[k] = idx
        else:
            vec = np.zeros(len(vals), dtype=np.float32)
            if k in d and d[k] in vals: vec[vals.index(d[k])] = 1.0
            target[k] = vec
    return target

df["_attr_target"] = df["attributes"].map(encode_attrs)

# ------------------------------------------------------------
# TF-IDF
# ------------------------------------------------------------
captions = df["caption"].fillna("").astype(str).tolist()
tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1,2), min_df=2)
X_tfidf = tfidf.fit_transform(captions).astype(np.float32)

TEXT_DIM = X_tfidf.shape[1]
EMB_DIM = 128
TAU = 0.07

# ------------------------------------------------------------
# Dataset & transforms
# ------------------------------------------------------------
IMSIZE = 96
train_tf = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomResizedCrop(IMSIZE, scale=(0.85, 1.0)),
    T.ColorJitter(0.15, 0.15, 0.15, 0.05),
    T.ToTensor(),
    T.RandomErasing(p=0.25),
])
val_tf = T.Compose([T.Resize((IMSIZE, IMSIZE)), T.ToTensor()])

class ObjDataset(Dataset):
    def __init__(self, frame, split, transform):
        sub = frame[frame["split"]==split].copy()
        sub["orig_idx"] = sub.index
        self.df = sub.reset_index(drop=True)
        self.transform = transform
        self.root = DATA_ROOT
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.loc[i]
        img = Image.open(self.root / r["image_path"]).convert("RGB")
        x = self.transform(img)
        y = int(r["class_idx"])
        attr_tgts = r["_attr_target"]
        cap_vec = X_tfidf[r["orig_idx"]].toarray().squeeze()
        return x, y, attr_tgts, torch.from_numpy(cap_vec), r["image_path"]

train_loader = DataLoader(ObjDataset(df,"train",train_tf), batch_size=32, shuffle=True, num_workers=0)
val_loader   = DataLoader(ObjDataset(df,"val",  val_tf),   batch_size=32, shuffle=False, num_workers=0)

# ------------------------------------------------------------
# MODEL: TinyViT (timm) @ 96x96
# ------------------------------------------------------------
device = "cpu"
MODEL_NAME = "tiny_vit_5m_224"   # smallest TinyViT
backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
feat_dim = backbone.num_features

for p in backbone.parameters(): p.requires_grad = True

clf_head = nn.Linear(feat_dim, len(class_names))
attr_modules = nn.ModuleDict({k: nn.Linear(feat_dim, len(spec["values"])) for k, spec in attr_heads.items()})

img_proj = nn.Sequential(nn.Linear(feat_dim,256), nn.ReLU(), nn.Linear(256, EMB_DIM))
text_proj = nn.Sequential(nn.Linear(TEXT_DIM,256), nn.ReLU(), nn.Linear(256, EMB_DIM))

optimizer = torch.optim.AdamW(
    list(backbone.parameters()) + list(clf_head.parameters()) +
    list(attr_modules.parameters()) + list(img_proj.parameters()) + list(text_proj.parameters()),
    lr=5e-4, weight_decay=1e-4
)

EPOCHS = 100
warmup_epochs = 5
def lr_lambda(epoch):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, EPOCHS - warmup_epochs)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

ce = nn.CrossEntropyLoss()
bce = nn.BCEWithLogitsLoss()

def info_nce(z, c, tau=TAU):
    logits = z @ c.t() / tau
    labels = torch.arange(z.size(0), device=z.device)
    return (ce(logits, labels) + ce(logits.t(), labels)) / 2

def eval_epoch(loader):
    backbone.eval(); clf_head.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x,y,_,_,_ in loader:
            f = backbone(x.to(device))
            pred = clf_head(f).argmax(1)
            correct += (pred == y.to(device)).sum().item()
            total   += y.numel()
    return correct / total if total else 0.0

best_val = -1.0
for epoch in range(1, EPOCHS+1):
    backbone.train(); clf_head.train(); img_proj.train(); text_proj.train(); attr_modules.train()
    tr_loss, steps = 0.0, 0
    use_retr = epoch > 10

    for x,y,attr_tgts,cap_vec,_ in train_loader:
        x = x.to(device); y = y.to(device); cap_vec = cap_vec.to(device).float()
        f = backbone(x)
        logits = clf_head(f)

        loss_attr = 0.0
        if len(attr_modules) > 0:
            for k, head in attr_modules.items():
                spec = attr_heads[k]
                tg_list = attr_tgts[k]
                out = head(f)
                if spec["type"] == "softmax":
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
            z = F.normalize(img_proj(f), p=2, dim=1)
            c = F.normalize(text_proj(cap_vec), p=2, dim=1)
            loss_retr = info_nce(z, c)
            loss = loss_cls + 0.4*loss_attr + 0.2*loss_retr
        else:
            loss = loss_cls + 0.4*loss_attr

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(backbone.parameters()) + list(clf_head.parameters()) +
            list(attr_modules.parameters()) + list(img_proj.parameters()) + list(text_proj.parameters()),
            max_norm=1.0
        )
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
        }, MODEL_DIR / "tinyvit_dataset.pth")
        with open(MODEL_DIR / "tfidf.pkl","wb") as f:
            pickle.dump(tfidf, f)
        torch.save(text_proj.state_dict(), MODEL_DIR / "text_proj.pth")
        meta = {"class_names": class_names, "attr_heads": attr_heads, "emb_dim": EMB_DIM, "model_name": MODEL_NAME, "img_size": IMSIZE}
        (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
        print("Saved best model to", MODEL_DIR / "tinyvit_dataset.pth")

