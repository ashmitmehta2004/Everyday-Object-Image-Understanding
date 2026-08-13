import os, re, random
import pandas as pd
from pathlib import Path

random.seed(42)

BASE = Path("/home/prashant/Desktop/DL/DLP")
IN_XLSX = BASE / "data" / "datasetB" / "pooled.xlsx"          # <-- rename to your actual xlsx
MAP_CSV = BASE / "data" / "datasetB" / "label_map_template.csv"
OUT_CSV = BASE / "data" / "datasetB" / "labels.csv"
IMAGES_DIR = BASE / "data" / "datasetB" / "images"

# your 10 canonical classes
CANON = {
    "electronics_mouse",
    "footwear_slippers",
    "footwear_sneakers",
    "homestorage_clothespin",
    "medical_pill_strip",
    "small_appliances_electric_kettle",
    "sports_shuttlecock",
    "stationery_calculator",
    "stationery_pen",
    "tableware_cup",
}

# -------- 1) Load pooled & mapping ----------
df = pd.read_excel(IN_XLSX)
df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
df.columns = [c.strip() for c in df.columns]

req_cols = {"image_path","class_label","caption"}
if not req_cols.issubset(df.columns):
    raise SystemExit(f"XLSX must include {req_cols}. Found: {list(df.columns)}")

map_df = pd.read_csv(MAP_CSV)
if {"original_label","canonical_label"} - set(map_df.columns):
    raise SystemExit("label_map_template.csv must have columns: original_label, canonical_label")

# -------- 2) Apply mapping ----------
df["class_label"] = df["class_label"].astype(str).str.strip()
map_df["original_label"] = map_df["original_label"].astype(str).str.strip()
map_df["canonical_label"] = map_df["canonical_label"].astype(str).str.strip()

# join
df = df.merge(map_df, left_on="class_label", right_on="original_label", how="left")

# keep only mapped rows with canonical_label in your 10
df = df[df["canonical_label"].isin(CANON)].copy()
df["class_label"] = df["canonical_label"]
df.drop(columns=["original_label","canonical_label"], inplace=True, errors="ignore")

# -------- 3) Normalize required fields ----------
for c in ["image_path","class_label","caption"]:
    df[c] = df[c].astype(str).str.strip()

# attributes (optional column)
if "attributes" not in df.columns:
    df["attributes"] = ""
else:
    df["attributes"] = df["attributes"].astype(str).fillna("").str.strip()

# -------- 4) Normalize image_path to images/<filename> ----------
def norm_path(p):
    base = os.path.basename(str(p).strip())
    return f"images/{base}"
df["image_path"] = df["image_path"].map(norm_path)

# (optional) verify existence, warn if many missing
missing = [p for p in df["image_path"] if not (IMAGES_DIR / os.path.basename(p)).exists()]
if len(missing) > 0:
    print(f"Warning: {len(missing)} files not found in {IMAGES_DIR}. Example:", missing[:3])

# -------- 5) Ensure instance_id ----------
# If your XLSX already has 'instance_id', we use it. Otherwise derive from filename:
# team{i}_{object_name}_{index}.jpg  -> instance_id = team{i}_{object_name}_{block}
# with block = index//5 to keep ≤5 images per instance
if "instance_id" not in df.columns:
    def derive_instance_id(p):
        base = os.path.basename(p)
        m = re.match(r"(team\d+)_(.+)_(\d+)\.", base, re.IGNORECASE)
        if m:
            team, obj, idx = m.group(1), m.group(2), int(m.group(3))
            block = idx // 5
            return f"{team}_{obj}_inst{block}"
        # fallback: filename without extension
        return os.path.splitext(base)[0]
    df["instance_id"] = df["image_path"].map(derive_instance_id)
else:
    df["instance_id"] = df["instance_id"].astype(str).str.strip()

# -------- 6) Split per class by instance (strict identity-disjoint) ----------
df["split"] = ""  # will fill

def split_one_class(grp):
    # group by instance
    instances = [(inst, len(g), list(g.index)) for inst, g in grp.groupby("instance_id")]
    random.shuffle(instances)

    total = len(grp)
    # target: 20% val; if class is large (>=60), ensure >=12 val images
    target_val = max(12, int(round(0.2 * total))) if total >= 60 else max(1, int(round(0.2 * total)))
    target_val = min(target_val, max(1, total - 1))

    val_idxs, train_idxs = [], []
    count_val = 0
    for i, (inst, n, idxs) in enumerate(instances):
        # keep last instance for train to avoid empty train
        if i == len(instances) - 1:
            train_idxs.extend(idxs); continue
        if count_val < target_val:
            val_idxs.extend(idxs); count_val += n
        else:
            train_idxs.extend(idxs)

    # edge: if only one instance exists, we cannot do identity-disjoint val.
    # Here we keep everything in train; you can choose to break identity rule if you want.
    if len(instances) == 1:
        return train_idxs, val_idxs  # val empty

    # ensure val not empty
    if len(val_idxs) == 0:
        # move the smallest instance to val
        smallest = sorted(instances, key=lambda x: x[1])[0]
        for idx in smallest[2]:
            if idx in train_idxs:
                train_idxs.remove(idx)
        val_idxs.extend(smallest[2])

    return train_idxs, val_idxs

for cls, grp in df.groupby("class_label", sort=False):
    train_idxs, val_idxs = split_one_class(grp)
    df.loc[train_idxs, "split"] = "train"
    df.loc[val_idxs,  "split"] = "val"

# -------- 7) Save final CSV ----------
cols = ["image_path","class_label","attributes","caption","split","instance_id"]
df = df[cols].copy()
df.to_csv(OUT_CSV, index=False)
print(f"Saved final labels: {OUT_CSV}")

# -------- 8) Report counts ----------
tab = df.groupby(["class_label","split"]).size().unstack(fill_value=0)
print("\nPer-class counts:\n", tab)
print("\nTotals:", df["split"].value_counts().to_dict())

