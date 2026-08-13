import pandas as pd
from pathlib import Path

BASE = Path("/home/prashant/Desktop/DL/DLP")
IN_XLSX = BASE / "data" / "datasetB" / "pooled.xlsx"   # <-- rename to your actual xlsx filename
OUT_CSV = BASE / "data" / "datasetB" / "label_map_template.csv"

df = pd.read_excel(IN_XLSX)
df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]  # drop junk cols
df.columns = [c.strip() for c in df.columns]

if "class_label" not in df.columns:
    raise SystemExit(f"'class_label' column missing. Found: {list(df.columns)}")

uniq = sorted(set(df["class_label"].astype(str).str.strip()))
map_df = pd.DataFrame({"original_label": uniq})

# add empty target column for you to fill
map_df["canonical_label"] = ""  # fill with one of your 10 classes
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
map_df.to_csv(OUT_CSV, index=False)
print(f"Created mapping template: {OUT_CSV}")
print("Fill 'canonical_label' with one of the 10 target classes for each row.")

