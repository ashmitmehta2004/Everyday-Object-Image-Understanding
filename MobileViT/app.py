import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms as T
import timm
import gradio as gr

# ------------ Paths ------------
DATA_ROOT = Path("data/dataset_A")     # switch to datasetB when needed
MODEL_DIR = Path("models_A")
GALLERY_DIR = Path("gallery_A")

# ------------ Load artifacts ------------
meta = json.loads((MODEL_DIR/"meta.json").read_text())
class_names = meta["class_names"]; emb_dim = meta["emb_dim"]; attr_heads = meta["attr_heads"]

checkpoint = torch.load(MODEL_DIR/"mobilevit_dataset.pth", map_location="cpu")
tfidf = pickle.load(open(MODEL_DIR/"tfidf.pkl","rb"))

backbone = timm.create_model("mobilevit_s", pretrained=False, num_classes=0)
feat_dim = backbone.num_features
clf_head = nn.Linear(feat_dim, len(class_names))
attr_modules = nn.ModuleDict({k: nn.Linear(feat_dim, len(spec["values"])) for k,spec in attr_heads.items()})
img_proj = nn.Sequential(nn.Linear(feat_dim,256), nn.ReLU(), nn.Linear(256, emb_dim))
text_proj = nn.Sequential(nn.Linear(len(tfidf.vocabulary_),256), nn.ReLU(), nn.Linear(256, emb_dim))

backbone.load_state_dict(checkpoint["backbone"])
clf_head.load_state_dict(checkpoint["clf_head"])
attr_modules.load_state_dict(checkpoint["attr_modules"])
img_proj.load_state_dict(checkpoint["img_proj"])
text_proj.load_state_dict(torch.load(MODEL_DIR/"text_proj.pth", map_location="cpu"))

backbone.eval(); clf_head.eval(); attr_modules.eval(); img_proj.eval(); text_proj.eval()

# ------------ Gallery embeddings (prebuilt) ------------
IMG_EMBEDS = np.load(GALLERY_DIR/"img_embeds.npy")     # (N, D)
IMG_PATHS  = np.load(GALLERY_DIR/"img_paths.npy", allow_pickle=True)  # (N,)
IMG_EMBEDS = IMG_EMBEDS / np.linalg.norm(IMG_EMBEDS, axis=1, keepdims=True).clip(1e-9)

# Make sure paths are strings
IMG_PATHS = [str(p) for p in IMG_PATHS.tolist()]

# ------------ Transforms ------------
tf = T.Compose([T.Resize((96,96)), T.ToTensor()])

# ------------ Core inference helpers ------------
def embed_image_tensor(x_tensor: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        f = backbone(x_tensor)
        z = F.normalize(img_proj(f), p=2, dim=1).squeeze(0).cpu().numpy()
    return z

def classify_and_attrs(x_tensor: torch.Tensor):
    with torch.no_grad():
        f = backbone(x_tensor)
        logits = clf_head(f)
        cls_idx = logits.argmax(1).item()
        cls_name = class_names[cls_idx]

        attrs_out = {}
        for k, head in attr_modules.items():
            out = head(f)
            spec = attr_heads[k]
            if spec["type"]=="softmax":
                i = out.argmax(1).item()
                attrs_out[k] = spec["values"][i]
            else:
                sig = torch.sigmoid(out).squeeze(0).cpu().numpy()
                j = int(sig.argmax())
                attrs_out[k] = spec["values"][j]
    return cls_name, attrs_out

def search_by_text(query: str, topk: int = 6):
    vec = tfidf.transform([query]).astype(np.float32).toarray()
    with torch.no_grad():
        q = F.normalize(text_proj(torch.from_numpy(vec)), p=2, dim=1).squeeze(0).numpy()
    sims = IMG_EMBEDS @ q
    idx = np.argsort(-sims)[:topk]
    out_imgs = [str(DATA_ROOT/IMG_PATHS[i]) for i in idx]
    scores  = [float(sims[i]) for i in idx]
    return [(p, f"{scores[i]:.3f}") for i,p in enumerate(out_imgs)]

def search_by_image(z: np.ndarray, topk: int = 6):
    # cosine similarity with gallery
    sims = IMG_EMBEDS @ z
    idx = np.argsort(-sims)[:topk]
    out_imgs = [str(DATA_ROOT/IMG_PATHS[i]) for i in idx]
    scores  = [float(sims[i]) for i in idx]
    return [(p, f"{scores[i]:.3f}") for i,p in enumerate(out_imgs)]

# ------------ Unified pipeline ------------
def run_pipeline(image: Image.Image | None, query: str, topk: int):
    cls_name, attrs_json = "", "{}"
    text_results, image_results = [], []

    # If image provided: classify + attrs + image->image retrieval
    if image is not None:
        x = tf(image.convert("RGB")).unsqueeze(0)  # (1, 3, 96, 96)
        cls_name, attrs = classify_and_attrs(x)
        attrs_json = json.dumps(attrs, indent=2)

        z = embed_image_tensor(x)  # (D,)
        image_results = search_by_image(z, topk=topk)

    # If text provided: text->image retrieval
    if query and query.strip():
        text_results = search_by_text(query.strip(), topk=topk)

    return cls_name, attrs_json, text_results, image_results

# ----------- Gradio UI -----------
with gr.Blocks(title="Everyday Objects — MobileViT (CPU)") as demo:
    gr.Markdown("## Everyday Object Understanding (MobileViT)\n"
                "Use **either** text or image — or **both** — to retrieve matches. "
                "If an image is provided, you'll also see classification and attributes.")

    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", label="Upload image (optional, 96×96 preferred)")
            text_in = gr.Textbox(label="Text query (optional, e.g., 'blue plastic mug')")
            topk_in = gr.Slider(3, 18, value=6, step=1, label="Top-K results")
            run_btn = gr.Button("Search")
        with gr.Column():
            cls_out = gr.Label(label="Predicted class (if image given)")
            attrs_out = gr.Textbox(label="Predicted attributes (if image given)", lines=6)

    gr.Markdown("### Text query results")
    gallery_text = gr.Gallery(label="Matches for text (if provided)", columns=3, height="auto")

    gr.Markdown("### Image similarity results")
    gallery_img = gr.Gallery(label="Matches for uploaded image (if provided)", columns=3, height="auto")

    def _run(img, txt, k):
        cls_name, attrs_json, text_res, img_res = run_pipeline(img, txt or "", int(k))
        return cls_name, attrs_json, text_res, img_res

    run_btn.click(_run, inputs=[img_in, text_in, topk_in],
                  outputs=[cls_out, attrs_out, gallery_text, gallery_img])

demo.launch()

