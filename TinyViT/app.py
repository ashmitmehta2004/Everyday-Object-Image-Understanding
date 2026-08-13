# /home/prashant/Desktop/DL/DLP/app.py
import json, pickle
from pathlib import Path
import numpy as np
from PIL import Image

import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms as T
import timm
import gradio as gr

# -------- Paths (switch A/B here) --------
DATA_ROOT = Path("data/dataset_B")
MODEL_DIR = Path("models_B")
GALLERY_DIR = Path("gallery_B")
IMSIZE = 96

# -------- Load artifacts --------
meta = json.loads((MODEL_DIR/"meta.json").read_text())
class_names = meta["class_names"]; emb_dim = meta["emb_dim"]; attr_heads = meta["attr_heads"]
MODEL_NAME = meta.get("model_name", "tiny_vit_5m_224")

ckpt = torch.load(MODEL_DIR/"tinyvit_dataset.pth", map_location="cpu")
tfidf = pickle.load(open(MODEL_DIR/"tfidf.pkl","rb"))

backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)

feat_dim = backbone.num_features
clf_head = nn.Linear(feat_dim, len(class_names))
attr_modules = nn.ModuleDict({k: nn.Linear(feat_dim, len(spec["values"])) for k,spec in attr_heads.items()})
img_proj = nn.Sequential(nn.Linear(feat_dim,256), nn.ReLU(), nn.Linear(256, emb_dim))
text_proj = nn.Sequential(nn.Linear(len(tfidf.vocabulary_),256), nn.ReLU(), nn.Linear(256, emb_dim))

backbone.load_state_dict(ckpt["backbone"])
clf_head.load_state_dict(ckpt["clf_head"])
attr_modules.load_state_dict(ckpt["attr_modules"])
img_proj.load_state_dict(ckpt["img_proj"])
text_proj.load_state_dict(torch.load(MODEL_DIR/"text_proj.pth", map_location="cpu"))

backbone.eval(); clf_head.eval(); attr_modules.eval(); img_proj.eval(); text_proj.eval()

# -------- Gallery embeds --------
IMG_EMBEDS = np.load(GALLERY_DIR/"img_embeds.npy")
IMG_PATHS  = np.load(GALLERY_DIR/"img_paths.npy", allow_pickle=True).tolist()
IMG_PATHS  = [str(p) for p in IMG_PATHS]
IMG_EMBEDS = IMG_EMBEDS / np.linalg.norm(IMG_EMBEDS, axis=1, keepdims=True).clip(1e-9)

tf = T.Compose([T.Resize((IMSIZE,IMSIZE)), T.ToTensor()])

def embed_image_tensor(x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        f = backbone(x)
        z = F.normalize(img_proj(f), p=2, dim=1).squeeze(0).cpu().numpy()
    return z

def classify_and_attrs(x: torch.Tensor):
    with torch.no_grad():
        f = backbone(x)
        logits = clf_head(f)
        cls_idx = logits.argmax(1).item()
        cls_name = class_names[cls_idx]
        attrs_out = {}
        for k, head in attr_modules.items():
            out = head(f); spec = attr_heads[k]
            if spec["type"]=="softmax":
                i = out.argmax(1).item(); attrs_out[k] = spec["values"][i]
            else:
                sig = torch.sigmoid(out).squeeze(0).cpu().numpy()
                j = int(sig.argmax()); attrs_out[k] = spec["values"][j]
    return cls_name, attrs_out

def search_by_text(query: str, topk=6):
    vec = tfidf.transform([query]).astype(np.float32).toarray()
    with torch.no_grad():
        q = F.normalize(text_proj(torch.from_numpy(vec)), p=2, dim=1).squeeze(0).numpy()
    sims = IMG_EMBEDS @ q
    idx = np.argsort(-sims)[:topk]
    return [(str(DATA_ROOT/IMG_PATHS[i]), f"{float(sims[i]):.3f}") for i in idx]

def search_by_image(z: np.ndarray, topk=6):
    sims = IMG_EMBEDS @ z
    idx = np.argsort(-sims)[:topk]
    return [(str(DATA_ROOT/IMG_PATHS[i]), f"{float(sims[i]):.3f}") for i in idx]

def run_pipeline(image: Image.Image | None, query: str, topk: int):
    cls_name, attrs_json = "", "{}"
    text_results, image_results = [], []
    if image is not None:
        x = tf(image.convert("RGB")).unsqueeze(0)
        cls_name, attrs = classify_and_attrs(x)
        attrs_json = json.dumps(attrs, indent=2)
        z = embed_image_tensor(x)
        image_results = search_by_image(z, topk=topk)
    if query and query.strip():
        text_results = search_by_text(query.strip(), topk=topk)
    return cls_name, attrs_json, text_results, image_results

with gr.Blocks(title="Everyday Objects — TinyViT (CPU)") as demo:
    gr.Markdown("## TinyViT (CPU) — Classification, Attributes & Retrieval")
    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", label="Upload image (optional)")
            text_in = gr.Textbox(label="Text query (optional)")
            topk_in = gr.Slider(3, 18, value=6, step=1, label="Top-K results")
            run_btn = gr.Button("Run")
        with gr.Column():
            cls_out = gr.Label(label="Predicted class (if image)")
            attrs_out = gr.Textbox(label="Predicted attributes (if image)", lines=6)
    gr.Markdown("### Text → Image results")
    gallery_text = gr.Gallery(label="Top-K for text", columns=3, height="auto")
    gr.Markdown("### Image → Image results")
    gallery_img = gr.Gallery(label="Top-K for image", columns=3, height="auto")

    def _run(img, txt, k):
        return run_pipeline(img, txt or "", int(k))

    run_btn.click(_run, inputs=[img_in, text_in, topk_in],
                  outputs=[cls_out, attrs_out, gallery_text, gallery_img])

demo.launch()

