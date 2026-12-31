import io
import os
from typing import List
from urllib.parse import quote
import numpy as np
import torch
import torch.nn.functional as F
import requests
from ddgs import DDGS
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation


app = FastAPI()

# Use CPU on Mac to avoid PyTorch MPS dtype issues
device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "CIDAS/clipseg-rd64-refined"
GALLERY_DIR = "gallery"
STATIC_DIR = "static"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

os.makedirs(GALLERY_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

print(f"Loading pretrained {MODEL_NAME} on {device}...")
processor = CLIPSegProcessor.from_pretrained(MODEL_NAME)
model = CLIPSegForImageSegmentation.from_pretrained(MODEL_NAME).to(device)
model.eval()
print("Model loaded successfully!")

# In-memory gallery index for local image search
gallery_filenames: List[str] = []
gallery_embeddings: torch.Tensor = torch.empty((0, 512), device=device)


def encode_image_vec(image: Image.Image) -> torch.Tensor:
    inputs = processor(images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.clip.get_image_features(pixel_values=inputs["pixel_values"])
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
    return F.normalize(feats.float(), dim=-1)


def encode_text_vec(text: str) -> torch.Tensor:
    inputs = processor(
        text=[text], padding="max_length", truncation=True, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        feats = model.clip.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
    return F.normalize(feats.float(), dim=-1)


def index_gallery() -> int:
    global gallery_filenames, gallery_embeddings
    files = sorted(
        f for f in os.listdir(GALLERY_DIR)
        if os.path.splitext(f)[1].lower() in ALLOWED_EXTS
    )
    if not files:
        gallery_filenames = []
        gallery_embeddings = torch.empty((0, 512), device=device)
        print("Gallery is empty. Add images to ./gallery/ and click Reindex.")
        return 0

    embs = []
    valid_files = []
    for fname in files:
        path = os.path.join(GALLERY_DIR, fname)
        try:
            img = Image.open(path).convert("RGB")
            embs.append(encode_image_vec(img))
            valid_files.append(fname)
        except Exception as exc:
            print(f"Skipping {fname}: {exc}")

    gallery_filenames = valid_files
    gallery_embeddings = (
        torch.cat(embs, dim=0)
        if embs
        else torch.empty((0, 512), device=device)
    )
    print(f"Indexed {len(gallery_filenames)} gallery images.")
    return len(gallery_filenames)


def extract_box_from_mask(mask_2d: np.ndarray, probs_2d: np.ndarray):
    """Derives a tight normalized bounding box [x1, y1, x2, y2] from the active 16x16 patches."""
    ys, xs = np.where(mask_2d == 1)
    if len(xs) == 0:
        return []
    G = mask_2d.shape[0]
    x1 = float(xs.min()) / G
    y1 = float(ys.min()) / G
    x2 = float(xs.max() + 1) / G
    y2 = float(ys.max() + 1) / G
    score = float(probs_2d[mask_2d == 1].mean())
    return [{"box": [x1, y1, x2, y2], "score": round(score, 4)}]


def run_segmentation(image: Image.Image, phrase: str, threshold: float):
    inputs = processor(
        text=[phrase],
        images=[image],
        padding="max_length",
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # shape: (352, 352) or (1, 352, 352)
        if logits.ndim == 2:
            logits = logits.unsqueeze(0).unsqueeze(0)
        elif logits.ndim == 3:
            logits = logits.unsqueeze(1)

        probs_full = torch.sigmoid(logits)  # (1, 1, 352, 352)

        # Downsample cleanly to your 16x16 patch grid
        probs_16 = F.interpolate(
            probs_full, size=(16, 16), mode="bilinear", align_corners=False
        ).squeeze().cpu().numpy()

    mask_16 = (probs_16 >= threshold).astype(int)
    instances = extract_box_from_mask(mask_16, probs_16)

    return {
        "grid_size": 16,
        "active_patches": int(mask_16.sum()),
        "mask": mask_16.tolist(),
        "instances": instances,
    }


@app.on_event("startup")
def on_startup():
    index_gallery()


@app.post("/gallery/reindex")
def reindex_gallery():
    count = index_gallery()
    return {"indexed_count": count, "files": gallery_filenames}


@app.post("/gallery/upload")
async def upload_to_gallery(files: List[UploadFile]):
    saved = []
    for f in files:
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in ALLOWED_EXTS:
            continue
        dest = os.path.join(GALLERY_DIR, os.path.basename(f.filename))
        with open(dest, "wb") as out:
            out.write(await f.read())
        saved.append(os.path.basename(f.filename))
    count = index_gallery()
    return {"saved": saved, "indexed_count": count}


@app.post("/segment")
async def segment_single(
    file: UploadFile,
    phrase: str = Form(...),
    threshold: float = Form(0.5),
):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    result = run_segmentation(image, phrase, threshold)
    result["phrase"] = phrase
    return result


@app.post("/search_and_segment")
async def search_and_segment(
    phrase: str = Form(...),
    top_k: int = Form(3),
    threshold: float = Form(0.5),
    min_sim: float = Form(0.18),
):
    if len(gallery_filenames) == 0:
        return {"query": phrase, "results": [], "error": "Gallery is empty."}

    q_emb = encode_text_vec(phrase)  # (1, 512)
    with torch.no_grad():
        sims = (q_emb @ gallery_embeddings.T).squeeze(0)  # (N,)
        k = min(max(1, top_k), len(gallery_filenames))
        top_scores, top_indices = torch.topk(sims, k=k)

    results = []
    for score, idx in zip(top_scores.tolist(), top_indices.tolist()):
        if score < min_sim:
            continue
        fname = gallery_filenames[idx]
        img = Image.open(os.path.join(GALLERY_DIR, fname)).convert("RGB")
        seg = run_segmentation(img, phrase, threshold)
        if seg["active_patches"] == 0:
            continue
        results.append({
            "filename": fname,
            "url": f"/gallery/{fname}",
            "similarity": round(float(score), 4),
            **seg,
        })

    results.sort(key=lambda x: (x["active_patches"], x["similarity"]), reverse=True)
    return {"query": phrase, "results": results}


app.mount("/gallery", StaticFiles(directory=GALLERY_DIR), name="gallery")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.post("/online_search_and_segment")
async def online_search_and_segment(
    phrase: str = Form(...),
    top_k: int = Form(4),
    threshold: float = Form(0.5),
):
    """Searches the web for images matching `phrase`, then runs CLIPSeg on each."""
    raw_results = []
    try:
        with DDGS(timeout=10) as ddgs:
            raw_results = list(ddgs.images(phrase, max_results=top_k * 2))
    except Exception as exc:
        return {"query": phrase, "results": [], "error": f"Online search failed: {exc}"}

    q_emb = encode_text_vec(phrase)
    results = []
    headers = {"User-Agent": "Mozilla/5.0"}

    for item in raw_results:
        if len(results) >= top_k:
            break
        img_url = item.get("image") or item.get("thumbnail")
        if not img_url:
            continue
        try:
            resp = requests.get(img_url, headers=headers, timeout=6)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception:
            # Skip broken/blocked image hosts
            continue

        img_emb = encode_image_vec(img)
        sim = float((q_emb @ img_emb.T).item())
        seg = run_segmentation(img, phrase, threshold)

        results.append({
            "filename": item.get("title", "web_image")[:40],
            "url": f"/proxy_image?url={quote(img_url, safe='')}",
            "similarity": round(sim, 4),
            **seg,
        })

    # Rank strongest segmented match first
    results.sort(key=lambda x: (x["active_patches"], x["similarity"]), reverse=True)
    return {"query": phrase, "results": results}


@app.get("/proxy_image")
def proxy_image(url: str):
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "image/jpeg")
        return Response(content=resp.content, media_type=content_type)
    except Exception:
        return Response(status_code=404)


@app.get("/")
def serve_ui():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
