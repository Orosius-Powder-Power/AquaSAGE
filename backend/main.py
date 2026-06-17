from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from aquasage.inference import EnhancementPipeline
from aquasage.utils.image_io import image_to_base64, load_rgb_image, make_comparison_image, save_image


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "backend" / "results"
UPLOADS_DIR = ROOT / "backend" / "uploads"
FRONTEND_DIST = ROOT / "frontend" / "dist"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AquaSAGE UIE", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = EnhancementPipeline(ROOT / "configs" / "inference.yaml")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "AquaSAGE UIE", **pipeline.status()}


@app.get("/api/models")
def models() -> dict[str, Any]:
    status = pipeline.status()
    return {
        "models": [
            {
                "id": "aquasage",
                "name": "AquaSAGENet",
                "description": "Saliency-guided multi-branch UIE model with Laplacian pyramid fusion.",
                "available": status["weight_loaded"],
            },
            {
                "id": "classical",
                "name": "Classical Underwater Enhancer",
                "description": "Gray-world balance, local contrast, saturation, and sharpening fallback.",
                "available": True,
            },
        ],
        "modes": ["auto", "model", "classical"],
        **status,
    }


@app.post("/api/enhance")
async def enhance(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    strength: float = Form(1.0),
    return_saliency: bool = Form(True),
    return_metrics: bool = Form(True),
) -> JSONResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")
    result_id = uuid.uuid4().hex
    upload_path = UPLOADS_DIR / f"{result_id}_{file.filename or 'image.png'}"
    with upload_path.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)
    try:
        original = load_rgb_image(upload_path)
        result = pipeline.enhance(
            original,
            mode=mode,
            strength=strength,
            return_saliency=return_saliency,
            return_metrics=return_metrics,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Enhancement failed: {exc}") from exc

    result_dir = RESULTS_DIR / result_id
    enhanced_path = save_image(result.image, result_dir / "enhanced.png")
    original_path = save_image(original, result_dir / "original.png")
    comparison_path = save_image(make_comparison_image(original, result.image), result_dir / "comparison.png")
    saliency_path = None
    if result.saliency is not None:
        saliency_path = save_image(result.saliency, result_dir / "saliency.png")
    metadata = {
        "id": result_id,
        "mode_used": result.mode_used,
        "metrics": result.metrics,
        "files": {
            "original": f"/api/results/{result_id}/original.png",
            "enhanced": f"/api/results/{result_id}/enhanced.png",
            "comparison": f"/api/results/{result_id}/comparison.png",
            "saliency": f"/api/results/{result_id}/saliency.png" if saliency_path else None,
        },
    }
    (result_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return JSONResponse(
        {
            **metadata,
            "images": {
                "original": image_to_base64(original),
                "enhanced": image_to_base64(result.image),
                "saliency": image_to_base64(result.saliency) if result.saliency else None,
            },
        }
    )


@app.post("/api/batch")
async def batch_enhance(
    files: list[UploadFile] = File(...),
    mode: str = Form("auto"),
    strength: float = Form(1.0),
) -> FileResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    batch_id = uuid.uuid4().hex
    batch_dir = RESULTS_DIR / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    zip_path = batch_dir / "aquasage_batch_results.zip"
    manifest = []
    with ZipFile(zip_path, "w") as archive:
        for idx, file in enumerate(files, 1):
            if not file.content_type or not file.content_type.startswith("image/"):
                continue
            input_path = batch_dir / f"input_{idx}_{file.filename or 'image.png'}"
            with input_path.open("wb") as handle:
                shutil.copyfileobj(file.file, handle)
            original = load_rgb_image(input_path)
            result = pipeline.enhance(original, mode=mode, strength=strength, return_saliency=False, return_metrics=True)
            out_name = f"enhanced_{idx}_{Path(file.filename or 'image.png').stem}.png"
            out_path = batch_dir / out_name
            result.image.save(out_path)
            archive.write(out_path, out_name)
            manifest.append({"source": file.filename, "output": out_name, "mode_used": result.mode_used, "metrics": result.metrics})
        manifest_path = batch_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        archive.write(manifest_path, "manifest.json")
    return FileResponse(zip_path, filename="aquasage_batch_results.zip", media_type="application/zip")


@app.get("/api/results/{result_id}")
def result_metadata(result_id: str) -> JSONResponse:
    metadata_path = RESULTS_DIR / result_id / "metadata.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="Result not found.")
    return JSONResponse(json.loads(metadata_path.read_text(encoding="utf-8")))


@app.get("/api/results/{result_id}/{filename}")
def result_file(result_id: str, filename: str) -> FileResponse:
    path = RESULTS_DIR / result_id / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path)


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")


def main() -> None:
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
