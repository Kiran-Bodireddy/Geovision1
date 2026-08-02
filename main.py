import os
import shutil
import uuid
from fastapi import FastAPI, File, UploadFile, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

os.environ['YOLO_CONFIG_DIR'] = '/tmp'
os.environ['TORCH_HOME'] = '/tmp'

from engine import (
    load_model, run_inference_single, run_inference_on_large_image,
    export_tiles, vectorize_global_mask, build_overlay_preview,
)

app = FastAPI(title="GeoVision Intelligence Platform")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

TASK_STATE = {}
UPLOAD_REGISTRY = {}
_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model()
    return _model


@app.get("/", response_class=HTMLResponse)
async def index():
    try:
        idx_path = os.path.join(BASE_DIR, "templates", "index.html")
        if not os.path.exists(idx_path):
            idx_path = os.path.join(BASE_DIR, "index.html")
        with open(idx_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return HTMLResponse(content=content)
    except Exception as e:
        return f"<body style='background:#111; color:#ff5555; padding:50px;'><h1>UI_LOAD_FAILURE</h1>{str(e)}</body>"


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a file to the server for processing."""
    file_id = str(uuid.uuid4())[:12]
    ext = os.path.splitext(file.filename)[1]
    stored_path = os.path.join(UPLOAD_DIR, f"{file_id}{ext}")
    with open(stored_path, "wb") as b:
        shutil.copyfileobj(file.file, b)
    UPLOAD_REGISTRY[file_id] = {"path": stored_path, "filename": file.filename}
    return {"file_id": file_id, "filename": file.filename}


class InferRequest(BaseModel):
    file_id: str
    mode: str = "large"


def process_large_async(job_id: str, file_path: str, filename: str, file_id: str = None):
    meta = None
    try:
        model = get_model()
        TASK_STATE[job_id]["message"] = "SCALING_AI_RECONNAISSANCE"
        TASK_STATE[job_id]["progress"] = 15

        def on_tile_progress(pct, msg):
            if job_id in TASK_STATE:
                TASK_STATE[job_id]["progress"] = pct
                TASK_STATE[job_id]["message"] = msg

        stats, samples, meta = run_inference_on_large_image(model, file_path, progress_callback=on_tile_progress)

        TASK_STATE[job_id]["message"] = "RECONSTRUCTING_MASK"
        TASK_STATE[job_id]["progress"] = 55
        overlay_b64 = build_overlay_preview(file_path, meta, out_dir=OUTPUT_DIR)

        TASK_STATE[job_id]["message"] = "VECTORIZING_GIS_LAYERS"
        TASK_STATE[job_id]["progress"] = 75
        geojson_path, shapefile_zip = vectorize_global_mask(meta, out_dir=OUTPUT_DIR)

        TASK_STATE[job_id]["message"] = "EXPORTING_TILE_BUNDLE"
        TASK_STATE[job_id]["progress"] = 90
        zip_path, _ = export_tiles(file_path, out_dir=OUTPUT_DIR)

        total_px = sum(stats.values()) or 1
        final_stats = [
            {"class": k, "pixels": v, "proportion": round(v / total_px, 4)}
            for k, v in stats.items()
        ]

        TASK_STATE[job_id].update({
            "status": "COMPLETED", "progress": 100, "message": "ANALYSIS_COMPLETE",
            "results": {
                "filename": filename,
                "results": samples,
                "download_url": f"/outputs/{os.path.basename(zip_path)}",
                "map_download": f"/outputs/{os.path.basename(geojson_path)}" if geojson_path else None,
                "shapefile_download": f"/outputs/{os.path.basename(shapefile_zip)}" if shapefile_zip else None,
                "global_stats": final_stats,
                "overlay_preview": overlay_b64,
                "is_georeferenced": meta["is_georeferenced"],
                "crs": meta["crs"],
                "narrative": "Reconnaissance complete. Strategically significant signatures identified.",
            }
        })
    except Exception as e:
        TASK_STATE[job_id].update({"status": "ERROR", "message": str(e)})
    finally:
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

        if file_id and file_id in UPLOAD_REGISTRY:
            UPLOAD_REGISTRY.pop(file_id, None)

        if meta:
            for p in (meta.get("class_map_path"), meta.get("conf_map_path")):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass


@app.post("/infer")
async def infer(req: InferRequest, background_tasks: BackgroundTasks):
    """Trigger background inference job on uploaded image."""
    entry = UPLOAD_REGISTRY.get(req.file_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Unknown file_id — call /upload first.")
    job_id = str(uuid.uuid4())[:8]
    TASK_STATE[job_id] = {
        "status": "PROCESSING", "progress": 0,
        "message": "INITIALIZING_RECON", "filename": entry["filename"],
    }
    background_tasks.add_task(process_large_async, job_id, entry["path"], entry["filename"], req.file_id)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    """Get the status of an ongoing inference task."""
    state = TASK_STATE.get(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return state


@app.get("/download/{artifact}")
async def download_artifact(artifact: str):
    """Download output vector or raster artifacts."""
    path = os.path.join(OUTPUT_DIR, artifact)
    if not os.path.abspath(path).startswith(os.path.abspath(OUTPUT_DIR)) or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path, filename=artifact)


@app.get("/task/{task_id}")
async def get_task_status(task_id: str):
    return TASK_STATE.get(task_id, {"status": "ERROR", "message": "ID_NOT_FOUND"})


@app.post("/upload/tiles")
async def upload_tiles(files: list[UploadFile] = File(...)):
    model = get_model()
    results = []
    for f in files:
        file_path = os.path.join(UPLOAD_DIR, f.filename)
        try:
            with open(file_path, "wb") as b:
                shutil.copyfileobj(f.file, b)
            from PIL import Image
            import numpy as np
            img = Image.open(file_path).convert('RGB')
            _, m, _, d, c, _ = run_inference_single(model, np.array(img))
            results.append({
                "filename": f.filename, "mask": m,
                "detections": [x['label'] for x in d], "confidence": round(c * 100, 1),
            })
        finally:
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except OSError:
                    pass
    return {"results": results}


@app.post("/upload/large")
async def upload_large_legacy(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())[:12]
    ext = os.path.splitext(file.filename)[1]
    stored_path = os.path.join(UPLOAD_DIR, f"{file_id}{ext}")
    with open(stored_path, "wb") as b:
        shutil.copyfileobj(file.file, b)
    UPLOAD_REGISTRY[file_id] = {"path": stored_path, "filename": file.filename}

    job_id = str(uuid.uuid4())[:8]
    TASK_STATE[job_id] = {
        "status": "PROCESSING", "progress": 0,
        "message": "INITIALIZING_RECON", "filename": file.filename,
    }
    background_tasks.add_task(process_large_async, job_id, stored_path, file.filename, file_id)
    return {"task_id": job_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
