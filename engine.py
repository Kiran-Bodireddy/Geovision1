import os
import gc
import uuid
import shutil
import base64
import zipfile
import json
import numpy as np
import cv2
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

from config import (
    MODEL_PATH, CLASS_NAMES, CLASS_COLORS, DISPLAY_NAMES,
    TILE_SIZE, OVERLAP, STRIDE, CONF_THRESHOLD, IOU_THRESHOLD,
    ALPHA_BLEND, DEFAULT_CRS, MAX_EXPORT_TILES, VECTORIZE_BLOCK_ROWS,
)


def load_model():
    """Load the YOLOv8 segmentation model."""
    from ultralytics import YOLO
    if os.path.exists(MODEL_PATH):
        model = YOLO(MODEL_PATH)
    else:
        model = YOLO("yolov8n-seg.pt")
    for k, v in model.names.items():
        if "Vegitation" in v:
            model.names[k] = v.replace("Vegitation", "Vegetation")
    return model


def read_ortho_metadata(path: str) -> dict:
    """Extract raster dimensions, CRS, and affine transform using Rasterio."""
    import rasterio
    try:
        with rasterio.open(path) as src:
            return {
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "crs": src.crs.to_string() if src.crs else None,
                "transform": list(src.transform)[:6],
                "is_georeferenced": src.crs is not None,
            }
    except Exception:
        with Image.open(path) as im:
            w, h = im.size
        return {
            "width": w, "height": h, "count": 3,
            "crs": None, "transform": None, "is_georeferenced": False,
        }


def _iter_windows(width: int, height: int, tile_size: int = TILE_SIZE, stride: int = STRIDE):
    """Yield (x, y, tw, th) sliding windows covering the raster with overlap."""
    for y in range(0, height, stride):
        for x in range(0, width, stride):
            tw = min(tile_size, width - x)
            th = min(tile_size, height - y)
            yield x, y, tw, th


def _read_tile(src, path: str, x: int, y: int, tw: int, th: int, tile_size: int = TILE_SIZE) -> np.ndarray:
    """Read a windowed tile from disk via Rasterio or PIL fallback."""
    if src is not None:
        from rasterio.windows import Window
        arr = src.read(window=Window(x, y, tw, th), boundless=True, fill_value=0)
        arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        tile = arr
    else:
        with Image.open(path) as scout:
            tile = np.array(scout.crop((x, y, x + tw, y + th)).convert("RGB"))

    if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
        padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        padded[: tile.shape[0], : tile.shape[1]] = tile
        tile = padded
    return np.ascontiguousarray(tile)


def _extract_feature_contour_mask(tile_rgb: np.ndarray, box, tile_size: int = TILE_SIZE) -> np.ndarray:
    """Extract feature contour shape within a bounding box using adaptive thresholding."""
    m = np.zeros((tile_size, tile_size), dtype=bool)
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(tile_size, x2), min(tile_size, y2)
    if x2 <= x1 or y2 <= y1:
        return m

    crop = tile_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return m

    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        box_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        if contours:
            cv2.drawContours(box_mask, contours, -1, 255, thickness=cv2.FILLED)
        else:
            box_mask[:] = 255
        m[y1:y2, x1:x2] = box_mask > 0
    except Exception:
        m[y1:y2, x1:x2] = True
    return m


def _update_global_mask(class_map, conf_map, y: int, x: int, th: int, tw: int, tile_size: int, res, conf_threshold: float, tile_rgb=None):
    """Merge tile segmentation masks into global disk-backed memory map files."""
    if res.boxes is None or len(res.boxes) == 0:
        return

    cls_ids = res.boxes.cls.cpu().numpy().astype(np.uint8)
    confs = res.boxes.conf.cpu().numpy().astype(np.float32)

    if res.masks is not None and res.masks.data is not None and len(res.masks.data) > 0:
        masks = res.masks.data.cpu().numpy()
        mh, mw = masks.shape[1], masks.shape[2]
        if (mh, mw) != (tile_size, tile_size):
            resized = np.zeros((masks.shape[0], tile_size, tile_size), dtype=masks.dtype)
            for i in range(masks.shape[0]):
                resized[i] = cv2.resize(masks[i], (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
            masks = resized
        boolean_masks = [masks[i] > 0.5 for i in range(len(masks))]
    else:
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        boolean_masks = []
        for box in boxes_xyxy:
            if tile_rgb is not None:
                m = _extract_feature_contour_mask(tile_rgb, box, tile_size)
            else:
                m = np.zeros((tile_size, tile_size), dtype=bool)
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(tile_size, x2), min(tile_size, y2)
                if x2 > x1 and y2 > y1:
                    m[y1:y2, x1:x2] = True
            boolean_masks.append(m)

    tile_conf = np.zeros((tile_size, tile_size), dtype=np.float32)
    tile_class = np.full((tile_size, tile_size), 255, dtype=np.uint8)

    for i in np.argsort(confs):
        if confs[i] < conf_threshold:
            continue
        m = boolean_masks[i]
        better = m & (confs[i] > tile_conf)
        tile_class[better] = cls_ids[i]
        tile_conf[better] = confs[i]

    tile_class = tile_class[:th, :tw]
    tile_conf = tile_conf[:th, :tw]

    global_conf_slice = conf_map[y:y + th, x:x + tw]
    global_class_slice = class_map[y:y + th, x:x + tw]
    win = tile_conf > global_conf_slice
    global_class_slice[win] = tile_class[win]
    global_conf_slice[win] = tile_conf[win]


def run_inference_on_large_image(model, path: str, conf: float = CONF_THRESHOLD, iou: float = IOU_THRESHOLD, out_dir: str = "outputs", progress_callback=None):
    """Execute memory-bounded windowed streaming inference on large ortho-mosaic imagery."""
    import rasterio

    src = None
    is_georeferenced = False
    crs = None
    transform = None
    try:
        src = rasterio.open(path)
        width, height = src.width, src.height
        crs = src.crs.to_string() if src.crs else None
        transform = list(src.transform)[:6]
        is_georeferenced = src.crs is not None
    except Exception:
        if src is not None:
            src.close()
        src = None
        with Image.open(path) as scout:
            width, height = scout.size

    os.makedirs(out_dir, exist_ok=True)
    run_id = str(uuid.uuid4())[:8]
    class_map_path = os.path.join(out_dir, f".scratch_class_{run_id}.dat")
    conf_map_path = os.path.join(out_dir, f".scratch_conf_{run_id}.dat")

    class_map = np.memmap(class_map_path, dtype=np.uint8, mode="w+", shape=(height, width))
    class_map[:] = 255
    conf_map = np.memmap(conf_map_path, dtype=np.float32, mode="w+", shape=(height, width))
    conf_map[:] = 0.0

    samples = []
    tile_count = 0
    windows = list(_iter_windows(width, height))
    total_tiles = len(windows)

    for x, y, tw, th in windows:
        tile_rgb = _read_tile(src, path, x, y, tw, th)

        results = model.predict(tile_rgb, conf=conf, iou=iou, task="segment", verbose=False)
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            res = results[0]

            if len(samples) < 50:
                if res.masks is not None:
                    ann_img = res.plot(boxes=False, masks=True)
                else:
                    ann_img = res.plot()
                _, buf = cv2.imencode(".jpg", ann_img)
                samples.append({
                    "filename": f"Segment_{y}_{x}",
                    "mask": base64.b64encode(buf).decode("utf-8"),
                    "detections": [res.names[int(c)] for c in res.boxes.cls.cpu().numpy()],
                    "confidence": float(np.mean(res.boxes.conf.cpu().numpy())),
                })

            _update_global_mask(class_map, conf_map, y, x, th, tw, TILE_SIZE, res, conf, tile_rgb=tile_rgb)

        tile_count += 1
        if progress_callback and total_tiles > 0:
            pct = 15 + int((tile_count / total_tiles) * 35)
            progress_callback(pct, f"AI_SCANNING_TILE_{tile_count}/{total_tiles}")

        if tile_count % 100 == 0:
            class_map.flush()
            conf_map.flush()
            gc.collect()

    class_map.flush()
    conf_map.flush()

    stats_pixels = {}
    for row_start in range(0, height, VECTORIZE_BLOCK_ROWS):
        row_end = min(row_start + VECTORIZE_BLOCK_ROWS, height)
        block = np.asarray(class_map[row_start:row_end, :])
        vals, counts = np.unique(block, return_counts=True)
        for v, c in zip(vals, counts):
            if v == 255:
                continue
            name = CLASS_NAMES[int(v)] if int(v) < len(CLASS_NAMES) else str(v)
            stats_pixels[name] = stats_pixels.get(name, 0) + int(c)

    if src is not None:
        src.close()

    meta = {
        "run_id": run_id,
        "class_map_path": class_map_path,
        "conf_map_path": conf_map_path,
        "width": width, "height": height,
        "crs": crs, "transform": transform,
        "is_georeferenced": is_georeferenced,
        "source_path": path,
    }
    return stats_pixels, samples, meta


def run_inference_single(model, img: np.ndarray):
    """Execute single image fragment inference."""
    img = np.ascontiguousarray(img)
    res = model.predict(img, task='segment', verbose=False)[0]
    for k, v in res.names.items():
        if "Vegitation" in v:
            res.names[k] = "Vegetation"

    detections_m, avg_conf = [], 0.0
    if res.boxes is not None:
        c_l, conf_l = res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()
        for i, c in enumerate(c_l):
            detections_m.append({"label": res.names[c], "confidence": float(conf_l[i])})
        if detections_m:
            avg_conf = float(np.mean([d['confidence'] for d in detections_m]))

    annotated_img_bgr = res.plot()
    img_b64 = base64.b64encode(cv2.imencode('.jpg', annotated_img_bgr)[1]).decode('utf-8')
    return None, img_b64, {"inference": 0}, detections_m, avg_conf, False


def build_overlay_preview(path: str, meta: dict, out_dir: str = "outputs", max_dim: int = 1600, alpha: float = ALPHA_BLEND) -> str:
    """Generate color-coded alpha-blended preview image in base64 encoding."""
    height, width = meta["height"], meta["width"]
    scale = min(1.0, max_dim / max(height, width))
    out_h, out_w = max(1, int(height * scale)), max(1, int(width * scale))

    class_map = np.memmap(meta["class_map_path"], dtype=np.uint8, mode="r", shape=(height, width))
    class_small = cv2.resize(np.asarray(class_map), (out_w, out_h), interpolation=cv2.INTER_NEAREST)

    base = None
    if meta.get("is_georeferenced"):
        try:
            import rasterio
            from rasterio.enums import Resampling
            with rasterio.open(path) as src:
                arr = src.read(out_shape=(src.count, out_h, out_w), resampling=Resampling.bilinear)
                arr = np.transpose(arr, (1, 2, 0))
                if arr.shape[2] == 1:
                    arr = np.repeat(arr, 3, axis=2)
                elif arr.shape[2] > 3:
                    arr = arr[:, :, :3]
                if arr.dtype != np.uint8:
                    arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                base = arr
        except Exception:
            base = None
    if base is None:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((out_w, out_h))
            base = cv2.resize(np.array(im), (out_w, out_h))

    overlay = base.copy()
    for class_id, color in enumerate(CLASS_COLORS):
        m = class_small == class_id
        if not m.any():
            continue
        overlay[m] = ((1 - alpha) * base[m] + alpha * np.array(color)).astype(np.uint8)

    _, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode("utf-8")


def vectorize_global_mask(meta: dict, out_dir: str = "outputs"):
    """Polygonize mask raster via Marching Squares and export GeoJSON & ESRI Shapefile."""
    import rasterio
    from rasterio.features import shapes as rio_shapes
    from affine import Affine
    import geopandas as gpd
    from shapely.geometry import shape as shp_shape

    height, width = meta["height"], meta["width"]
    class_map_path = meta["class_map_path"]
    if not os.path.exists(class_map_path):
        return None, None

    class_map = np.memmap(class_map_path, dtype=np.uint8, mode="r", shape=(height, width))
    full_transform = Affine(*meta["transform"]) if meta.get("transform") else Affine.identity()
    crs = meta.get("crs") or DEFAULT_CRS

    records = []
    for row_start in range(0, height, VECTORIZE_BLOCK_ROWS):
        row_end = min(row_start + VECTORIZE_BLOCK_ROWS, height)
        block = np.ascontiguousarray(class_map[row_start:row_end, :])
        mask = block != 255
        if not mask.any():
            continue
        block_transform = full_transform * Affine.translation(0, row_start)
        for geom, value in rio_shapes(block, mask=mask, transform=block_transform, connectivity=4):
            class_id = int(value)
            name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id)
            records.append({"class": name, "class_id": class_id, "geometry": shp_shape(geom)})

    run_id = meta["run_id"]
    del class_map
    for p in (meta["class_map_path"], meta["conf_map_path"]):
        try:
            os.remove(p)
        except OSError:
            pass

    if not records:
        return None, None

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)

    geojson_path = os.path.join(out_dir, f"mapping_{run_id}.geojson")
    gdf.to_file(geojson_path, driver="GeoJSON")

    shp_dir = os.path.join(out_dir, f"shapefile_{run_id}")
    os.makedirs(shp_dir, exist_ok=True)
    shp_path = os.path.join(shp_dir, f"geovision_{run_id}.shp")
    gdf.to_file(shp_path, driver="ESRI Shapefile")

    zip_path = os.path.join(out_dir, f"shapefile_{run_id}.zip")
    with zipfile.ZipFile(zip_path, "w") as zf:
        for fname in os.listdir(shp_dir):
            zf.write(os.path.join(shp_dir, fname), fname)
    shutil.rmtree(shp_dir)

    return geojson_path, zip_path


def export_tiles(path: str, tile_size: int = TILE_SIZE, out_dir: str = "outputs"):
    """Export raw image tile fragments into a downloadable ZIP bundle."""
    run_id, count = str(uuid.uuid4())[:6], 0
    run_dir = os.path.join(out_dir, f"run_{run_id}")
    os.makedirs(os.path.join(run_dir, "images"), exist_ok=True)

    src = None
    try:
        import rasterio
        src = rasterio.open(path)
        w, h = src.width, src.height
    except Exception:
        src = None
        with Image.open(path) as scout:
            w, h = scout.size

    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            tw, th = min(tile_size, w - x), min(tile_size, h - y)
            if src is not None:
                from rasterio.windows import Window
                arr = src.read(window=Window(x, y, tw, th), boundless=True, fill_value=0)
                arr = np.transpose(arr, (1, 2, 0))
                if arr.shape[2] == 1:
                    arr = np.repeat(arr, 3, axis=2)
                elif arr.shape[2] > 3:
                    arr = arr[:, :, :3]
                if arr.dtype != np.uint8:
                    arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                Image.fromarray(arr).save(os.path.join(run_dir, "images", f"tile_{y}_{x}.png"))
            else:
                with Image.open(path) as scout:
                    tile = scout.crop((x, y, x + tw, y + th))
                    tile.save(os.path.join(run_dir, "images", f"tile_{y}_{x}.png"))
            count += 1
            if count > MAX_EXPORT_TILES:
                break
        if count > MAX_EXPORT_TILES:
            break

    if src is not None:
        src.close()

    zip_p = os.path.join(out_dir, f"batch_{run_id}.zip")
    with zipfile.ZipFile(zip_p, 'w') as zf:
        for r, ds, fs in os.walk(run_dir):
            for f in fs:
                zf.write(os.path.join(r, f), os.path.relpath(os.path.join(r, f), run_dir))
    shutil.rmtree(run_dir)
    return zip_p, count
