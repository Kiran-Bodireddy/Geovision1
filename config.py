import os

MODEL_PATH = os.path.join("model", "best.pt")

# Exact 28-class list from model/best.pt and data.yaml
CLASS_NAMES = [
    "CC road",
    "Dry land-Barren",
    "Empty space",
    "Hut",
    "Kaccha road",
    "Main road",
    "Metal Road",
    "Parking Space",
    "Playground",
    "Roof Top House",
    "Roof Top with solar",
    "Sheet roof house",
    "Thar road",
    "Tilled Land -Empty-",
    "Tilled land - Fertile",
    "Trees",
    "Vegitation",
    "Water Body",
    "Water well",
    "Wet lands- on cultivation",
    "building",
    "car",
    "ccs",
    "emmpty",
    "kacca",
    "tili",
    "tilli",
    "vegita",
]

DISPLAY_NAMES = {
    "CC road": "Concrete Road",
    "Dry land-Barren": "Dry/Barren Land",
    "Empty space": "Open Space",
    "Hut": "Hut",
    "Kaccha road": "Unpaved Road",
    "Main road": "Main Highway",
    "Metal Road": "Tar Road",
    "Parking Space": "Parking Lot",
    "Playground": "Playground",
    "Roof Top House": "Rooftop House",
    "Roof Top with solar": "Solar Roof",
    "Sheet roof house": "Sheet Roof",
    "Thar road": "Paved Road",
    "Tilled Land -Empty-": "Tilled Land (Empty)",
    "Tilled land - Fertile": "Tilled Land (Fertile)",
    "Trees": "Trees",
    "Vegitation": "Vegetation",
    "Water Body": "Water Body",
    "Water well": "Well",
    "Wet lands- on cultivation": "Wetlands",
    "building": "Building",
    "car": "Car",
    "ccs": "CCS",
    "emmpty": "Empty",
    "kacca": "Kaccha Structure",
    "tili": "Tiled House",
    "tilli": "Tiled Structure",
    "vegita": "Vegetation Patch",
}

CLASS_COLORS = [
    (128, 128, 0),    # 0  CC Road
    (210, 180, 140),  # 1  Dry land
    (160, 160, 160),  # 2  Empty space
    (139, 69, 19),    # 3  Hut
    (165, 42, 42),    # 4  Kaccha road
    (255, 140, 0),    # 5  Main road
    (112, 128, 144),  # 6  Metal Road
    (70, 130, 180),   # 7  Parking Space
    (50, 205, 50),    # 8  Playground
    (220, 20, 60),    # 9  Roof Top House
    (255, 215, 0),    # 10 Solar Roof
    (220, 20, 60),    # 11 Sheet Roof
    (255, 165, 0),    # 12 Paved Road
    (194, 178, 128),  # 13 Tilled Empty
    (34, 139, 34),    # 14 Tilled Fertile
    (0, 100, 0),      # 15 Trees
    (50, 205, 50),    # 16 Vegetation
    (0, 105, 255),    # 17 Water Body
    (70, 130, 180),   # 18 Well
    (0, 206, 209),    # 19 Wetlands
    (255, 69, 0),     # 20 Building
    (148, 0, 211),    # 21 Car
    (128, 128, 128),  # 22 CCS
    (80, 80, 80),     # 23 Empty
    (205, 133, 63),   # 24 Kaccha
    (178, 34, 34),    # 25 Tiled
    (178, 34, 34),    # 26 Tilli
    (50, 205, 50),    # 27 Vegita
]

# Metrics from Colab run (runs/detect/train3 epoch 100)
METRICS = {
    "mAP50": 0.499,
    "mAP50-95": 0.393,
    "Precision": 0.609,
    "Recall": 0.436,
}

TRAINING_CONFIG = {
    "Model": "YOLOv8n-seg",
    "Epochs": 100,
    "Image Size": 512,
    "Batch Size": 16,
    "Dataset": "SVAMITVA v1 (Roboflow export)",
}

# Tile Pipeline Geometry
TILE_SIZE = 512
OVERLAP = 64
STRIDE = TILE_SIZE - OVERLAP

# Model Inference Thresholds
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
ALPHA_BLEND = 0.45

DEFAULT_CRS = "EPSG:4326"
MAX_EXPORT_TILES = 200
VECTORIZE_BLOCK_ROWS = 2048

