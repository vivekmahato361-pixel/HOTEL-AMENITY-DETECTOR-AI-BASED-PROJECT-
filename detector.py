"""
Hotel Room Amenity Detector
----------------------------
Uses a pretrained YOLOv8 model to detect common room objects/amenities
in a hotel room photo. No training required - works out of the box.

COCO classes covered (these are built into YOLOv8 already):
- tv
- refrigerator (fridge)
- microwave
- couch (sofa)
- bed
- chair
- oven
- sink
- clock
- vase

Hotel-specific items NOT in COCO (AC unit, geyser/water heater, wardrobe)
need a small custom-trained add-on model -> see README.md "Future Scope".
"""

from ultralytics import YOLO
from PIL import Image
import numpy as np

# Map COCO class names -> friendly amenity names shown to the user
AMENITY_MAP = {
    "tv": "Television",
    "refrigerator": "Refrigerator / Mini-fridge",
    "microwave": "Microwave",
    "couch": "Sofa / Couch",
    "bed": "Bed",
    "chair": "Chair",
    "oven": "Oven",
    "sink": "Sink",
    "clock": "Clock",
    "vase": "Decor (Vase)",
}

# Detections below this confidence are ignored (reduces false positives)
CONFIDENCE_THRESHOLD = 0.35

_model = None


def load_model(weights: str = "yolov8n.pt") -> YOLO:
    """
    Loads the YOLOv8 model once and caches it for reuse.

    'yolov8n.pt' (nano) is the smallest/fastest pretrained checkpoint.
    It downloads automatically the first time you run this -
    you need an internet connection for that one-time download only.
    """
    global _model
    if _model is None:
        _model = YOLO(weights)
    return _model


def detect_amenities(image: Image.Image):
    """
    Runs object detection on a single room photo.

    Args:
        image: a PIL Image (e.g. opened from an uploaded file)

    Returns:
        annotated_image (PIL.Image): the photo with bounding boxes drawn on it
        detected (dict): {friendly_amenity_name: confidence_score (0-1)}
    """
    model = load_model()
    results = model(np.array(image), verbose=False)[0]

    detected = {}
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[cls_id]

        if conf < CONFIDENCE_THRESHOLD:
            continue

        if class_name in AMENITY_MAP:
            friendly_name = AMENITY_MAP[class_name]
            # If the same amenity is detected more than once, keep the highest confidence
            if friendly_name not in detected or conf > detected[friendly_name]:
                detected[friendly_name] = conf

    annotated_image = Image.fromarray(results.plot())
    return annotated_image, detected
