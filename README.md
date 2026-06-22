# 🏨 Hotel Room Amenity Detector

An AI tool that checks whether a hotel listing's claimed amenities (TV, fridge,
sofa, bed, etc.) actually appear in the room photo, using a pretrained
object detection model (YOLOv8). Built as an MST project.

---

## 1. Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt
```

> The first time you run the app, YOLOv8 will automatically download its
> pretrained weights (`yolov8n.pt`, ~6MB). You need an internet connection
> for this one-time download only — after that it works offline.

## 2. Run the app

```bash
streamlit run app.py
```

This opens a browser window where you can:
1. Upload a hotel room photo
2. Select the amenities the listing claims to have
3. Click "Run Detection" to see what's actually visible + a match score

## 3. Project structure

```
hotel_amenity_detector/
├── app.py            # Streamlit UI - run this file
├── detector.py        # YOLOv8 detection logic
├── checklist.py       # Compares claimed vs detected amenities
├── requirements.txt   # Python dependencies
└── README.md
```

## 4. How it works (for your report/viva)

1. **Detection:** `detector.py` runs a pretrained YOLOv8 model (trained on
   the COCO dataset) on the uploaded photo. YOLOv8 already recognizes
   common room objects: TV, refrigerator, microwave, couch, bed, chair,
   oven, sink, clock, vase.
2. **Mapping:** Each detected object is mapped to a friendly "amenity name"
   (e.g. `couch` → "Sofa / Couch").
3. **Comparison:** `checklist.py` compares the list of claimed amenities
   against what was detected, and calculates what % match.
4. **UI:** `app.py` (Streamlit) ties it together — upload, select claims,
   show annotated image + checklist + match score.

## 5. Limitations (mention these honestly in your report - examiners like this)

- AC units, geysers/water heaters, and wardrobes are **not** in the
  standard COCO dataset, so the pretrained model can't detect them yet.
- Detection accuracy depends on photo angle, lighting, and whether the
  object is partially hidden.
- This checks "is the object visible in the photo", not "is it working".

## 6. Future Scope (for fine-tuning, if you want to extend this later)

To detect AC units, geysers, and wardrobes:
1. Collect ~100-150 hotel room photos containing these objects
2. Label them using [Roboflow](https://roboflow.com) (free tier, drag-and-drop)
3. Export the labeled dataset in YOLO format
4. Fine-tune with:
   ```python
   from ultralytics import YOLO
   model = YOLO("yolov8n.pt")
   model.train(data="path/to/data.yaml", epochs=50)
   ```
5. Swap `yolov8n.pt` in `detector.py` for your new fine-tuned weights file

## 7. Suggested report sections

- **Title:** AI-Based Hotel Room Amenity Verification System
- **Problem Statement:** Hotel listings sometimes misrepresent amenities;
  manual verification is slow and inconsistent.
- **Objective:** Use computer vision to automatically verify claimed
  amenities from room photos.
- **Tools & Technologies:** Python, YOLOv8 (Ultralytics), OpenCV/Pillow,
  Streamlit
- **Methodology:** Upload → Detect → Map to amenities → Compare against
  claims → Display match score
- **Results:** Include 2-3 screenshots showing detected objects with
  bounding boxes and the resulting checklist
- **Limitations & Future Scope:** see sections 5 and 6 above
- **Conclusion:** Summarize what was achieved and its real-world relevance
