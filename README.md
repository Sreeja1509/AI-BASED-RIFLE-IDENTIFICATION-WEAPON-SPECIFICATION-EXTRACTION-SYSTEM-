## AI-Based Rifle Identification & Weapon Specification Extraction

This project trains an **AI model** to identify rifles from images and then automatically **extracts weapon specifications** from `Dataset-2.csv`.

Your repo already contains:
- **YOLOv8 detection dataset**: `RSY.v3i.yolov8/` (train/valid/test + labels)
- **Weapon specs table**: `Dataset-2.csv`

### Setup (Windows / PowerShell)

Activate your venv:

```bash
.\venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Note: YOLOv8 requires PyTorch. If `pip install ultralytics` didn’t install the right Torch build for your GPU/CPU, install PyTorch from the official selector: `https://pytorch.org/get-started/locally/`.

### Train the Rifle Identification Model (YOLOv8)

```bash
python -m ml.train_yolo --data RSY.v3i.yolov8\data.yaml --model yolov8n.pt --imgsz 512 --epochs 50
```

The best weights will be saved under something like:
- `runs/detect/rifle-id/weights/best.pt`

### Predict + Extract Specifications

Run prediction on a single image:

```bash
python -m ml.predict_and_specs --weights runs\detect\rifle-id\weights\best.pt --source path\to\image.jpg
```

Run prediction on a folder of images:

```bash
python -m ml.predict_and_specs --weights runs\detect\rifle-id\weights\best.pt --source path\to\folder
```

Outputs:
- Annotated images: `outputs/annotated/`
- JSON report (predicted rifle + extracted specs): `outputs/predictions_with_specs.json`






