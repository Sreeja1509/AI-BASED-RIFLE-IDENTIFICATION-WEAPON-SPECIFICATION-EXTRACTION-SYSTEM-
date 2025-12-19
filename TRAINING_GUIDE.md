# Training Guide - Rifle Identification Model

This guide explains how to train the YOLOv8 model using your JSON and CSV datasets.

## Overview

The training system integrates:
- **JSON Database**: `firearm_specs_detailed.json` - Structured firearm specifications
- **CSV Database**: `Dataset-2.csv` - Detailed firearm database with additional metrics
- **YOLOv8 Dataset**: `RSY.v3i.yolov8/` - Image dataset with annotations

## Setup

1. **Activate your virtual environment**:
   ```powershell
   .\venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

## Training the Model

### Basic Training

Train with default settings:
```powershell
python -m ml.train_yolo --data RSY.v3i.yolov8\data.yaml --model yolov8n.pt --epochs 50
```

### Advanced Training Options

```powershell
python -m ml.train_yolo `
    --data RSY.v3i.yolov8\data.yaml `
    --model yolov8n.pt `
    --imgsz 512 `
    --epochs 100 `
    --batch 32 `
    --device cuda `
    --name rifle-detection-v1
```

### Parameters

- `--data`: Path to data.yaml file (required)
- `--model`: Pretrained model path or name (default: `yolov8n.pt`)
  - Options: `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`
- `--imgsz`: Image size for training (default: 512)
- `--epochs`: Number of training epochs (default: 50)
- `--batch`: Batch size (default: 16)
- `--device`: Device to use - `cuda`, `cpu`, or `mps` (default: auto-detect)
- `--project`: Project directory name (default: `runs/detect`)
- `--name`: Experiment name (default: `rifle-id`)
- `--json-db`: Path to JSON database (default: `firearm_specs_detailed.json`)
- `--csv-db`: Path to CSV database (default: `Dataset-2.csv`)

## What Happens During Training

1. **Data Loading**: The script loads both JSON and CSV databases
2. **Database Merging**: Creates a unified specifications database (`firearm_specs_merged.json`)
3. **Model Training**: Trains YOLOv8 on your image dataset
4. **Model Saving**: Saves best and last model weights
5. **Metadata Saving**: Saves training configuration and paths

## Output Files

After training, you'll find:

- **Best Model**: `runs/detect/rifle-id/weights/best.pt`
- **Last Model**: `runs/detect/rifle-id/weights/last.pt`
- **Training Metadata**: `runs/detect/rifle-id/training_metadata.json`
- **Merged Specs DB**: `firearm_specs_merged.json` (in project root)

## Using the Trained Model

### Single Image Prediction

```powershell
python -m ml.predict_and_specs `
    --weights runs\detect\rifle-id\weights\best.pt `
    --source path\to\image.jpg
```

### Batch Prediction (Directory)

```powershell
python -m ml.predict_and_specs `
    --weights runs\detect\rifle-id\weights\best.pt `
    --source path\to\images\folder
```

### Prediction Outputs

- **Annotated Images**: `outputs/annotated/`
- **Predictions JSON**: `outputs/predictions_with_specs.json`

The JSON file contains:
- Detected rifle classes
- Confidence scores
- Bounding boxes
- Extracted specifications from JSON and CSV databases

## Model Selection

Choose the model size based on your needs:

- **yolov8n.pt**: Nano - Fastest, smallest (best for real-time)
- **yolov8s.pt**: Small - Good balance
- **yolov8m.pt**: Medium - Better accuracy
- **yolov8l.pt**: Large - High accuracy
- **yolov8x.pt**: Extra Large - Best accuracy (slowest)

## Troubleshooting

### CUDA Out of Memory
- Reduce batch size: `--batch 8` or `--batch 4`
- Reduce image size: `--imgsz 416` or `--imgsz 320`
- Use smaller model: `--model yolov8n.pt`

### Slow Training
- Use GPU: `--device cuda`
- Increase batch size (if memory allows)
- Use smaller model or image size

### Missing Files
- Ensure `firearm_specs_detailed.json` and `Dataset-2.csv` are in the project root
- Verify `RSY.v3i.yolov8/data.yaml` exists and points to correct paths

## Example Training Session

```powershell
# Activate environment
.\venv\Scripts\activate

# Train model
python -m ml.train_yolo `
    --data RSY.v3i.yolov8\data.yaml `
    --model yolov8n.pt `
    --imgsz 512 `
    --epochs 50 `
    --batch 16 `
    --name my-rifle-model

# Test prediction
python -m ml.predict_and_specs `
    --weights runs\detect\my-rifle-model\weights\best.pt `
    --source Rifle_Identification_Images
```

## Next Steps

After training:
1. Evaluate model performance using validation metrics
2. Test on new images
3. Fine-tune hyperparameters if needed
4. Deploy the model for production use


