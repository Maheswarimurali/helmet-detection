# Helmet Detection for Worksite Safety

An object detection system that detects whether workers are wearing safety helmets.
It detects two classes: `helmet` and `no_helmet`.

**Tech stack:** Python, Ultralytics YOLOv8n, OpenCV, Streamlit. Dataset: Kaggle Hard Hat Detection.

## Results

Fine-tuned YOLOv8n for 30 epochs (imgsz 640, batch 16) on a free Kaggle T4 GPU (about 17 minutes).

| Test set (500 images) | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| all | 0.916 | 0.868 | **0.924** | 0.619 |
| helmet | 0.927 | 0.896 | 0.948 | 0.637 |
| no_helmet | 0.906 | 0.840 | 0.900 | 0.601 |

The validation mAP@0.5 of the best checkpoint was 0.951. The test set was never used for training or checkpoint selection.

## Dataset

Kaggle "Hard Hat Detection" (andrewmvd/hard-hat-detection), Pascal VOC XML labels with `helmet`, `head` and `person`.
`prepare_dataset.py` maps `helmet` to `helmet` and `head` to `no_helmet`, ignores `person`, converts to YOLO format
and splits randomly 80/10/10 (4000 train, 500 val, 500 test, seed 42).

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Run the demo app

```bash
streamlit run app.py
```

Upload an image (png/jpg) or a short video (mp4/avi/mov). The app shows the output with bounding boxes and the
helmet / no-helmet counts. The trained weights are in `models/best.pt`.

## Run detection from the command line

```bash
python detect.py samples                 # first 10 images in a folder
python detect.py samples/some_image.png  # one image
python detect.py samples/test_video.mp4  # one video
```

Outputs are saved in `outputs/`.

## Reproduce the training (optional)

1. Download the dataset from Kaggle into `raw_data/` (`images/` and `annotations/`).
2. `python prepare_dataset.py` creates `dataset/` and `data.yaml`.
3. `python train.py` fine-tunes YOLOv8n. A GPU is strongly recommended. The reported model was trained on a Kaggle T4
   with the same scripts and different file paths.

## Limitations

- `no_helmet` has fewer training examples (597 vs 1902 boxes in validation) and lower recall (0.84).
- Small, distant or partly hidden heads are sometimes missed.
- The dataset contains many similar and augmented scenes, so performance on very different camera views may be lower.

## Author

Maheswari M L 
TNS Id : T160300631