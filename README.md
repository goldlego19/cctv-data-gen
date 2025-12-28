# cctv-data-gen

Generate CCTV-style traffic videos and labels for training detection/classification models (e.g., YOLOv11n) using CARLA. Includes:
- Synthetic CCTV footage from fixed cameras.
- Collision sensors to log accident timestamps (start/end).
- Optional candidate box generation using YOLO + DeepSORT for semi-automatic labeling.
- YOLO configs for detection and classification.

## Prerequisites
- CARLA 0.9.13+ installed and server running:
  - Windows: `CarlaUE4.exe -quality-level=Epic -fps=30`
  - Linux/macOS: `./CarlaUE4.sh -quality-level=Epic -benchmark -fps=30`
- Python 3.10+:
  ```
  pip install -r requirements.txt
  ```

## Quick start
1) Generate synthetic episodes:
```
python scripts/generate_cctv_videos.py --episodes 10 --out_root data/synth --map Town03 --duration 20 --fps 30
```

2) Optional: propose accident candidates (overlapping tracked vehicles) per episode:
```
python tools/auto_candidates.py --frames_dir data/synth/episode_00000/images --out_json annotations/episode_00000_candidates.json
```

3) Human review (Label Studio/CVAT), then convert reviewed boxes to YOLO labels:
```
python tools/review_to_yolo.py --review_json annotations/review.json --labels_root data/yolo/labels/train
```

4) Train YOLOv11n (detection):
```
yolo task=detect mode=train model=yolov11n.pt data=data/dataset.yaml imgsz=640 epochs=100 batch=16
```

Or classification if you only have accident vs normal frames:
```
yolo task=classify mode=train model=yolov11n-cls.pt data=data/classify.yaml imgsz=224 epochs=50
```

## Layout
```
cctv-data-gen/
  scripts/
  tools/
  docs/
  data/
    synth/episode_00000/images/*.jpg
    yolo/
      images/train|val|test
      labels/train|val|test
    dataset.yaml
    classify.yaml
  annotations/
  requirements.txt
```

## Notes
- Accidents: defined by CARLA collision sensors; anomaly_start/anomaly_end stored per episode in metadata.json.
- Scale: set `--episodes 1000` and run overnight; see docs for performance tips and ETA estimates.
- Licensing: synthetic data is fine; for real CCTV, confirm rights to use/process.