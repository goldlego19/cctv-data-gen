# CARLA CCTV Dataset Generation

## Server
Start CARLA:
- Windows: `CarlaUE4.exe -quality-level=Epic -fps=30`
- Linux/macOS: `./CarlaUE4.sh -quality-level=Epic -benchmark -fps=30`

## Generate episodes
```
python scripts/generate_cctv_videos.py --episodes 50 --out_root data/synth --map Town03 --duration 20 --fps 30
```
Each `episode_xxxxx/` contains:
- `images/*.jpg`
- `metadata.json` with `fps`, `num_frames`, `anomaly_start`, `anomaly_end`, and collisions.

## Labeling options
- Detection: run `tools/auto_candidates.py` to propose union boxes, review in a labeling tool, then `tools/review_to_yolo.py` to write YOLO labels.
- Classification: organize frames into `normal` vs `accident` using metadata anomaly frames, then train with `data/classify.yaml`.

## Train YOLO
Detection:
```
yolo task=detect mode=train model=yolov11n.pt data=data/dataset.yaml imgsz=640 epochs=100
```
Classification:
```
yolo task=classify mode=train model=yolov11n-cls.pt data=data/classify.yaml imgsz=224 epochs=50
```

## Performance tips
- Lower resolution/FPS to speed up generation.
- Encode to MP4 after generation to save disk space.
- Measure ticks per second (tps) in the generator logs to estimate time for 1000 episodes.