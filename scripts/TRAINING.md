# Training the cattle detection and pose models

The scripts require Python, Ultralytics 8.4.102, pandas, and PyYAML. They use CUDA when available. Pass the path to the original animal-level dataset for each task. Each task directory contains `images/{train,val,test}` and `labels/{train,val,test}`. The scripts generate their dataset YAML files from that layout. The pose configuration uses five two-dimensional landmarks.

## Selected configurations

```bash
python -m pip install ultralytics==8.4.102 pandas pyyaml
python scripts/train_detection.py /path/to/DETECTION runs/detection --selected-only
python scripts/train_pose.py /path/to/POSE runs/pose --selected-only
```

Both configurations use seed 42, image size 640, and SGD with momentum 0.9. Detection starts from `yolo11n.pt` with batch size 16, 50 epochs, and initial learning rate 0.001. Pose starts from `yolo11n-pose.pt` with batch size 32, a 200-epoch limit, and initial learning rate 0.1.

Omit `--selected-only` to run the original hyperparameter search and select a checkpoint by validation mAP before evaluating it on the test split. The public image examples support inference. Training requires the original complete partitions.
