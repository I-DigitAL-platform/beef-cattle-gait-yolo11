# YOLO11 pose estimation and image-plane limb geometry in beef cattle

This repository accompanies a study of cattle detection, five-landmark pose estimation, and image-plane limb measurements in beef steers. The three measurements were horizontal inter-forehoof separation and two projected angles of the left hind limb. The feature analysis used two selected images per steer for 100 steers. Feature agreement was evaluated in 20 held-out steers.

## Held-out test results

[Download the verified prediction package](gait_test_predictions_verified.zip). It contains one record per test image for all 241 detection images and 300 pose images, including reference annotations, predicted coordinates, confidence scores, and the validator's match flags. It also includes a de-identified split manifest, evaluation settings, and a comparison of archived and rerun scores.

| Test metric | Archived mAP@50–95 | CPU rerun |
| --- | ---: | ---: |
| Cattle detection | 0.967814 | 0.967898 |
| Pose model, bounding boxes | 0.988101 | 0.988101 |
| Pose model, landmarks | 0.994960 | 0.994960 |

## Recalculate average precision

Extract the ZIP and run these commands from the extracted directory's parent. The replay was verified with Python 3.12 and Ultralytics 8.4.102.

```bash
python -m pip install ultralytics==8.4.102
cd gait_test_predictions
python gait_replay_test_ap.py detection_test_predictions_and_references.jsonl
python gait_replay_test_ap.py pose_test_predictions_and_references.jsonl
```

The replay computes AP from the saved confidence scores, reference classes, and match flags. The package also includes the export script for rerunning validation with the test images and checkpoints. The package contains no images or source filenames.

## Authors

Luana Maria Benicio, Cody Ryan Dawson, Mamunur Rahman, Joshua C. McCann, Daniel Shike, and Isabella C. F. S. Condotta
