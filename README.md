# YOLO11 pose estimation and image-plane limb geometry in beef cattle

This repository accompanies a study of cattle detection, five-landmark pose estimation, and image-plane limb measurements in beef steers. The three measurements were horizontal inter-forehoof separation and two projected angles of the left hind limb. The feature analysis used two images per steer for 100 steers. Feature agreement was evaluated in 20 held-out steers.

## Reproduce the model evaluation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/gait_model_evaluation.ipynb)

1. **Open the notebook.** Use the Colab button or [preview the notebook on GitHub](gait_model_evaluation.ipynb). During private review, connect your authorized GitHub account in Colab to open the notebook. The notebook describes how to give its runtime read-only access to the prediction records.
2. **Load the evaluation inputs.** Run the setup and data cells. The notebook retrieves saved predictions, reference annotations, confidence scores, and validation match flags from a fixed repository revision.
3. **Recalculate detection and pose scores.** Run the detection cell for all 241 held-out images, then the pose cell for all 300 held-out images. Compare the results with the table below.

| Test metric | Archived mAP@50–95 | CPU rerun |
| --- | ---: | ---: |
| Cattle detection | 0.967814 | 0.967898 |
| Pose model, bounding boxes | 0.988101 | 0.988101 |
| Pose model, landmarks | 0.994960 | 0.994960 |

## Image examples and gait measurements

The reviewed image collection includes cattle detection examples, pose examples, and frames used for gait measurements. Redacted detection examples retain the original image dimensions and bounding-box labels. The model scores above use saved predictions from the original held-out images.

The model evaluation notebook covers average precision. Reproducing the gait measurement and observer agreement tables requires the separate trait-analysis inputs and code. Horizontal inter-forehoof separation is reported in pixels for the full analysis and in centimeters for the depth-screened subsets.

## Authors

Luana Maria Benicio, Cody Ryan Dawson, Mamunur Rahman, Joshua C. McCann, Daniel Shike, and Isabella C. F. S. Condotta
