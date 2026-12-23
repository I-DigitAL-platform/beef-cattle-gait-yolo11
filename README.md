# YOLO11 pose estimation and image-plane limb geometry in beef cattle

Luana Maria Benicio, Cody Ryan Dawson, Mamunur Rahman, Joshua C. McCann, Daniel Shike, and Isabella C. F. S. Condotta

[Archived release v1.0.0 (Zenodo DOI)](https://doi.org/10.5281/zenodo.25566543)

This repository accompanies a study of cattle detection, five-landmark pose estimation, and image-plane limb measurements in beef steers. The gait analysis used two frames per steer for 100 steers. Measurement agreement was evaluated in 20 held-out steers.

[Read the preprint on Research Square](https://www.researchsquare.com/article/rs-11117323/v1).

## Run the trained models

These notebooks load the study checkpoints, run inference on the example images, and save prediction overlays and YOLO-format labels.

| Task | Notebook |
| --- | --- |
| Cattle detection | [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/notebooks/gait_detection_inference.ipynb) · [View notebook](notebooks/gait_detection_inference.ipynb) |
| Five-landmark pose estimation | [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/notebooks/gait_pose_inference.ipynb) · [View notebook](notebooks/gait_pose_inference.ipynb) |

## Reproduce the analyses

Open a notebook in Colab and run its cells in order. The model evaluation notebook reads the prediction and reference files from this repository. The two gait notebooks include their numeric inputs.

| Step | Notebook | Analysis |
| --- | --- | --- |
| 1. Model evaluation | [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/notebooks/gait_model_evaluation.ipynb) · [View notebook](notebooks/gait_model_evaluation.ipynb) | Detection and pose average precision on 241 and 300 held-out test images, respectively |
| 2. Gait measurements | [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/notebooks/gait_trait_analysis.ipynb) · [View notebook](notebooks/gait_trait_analysis.ipynb) | Image-plane trait summaries for 100 steers and centimeter estimates for the depth-screened subsets |
| 3. Observer agreement | [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/notebooks/gait_observer_agreement.ipynb) · [View notebook](notebooks/gait_observer_agreement.ipynb) | Model–observer and observer–observer comparisons for 20 held-out steers |

## Additional pose analyses

The [pose analysis notebook](notebooks/gait_pose_analysis.ipynb) recalculates Table 2 and the paired crop comparison from de-identified inputs. It also presents the archived OKS sensitivity and frozen-checkpoint completeness results. [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/notebooks/gait_pose_analysis.ipynb).

The [pose audit script](scripts/gait_pose_audit.py) reruns the OKS and completeness checks using the full pose test set and its annotations. Detection mAP@50–95 was 0.9678 in the archived evaluation and 0.9679 in the saved-prediction replay.

## Train the models

The [training guide](scripts/TRAINING.md) provides commands for the selected detection and pose configurations and for the full hyperparameter searches. Training requires the original animal-level dataset partitions.

## Data and image examples

The [data directory](data/) contains 37 cattle detection images, 44 pose images, and 198 gait measurement frames. The [image manifest](data/image_manifest.csv) links the images to their study tasks and to the accompanying detection or pose annotations. Background regions were masked in 33 detection images to cover people and signs. The masks preserve image dimensions and cattle bounding-box coordinates.

The full held-out prediction and reference files in the data directory are used to recalculate the model evaluation metrics.

![Examples of cattle detection, pose estimation, and gait measurement frames](gait_image_examples.jpg)

## How to cite

If you use the dataset, annotations, trained models, or code, please cite the specific archived release you used and the [study preprint](https://www.researchsquare.com/article/rs-11117323/v1). The version-specific citation identifies the files used in your work.

## License and data reuse

The study code, notebook code, and trained YOLO11 checkpoints are distributed under the [GNU Affero General Public License v3.0](LICENSE). The checkpoints build on Ultralytics YOLO11 and retain the upstream license notices.

The cattle images, reference annotations, and image montage are distributed under [CC BY 4.0](data/LICENSE.md). See the data license for attribution guidance. The numeric inputs and evaluation tables are provided for study verification and have no separate reuse license specified here.
