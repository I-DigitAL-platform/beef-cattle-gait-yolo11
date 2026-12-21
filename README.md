# YOLO11 pose estimation and image-plane limb geometry in beef cattle

This repository accompanies a study of cattle detection, five-landmark pose estimation, and image-plane limb measurements in beef steers. The three measurements were horizontal inter-forehoof separation and two projected angles of the left hind limb. The feature analysis used two images per steer for 100 steers. Feature agreement was evaluated in 20 held-out steers.

## Reproduce the model evaluation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/gait_model_evaluation.ipynb)

1. **Open the notebook.** Use the Colab button or [preview the notebook on GitHub](gait_model_evaluation.ipynb). 
2. **Load the evaluation inputs.** Run the setup and data cells. The notebook retrieves saved predictions, reference annotations, confidence scores, and validation match flags from a fixed repository revision.
3. **Recalculate detection and pose scores.** Run the detection cell for all 241 held-out images, then the pose cell for all 300 held-out images. Compare the results with the table below.

| Test metric | Archived mAP@50–95 | CPU rerun |
| --- | ---: | ---: |
| Cattle detection | 0.967814 | 0.967898 |
| Pose model, bounding boxes | 0.988101 | 0.988101 |
| Pose model, landmarks | 0.994960 | 0.994960 |

**Private review.** If the Colab link returns HTTP 403 and mentions OAuth app restrictions, an organization owner must approve the Google Colab OAuth app for direct opening from GitHub. If your organization permits manual notebook uploads to Colab, open the GitHub preview, download the individual `.ipynb` file, and use **File → Upload notebook** in Colab. The gait measurement and observer agreement notebooks include their numeric inputs. The model evaluation notebook also requires authorized read access to the private prediction archive when it runs.

## Reproduce the gait measurements and observer comparisons

| Step | Notebook | Results |
| --- | --- | --- |
| 1. Model evaluation | [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/gait_model_evaluation.ipynb) | Held-out detection and pose average precision |
| 2. Gait measurements | [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/gait_trait_analysis.ipynb) · [View on GitHub](gait_trait_analysis.ipynb) | Image-plane trait summaries for 100 steers and agreement for the depth-screened centimeter estimates |
| 3. Observer agreement | [Open in Colab](https://colab.research.google.com/github/I-DigitAL-platform/beef-cattle-gait-yolo11/blob/main/gait_observer_agreement.ipynb) · [View on GitHub](gait_observer_agreement.ipynb) | Model–observer and observer–observer comparisons for 20 held-out steers |

The gait measurement and observer agreement notebooks include the saved numeric inputs needed for their calculations. Run the cells from top to bottom.

## Image examples

![Reviewed examples of cattle detection, redacted detection, pose estimation, and gait measurement frames](gait_image_examples.jpg)

The approved collection has 37 cattle detection images (including 33 redacted examples), 44 pose images, and 198 gait measurement images. Redacted detection examples retain the original dimensions and bounding-box labels. The model scores above use the saved predictions from the full original test sets. [View the approved image collection on Box](https://uofi.app.box.com/file/2669705881571).

## Authors

Luana Maria Benicio, Cody Ryan Dawson, Mamunur Rahman, Joshua C. McCann, Daniel Shike, and Isabella C. F. S. Condotta

