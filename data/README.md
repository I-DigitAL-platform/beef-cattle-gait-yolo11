# Study data

`image_manifest.csv` identifies each image, its study task, and its annotation file where available. Background masking covers people and signs in selected detection images. Image dimensions and cattle bounding-box coordinates are preserved.

The [prediction and reference files](evaluation/) represent the complete held-out detection and pose sets. Use the [model evaluation notebook](../notebooks/gait_model_evaluation.ipynb) to recalculate average precision.
