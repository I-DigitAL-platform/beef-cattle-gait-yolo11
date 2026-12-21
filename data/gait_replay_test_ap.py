"""Recalculate test AP from saved validator scores and match flags, without images."""
import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics.utils.metrics import ap_per_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    rows = [json.loads(line) for line in parser.parse_args().predictions.read_text().splitlines()]
    targets = np.concatenate([row['reference_class'] for row in rows])
    scores = np.concatenate([row['prediction_confidence'] for row in rows])
    classes = np.concatenate([row['prediction_class'] for row in rows])
    print(f'{len(rows)} test images; {len(scores)} predictions')
    for name, key in [('Box', 'box_matches'), ('Pose', 'pose_matches')]:
        if key not in rows[0]:
            continue
        matched = np.concatenate([np.asarray(row[key], dtype=bool).reshape(-1, 10) for row in rows])
        ap = ap_per_class(matched, scores, classes, targets, plot=False)[5]
        print(f'{name} mAP50={ap[:, 0].mean():.9f} mAP50–95={ap.mean():.9f}')


if __name__ == '__main__':
    main()
