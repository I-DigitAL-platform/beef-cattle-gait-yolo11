"""Export the full post-processed test predictions used by the YOLO validator."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.models.yolo.pose.val import PoseValidator
from ultralytics.utils.metrics import ap_per_class


def plain(value):
    return value.detach().cpu().tolist() if torch.is_tensor(value) else np.asarray(value).tolist()


def export(task, root, model_file, out, batch_size):
    base = PoseValidator if task == 'pose' else DetectionValidator
    files = sorted(p for p in (root / 'images/test').iterdir()
                   if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    identifiers = {path.name: f'{task}-{i:04d}' for i, path in enumerate(files, 1)}
    records = []
    names_seen = []
    settings = {}

    class ExportValidator(base):
        def _process_batch(self, predictions, reference):
            matches = super()._process_batch(predictions, reference)
            filename = Path(reference['im_file']).name
            names_seen.append(filename)
            settings.update(conf=float(self.args.conf), iou=float(self.args.iou),
                            max_det=int(self.args.max_det), thresholds=plain(self.iouv))
            if task == 'pose':
                settings['oks_sigma'] = plain(self.sigma)
            record = {
                'image_id': identifiers[filename],
                'validator_image_hw': list(reference['imgsz']),
                'reference_class': plain(reference['cls']),
                'reference_xyxy': plain(reference['bboxes']),
                'prediction_class': plain(predictions['cls']),
                'prediction_confidence': plain(predictions['conf']),
                'prediction_xyxy': plain(predictions['bboxes']),
                'box_matches': plain(matches['tp']),
            }
            if task == 'pose':
                record.update(
                    reference_keypoints=plain(reference['keypoints']),
                    prediction_keypoints=plain(predictions['keypoints']),
                    pose_matches=plain(matches['tp_p']),
                )
            records.append(record)
            return matches

    dataset = dict(path=str(root), train='images/train', val='images/val',
                   test='images/test', names={0: 'cattle'})
    if task == 'pose':
        dataset['kpt_shape'] = [5, 2]
    with TemporaryDirectory() as tmp:
        config = Path(tmp) / 'dataset.yaml'
        config.write_text(yaml.safe_dump(dataset), encoding='utf-8')
        metrics = YOLO(str(model_file)).val(
            validator=ExportValidator, data=str(config), split='test', imgsz=640,
            device='cpu', workers=0, batch=batch_size, plots=False, verbose=False,
            project=tmp, name=task, save_json=False, conf=0.001,
        )
    assert len(records) == len(files) == len(set(names_seen)), (len(records), len(files))
    path = out / f'{task}_test_predictions_and_references.jsonl'
    with path.open('w', encoding='utf-8') as handle:
        for row in records:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    reloaded = [json.loads(line) for line in path.read_text().splitlines()]
    target = np.concatenate([np.asarray(r['reference_class']).reshape(-1) for r in reloaded])
    confidences = np.concatenate([r['prediction_confidence'] for r in reloaded])
    classes = np.concatenate([r['prediction_class'] for r in reloaded])
    summary = dict(task=task, test_images=len(files), predictions=len(confidences), batch=batch_size,
                   imgsz=640, ultralytics=ultralytics.__version__, torch=torch.__version__,
                   coordinate_system='validator letterboxed image, pixels', **settings)
    comparisons = [('box_matches', 'box', metrics.box)]
    if task == 'pose':
        comparisons.append(('pose_matches', 'pose', metrics.pose))
    for key, prefix, metric in comparisons:
        matched = np.concatenate([np.array(r[key], dtype=bool).reshape(-1, 10)
                                  for r in reloaded])
        aps = ap_per_class(matched, confidences, classes, target, plot=False)[5]
        computed = np.array([aps[:, 0].mean(), aps.mean()])
        np.testing.assert_allclose(computed, [metric.map50, metric.map], atol=1e-10, rtol=0)
        summary[f'{prefix}_map50'], summary[f'{prefix}_map50_95'] = computed.tolist()
    (out / f'{task}_metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['detection', 'pose'])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    if ultralytics.__version__ != '8.4.102':
        parser.error('Use the archived Ultralytics version 8.4.102.')
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.task, args.dataset.resolve(), args.checkpoint.resolve(), args.output, args.batch)


if __name__ == '__main__':
    main()
