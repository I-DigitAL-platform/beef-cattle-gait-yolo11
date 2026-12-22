"""Evaluate the frozen pose checkpoint on the existing test split."""
import argparse
import csv
import tempfile
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
import ultralytics
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("pose_root", type=Path)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--output", type=Path, default=Path("gait_pose_oks_audit.csv"))
parser.add_argument("--sigma", type=float)
parser.add_argument("--predict", action="store_true")
args = parser.parse_args()
assert ultralytics.__version__ == "8.4.102"
torch.set_num_threads(4)
root = args.pose_root.resolve()
images = {p.stem: p for p in (root/"images/test").iterdir() if p.suffix.lower() in {".png",".jpeg",".jpg"}}
labels = {p.stem:p for p in (root/"labels/test").glob("*.txt")}
assert images.keys()==labels.keys() and len(images)==300
for p in labels.values():
    values=np.loadtxt(p,ndmin=2)
    assert values.shape==(1,15) and values[0,0]==0 and np.all((0<=values[:,1:]) & (values[:,1:]<=1)), p
model=YOLO(str(args.checkpoint.resolve()))
summaries=[]
with tempfile.TemporaryDirectory() as scratch:
    for sigma in (() if args.predict else (args.sigma,) if args.sigma is not None else (.20,.10,.05,.025)):
        config=dict(path=str(root),train="images/train",val="images/val",test="images/test",names={0:"cattle"},kpt_shape=[5,2])
        if sigma!=.20:
            config["kpt_oks_sigmas"]=[sigma]*5
        yaml_path=Path(scratch)/f"pose_{sigma}.yaml"
        yaml_path.write_text(yaml.safe_dump(config),encoding="utf-8")
        metrics=model.val(data=str(yaml_path),split="test",imgsz=640,device="cpu",workers=0,batch=4,plots=False,verbose=False,project=scratch,name=f"sigma_{sigma}")
        row=dict(oks_sigma=sigma,test_images=len(images),pose_map50=float(metrics.pose.map50),pose_map50_95=float(metrics.pose.map),box_map50=float(metrics.box.map50),box_map50_95=float(metrics.box.map))
        summaries.append(row)
        with args.output.open("w",newline="",encoding="utf-8") as out:
            writer=csv.DictWriter(out,fieldnames=list(row));writer.writeheader();writer.writerows(summaries)
        print(row,flush=True)
if args.sigma is not None and not args.predict:
    raise SystemExit(0)
miss_images=absent_sets=absent_points=swaps=0
errors=[]
for result in model.predict(source=str(root/"images/test"),batch=4,imgsz=640,device="cpu",conf=.25,stream=True,verbose=False):
    image_id=Path(result.path).stem
    if result.boxes is None or len(result.boxes)==0:
        miss_images+=1
        continue
    if result.keypoints is None or result.keypoints.xy.shape[1]!=5:
        absent_sets+=1
        continue
    idx=int(result.boxes.conf.argmax())
    xy=result.keypoints.xy[idx].cpu().numpy()
    missing=(~np.isfinite(xy).all(axis=1))|((xy==0).all(axis=1))
    absent_points+=int(missing.sum())
    h,w=result.orig_shape
    gt=np.loadtxt(labels[image_id])[5:].reshape(5,2)*[w,h]
    distances=np.linalg.norm(xy-gt,axis=1)
    errors.extend(distances[~missing])
    if not missing[:2].any() and np.linalg.norm(xy[:2][::-1]-gt[:2],axis=1).sum()<distances[:2].sum():
        swaps+=1
print(dict(missed_images_conf_025=miss_images,missing_pose_sets=absent_sets,missing_points=absent_points,forehoof_reverse_order_flags=swaps,landmarks=len(errors),mean_px=float(np.mean(errors)),p95_px=float(np.quantile(errors,.95)),within_10_px=float(np.mean(np.array(errors)<=10))),flush=True)
