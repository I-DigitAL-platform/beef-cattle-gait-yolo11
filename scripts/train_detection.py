"""Train and evaluate the cattle detection model on the original animal-level splits."""

import argparse
from pathlib import Path
import time
import json
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset_root", type=Path, help="Task directory with images/ and labels/ splits.")
parser.add_argument("output_root", type=Path, help="Directory for training runs and evaluation outputs.")
parser.add_argument("--selected-only", action="store_true", help="Train only the reported configuration.")
args = parser.parse_args()

import pandas as pd
import torch
import yaml
from ultralytics import YOLO

DATASET_ROOT = args.dataset_root.resolve()
OUTPUT_ROOT = args.output_root.resolve()
for kind in ("images", "labels"):
    for split in ("train", "val", "test"):
        if not (DATASET_ROOT / kind / split).is_dir():
            parser.error(f"Missing dataset directory: {DATASET_ROOT / kind / split}")

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# YOLO11 detection model
BASE_MODEL = "yolo11n.pt"

# Frozen random seed used for reproducibility
SEED = 42

IMAGE_SIZE = 640
PATIENCE = 25

DEVICE = 0 if torch.cuda.is_available() else "cpu"

# ============================================================
# HYPERPARAMETER SEARCH
# ============================================================

BATCH_SIZES = [16, 32]

EPOCHS_LIST = [
    50,
    100,
]

LEARNING_RATES = [
    0.001,
    0.01,
]

OPTIMIZERS = [
    "Adam",
    "SGD",
]

SGD_MOMENTUM = 0.9

if args.selected_only:
    BATCH_SIZES = [16]
    EPOCHS_LIST = [50]
    LEARNING_RATES = [0.001]
    OPTIMIZERS = ["SGD"]



# ============================================================
# CREATE DATASET YAML
# ============================================================

DATA_YAML = OUTPUT_ROOT / "detection_dataset.yaml"

dataset_yaml = {
    "path": str(DATASET_ROOT.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {
        0: "cattle"
    }
}

with open(DATA_YAML, "w") as f:
    yaml.safe_dump(
        dataset_yaml,
        f,
        sort_keys=False
    )


# ============================================================
# VERIFY DATASET
# ============================================================

def count_files(folder, extensions):
    return sum(
        1
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in extensions
    )


def verify_dataset():

    print("\n" + "=" * 70)
    print("VERIFYING DETECTION DATASET")
    print("=" * 70)

    for split in ["train", "val", "test"]:

        image_folder = DATASET_ROOT / "images" / split
        label_folder = DATASET_ROOT / "labels" / split

        image_count = count_files(
            image_folder,
            {".jpg", ".jpeg", ".png"}
        )

        label_count = count_files(
            label_folder,
            {".txt"}
        )

        print(
            f"{split:5s}: "
            f"{image_count} images | "
            f"{label_count} labels"
        )

        if image_count != label_count:
            print(
                f"WARNING: {split} image/label counts "
                f"do not match."
            )


# ============================================================
# TUNING
# ============================================================

def tune_detection():

    results = []

    experiment_number = 0

    total_experiments = (
        len(BATCH_SIZES)
        * len(EPOCHS_LIST)
        * len(LEARNING_RATES)
        * len(OPTIMIZERS)
    )

    print("\n" + "=" * 70)
    print("PHASE 1 - DETECTION HYPERPARAMETER TUNING")
    print("TEST SET WILL NOT BE USED")
    print("=" * 70)

    for batch in BATCH_SIZES:

        for epochs in EPOCHS_LIST:

            for lr in LEARNING_RATES:

                for optimizer in OPTIMIZERS:

                    experiment_number += 1

                    config_name = (
                        f"det_"
                        f"b{batch}_"
                        f"e{epochs}_"
                        f"lr{lr}_"
                        f"{optimizer}"
                    )

                    if optimizer == "SGD":
                        config_name += (
                            f"_m{SGD_MOMENTUM}"
                        )

                    print("\n" + "-" * 70)
                    print(
                        f"Experiment "
                        f"{experiment_number}/"
                        f"{total_experiments}"
                    )
                    print(config_name)
                    print("-" * 70)

                    model = YOLO(BASE_MODEL)

                    start_time = time.time()

                    train_args = {
                        "data": str(DATA_YAML),
                        "epochs": epochs,
                        "batch": batch,
                        "imgsz": IMAGE_SIZE,
                        "device": DEVICE,
                        "patience": PATIENCE,
                        "optimizer": optimizer,
                        "lr0": lr,
                        "seed": SEED,
                        "deterministic": True,
                        "project": str(
                            OUTPUT_ROOT / "tuning_runs"
                        ),
                        "name": config_name,
                        "exist_ok": True,
                        "verbose": True,
                        "plots": True,
                        "save": True,
                        "val": True,
                    }

                    if optimizer == "SGD":
                        train_args["momentum"] = (
                            SGD_MOMENTUM
                        )

                    model.train(**train_args)

                    training_time = (
                        time.time() - start_time
                    )

                    # ------------------------------------------------
                    # IMPORTANT:
                    # Validation set only.
                    # Test set is NOT touched here.
                    # ------------------------------------------------

                    validation_metrics = model.val(
                        data=str(DATA_YAML),
                        split="val",
                        imgsz=IMAGE_SIZE,
                        batch=batch,
                        device=DEVICE,
                        verbose=False,
                    )

                    val_map50 = (
                        validation_metrics.box.map50
                    )

                    val_map50_95 = (
                        validation_metrics.box.map
                    )

                    run_directory = (
                        OUTPUT_ROOT
                        / "tuning_runs"
                        / config_name
                    )

                    best_weights = (
                        run_directory
                        / "weights"
                        / "best.pt"
                    )

                    results.append(
                        {
                            "Configuration":
                                config_name,
                            "Batch":
                                batch,
                            "Epochs":
                                epochs,
                            "Learning Rate":
                                lr,
                            "Optimizer":
                                optimizer,
                            "Momentum":
                                (
                                    SGD_MOMENTUM
                                    if optimizer == "SGD"
                                    else None
                                ),
                            "Validation mAP50":
                                float(val_map50),
                            "Validation mAP50-95":
                                float(val_map50_95),
                            "Training Time (s)":
                                round(
                                    training_time,
                                    2
                                ),
                            "Best Weights":
                                str(best_weights),
                        }
                    )

                    print(
                        f"Validation mAP50: "
                        f"{val_map50:.4f}"
                    )

                    print(
                        f"Validation mAP50-95: "
                        f"{val_map50_95:.4f}"
                    )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Validation mAP50-95",
        ascending=False
    )

    results_file = (
        OUTPUT_ROOT
        / "detection_validation_tuning.csv"
    )

    results_df.to_csv(
        results_file,
        index=False
    )

    print("\n" + "=" * 70)
    print("TUNING COMPLETE")
    print("=" * 70)

    print(
        results_df[
            [
                "Configuration",
                "Validation mAP50",
                "Validation mAP50-95"
            ]
        ].head(10)
    )

    return results_df


# ============================================================
# FINAL TEST
# ============================================================

def final_test(best_row):

    print("\n" + "=" * 70)
    print("PHASE 2 - FINAL HELD-OUT TEST")
    print("=" * 70)

    print(
        "The test set is now being evaluated "
        "for the FIRST and ONLY time."
    )

    best_weights = Path(
        best_row["Best Weights"]
    )

    if not best_weights.exists():
        raise FileNotFoundError(
            f"Best weights not found:\n"
            f"{best_weights}"
        )

    print(
        "\nSelected configuration:"
    )
    print(
        best_row["Configuration"]
    )

    print(
        f"Validation mAP50-95 = "
        f"{best_row['Validation mAP50-95']:.4f}"
    )

    final_model = YOLO(
        str(best_weights)
    )

    test_metrics = final_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        verbose=True,
        plots=True,
        project=str(
            OUTPUT_ROOT
            / "FINAL_TEST"
        ),
        name="detection_test",
    )

    test_map50 = (
        test_metrics.box.map50
    )

    test_map50_95 = (
        test_metrics.box.map
    )

    final_results = {
        "Model":
            "YOLO11n detection",
        "Selected Configuration":
            best_row["Configuration"],
        "Selection Criterion":
            "Highest validation mAP50-95",
        "Random Seed":
            SEED,
        "Validation mAP50":
            float(
                best_row[
                    "Validation mAP50"
                ]
            ),
        "Validation mAP50-95":
            float(
                best_row[
                    "Validation mAP50-95"
                ]
            ),
        "Test mAP50":
            float(test_map50),
        "Test mAP50-95":
            float(test_map50_95),
    }

    pd.DataFrame(
        [final_results]
    ).to_csv(
        OUTPUT_ROOT
        / "FINAL_detection_test_results.csv",
        index=False
    )

    with open(
        OUTPUT_ROOT
        / "FINAL_detection_test_results.json",
        "w"
    ) as f:

        json.dump(
            final_results,
            f,
            indent=4
        )

    # Copy selected weights into a clearly named location

    final_weight_folder = (
        OUTPUT_ROOT
        / "FINAL_MODEL"
    )

    final_weight_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        best_weights,
        final_weight_folder
        / "best_detection_animal_level.pt"
    )

    print("\nFINAL DETECTION RESULTS")
    print("-" * 50)

    print(
        f"Test mAP@50: "
        f"{test_map50:.4f}"
    )

    print(
        f"Test mAP@50-95: "
        f"{test_map50_95:.4f}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    verify_dataset()

    tuning_results = tune_detection()

    best_configuration = (
        tuning_results.iloc[0]
    )

    final_test(
        best_configuration
    )