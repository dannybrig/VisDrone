"""
train.py
========================
Train a YOLOv8 model on the VisDrone2019-VID dataset.

Pipeline
--------
1. Convert VisDrone annotations  ->  YOLO-format .txt label files
   (one label file per frame, mirroring the image tree)
2. Write a dataset YAML that points Ultralytics at the prepared data
3. Fine-tune / train a YOLOv8 model using the Ultralytics `YOLO` API

Expected input layout
---------------------
    <DATASET_ROOT>/
    ├── sequences/
    │   ├── train/
    │   │   ├── uav0000013_00000_v/
    │   │   │   ├── 0000001.jpg
    │   │   │   └── ...
    │   │   └── ...
    │   └── val/
    │       └── ...
    └── annotations/
        ├── train/
        │   ├── uav0000013_00000_v.txt
        │   └── ...
        └── val/
            └── ...

Output layout (written next to DATASET_ROOT by default)
-------------------------------------------------------
    <OUTPUT_ROOT>/
    ├── images/
    │   ├── train/   (symlinks or copies of source frames)
    │   └── val/
    ├── labels/
    │   ├── train/   (YOLO-format .txt files)
    │   └── val/
    └── visdrone.yaml

Usage
-----
    # Minimal — uses all defaults
    python train_yolov8_visdrone.py --dataset-root /data/VisDrone2019-VID

    # Full control
    python train_yolov8_visdrone.py \\
        --dataset-root /data/VisDrone2019-VID \\
        --output-root  /data/VisDrone2019-VID-YOLO \\
        --model        yolov8m.pt \\
        --epochs       100 \\
        --imgsz        1280 \\
        --batch        8 \\
        --workers      8 \\
        --device       0 \\
        --project      runs/visdrone \\
        --name         yolov8m_exp1 \\
        --skip-convert          # if labels already exist

Dependencies
------------
    pip install ultralytics
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from collections import defaultdict

# ---------------------------------------------------------------------------
# VisDrone constants (from visdrone_vid_dataloader.py)
# ---------------------------------------------------------------------------

# VisDrone category id -> human label
# We drop category 0 (ignored) and 11 (others) and re-index to 0-based for YOLO
_RAW_CATEGORIES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}

# Map original VisDrone category id -> YOLO class index (0-based)
VISDRONE_TO_YOLO: dict[int, int] = {
    vid_id: yolo_id for yolo_id, vid_id in enumerate(sorted(_RAW_CATEGORIES))
}

# Ordered list of class names for the YAML file
CLASS_NAMES: list[str] = [_RAW_CATEGORIES[k] for k in sorted(_RAW_CATEGORIES)]
NUM_CLASSES: int = len(CLASS_NAMES)


# ---------------------------------------------------------------------------
# Annotation conversion helpers
# ---------------------------------------------------------------------------

def parse_visdrone_ann(ann_path: Path) -> dict[int, list[tuple]]:
    """
    Parse one VisDrone annotation file.

    Returns
    -------
    dict: frame_index (1-based) -> list of
          (bbox_left, bbox_top, bbox_width, bbox_height, score, category)
    """
    frames: dict[int, list] = defaultdict(list)
    with ann_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            frame_idx = int(parts[0])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            score    = int(parts[6])
            category = int(parts[7])
            frames[frame_idx].append((x, y, w, h, score, category))
    return dict(frames)


def xywh_to_yolo(x: float, y: float, w: float, h: float,
                 img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Convert absolute xywh (top-left origin) to YOLO normalised cx cy w h."""
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    # Clamp to [0, 1] to handle any annotation boundary overshoot
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    nw = max(0.0, min(1.0, nw))
    nh = max(0.0, min(1.0, nh))
    return cx, cy, nw, nh


def convert_split(
    seq_root: Path,
    ann_root: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    use_symlinks: bool = True,
    image_ext: str = ".jpg",
) -> int:
    """
    Convert one split (train or val).

    For each frame:
      - Creates a symlink (or copy) under out_img_dir
      - Writes a YOLO label .txt under out_lbl_dir

    Returns
    -------
    int: total number of frames processed
    """
    from PIL import Image as PILImage  # lazy import

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    total_frames = 0

    for ann_file in sorted(ann_root.glob("*.txt")):
        seq_name = ann_file.stem
        seq_dir  = seq_root / seq_name
        if not seq_dir.exists():
            print(f"  [WARN] sequence dir missing, skipping: {seq_dir}")
            continue

        ann_by_frame = parse_visdrone_ann(ann_file)
        frame_paths  = sorted(seq_dir.glob(f"*{image_ext}"))

        for img_path in frame_paths:
            frame_idx = int(img_path.stem)

            # --- image link / copy ---
            dest_name = f"{seq_name}__{img_path.name}"
            dest_img  = out_img_dir / dest_name

            if not dest_img.exists():
                if use_symlinks:
                    dest_img.symlink_to(img_path.resolve())
                else:
                    shutil.copy2(img_path, dest_img)

            # --- label file ---
            dest_lbl = out_lbl_dir / dest_name.replace(image_ext, ".txt")

            dets = ann_by_frame.get(frame_idx, [])
            valid_dets = [
                d for d in dets
                if d[4] == 1 and d[5] in VISDRONE_TO_YOLO  # score==1 & known category
            ]

            if not valid_dets:
                # YOLO expects an empty label file for background frames
                dest_lbl.touch()
                total_frames += 1
                continue

            # Need image dimensions for normalisation
            with PILImage.open(img_path) as pil_img:
                img_w, img_h = pil_img.size

            lines = []
            for (x, y, w, h, _score, cat) in valid_dets:
                yolo_cls = VISDRONE_TO_YOLO[cat]
                cx, cy, nw, nh = xywh_to_yolo(x, y, w, h, img_w, img_h)
                lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            dest_lbl.write_text("\n".join(lines) + "\n")
            total_frames += 1

    return total_frames


def prepare_dataset(
    dataset_root: Path,
    output_root: Path,
    splits: tuple[str, ...] = ("train", "val"),
    use_symlinks: bool = True,
    image_ext: str = ".jpg",
) -> Path:
    """
    Convert VisDrone VID splits to YOLO format and write visdrone.yaml.

    Returns
    -------
    Path: path to the generated .yaml file
    """
    print("=" * 60)
    print("  VisDrone -> YOLO conversion")
    print("=" * 60)

    split_img_dirs: dict[str, Path] = {}

    for split in splits:
        seq_root = dataset_root / "sequences" / split
        ann_root = dataset_root / "annotations" / split

        if not seq_root.exists() or not ann_root.exists():
            print(f"  [SKIP] {split} split not found under {dataset_root}")
            continue

        out_img = output_root / "images" / split
        out_lbl = output_root / "labels" / split

        print(f"\n  Converting '{split}' split ...")
        t0 = time.time()
        n = convert_split(seq_root, ann_root, out_img, out_lbl,
                          use_symlinks=use_symlinks, image_ext=image_ext)
        print(f"  Done: {n:,} frames in {time.time() - t0:.1f}s")
        split_img_dirs[split] = out_img

    # --- write YAML ---
    yaml_path = output_root / "visdrone.yaml"
    yaml_lines = [
        f"path: {output_root.resolve()}",
        f"train: images/train",
        f"val:   images/val",
        "",
        f"nc: {NUM_CLASSES}",
        f"names: {CLASS_NAMES}",
        "",
        "# VisDrone2019-VID — object detection in drone footage",
        "# Classes (0-based YOLO index):",
    ]
    for yolo_id, name in enumerate(CLASS_NAMES):
        yaml_lines.append(f"#   {yolo_id}: {name}")

    yaml_path.write_text("\n".join(yaml_lines) + "\n")
    print(f"\n  Dataset YAML written to: {yaml_path}")
    return yaml_path


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    yaml_path: Path,
    model_name: str = "yolov8s.pt",
    epochs: int = 100,
    imgsz: int = 1280,
    batch: int = 8,
    workers: int = 8,
    device: str = "0",
    project: str = "runs/visdrone",
    name: str = "yolov8_exp",
    lr0: float = 0.01,
    lrf: float = 0.01,
    warmup_epochs: int = 3,
    patience: int = 50,
    mosaic: float = 1.0,
    mixup: float = 0.15,
    copy_paste: float = 0.1,
    degrees: float = 0.0,
    scale: float = 0.5,
    fliplr: float = 0.5,
    resume: bool = False,
    amp: bool = True,
    exist_ok: bool = False,
):
    """
    Launch YOLOv8 training via the Ultralytics Python API.

    Hyperparameters are tuned with VisDrone in mind:
      - High imgsz (1280) to handle tiny objects in drone footage
      - Moderate augmentation (mosaic, mixup, copy-paste) helps small-object recall
      - Low degrees: aerial views have limited rotational variation
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit(
            "\n[ERROR] ultralytics is not installed.\n"
            "Install it with:  pip install ultralytics\n"
        )

    print("\n" + "=" * 60)
    print("  Starting YOLOv8 training")
    print("=" * 60)
    print(f"  Model   : {model_name}")
    print(f"  Data    : {yaml_path}")
    print(f"  Epochs  : {epochs}")
    print(f"  imgsz   : {imgsz}")
    print(f"  Batch   : {batch}")
    print(f"  Device  : {device}")
    print(f"  Project : {project}/{name}")
    print("=" * 60 + "\n")

    model = YOLO(model_name)

    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        project=project,
        name=name,
        # Optimiser
        lr0=lr0,
        lrf=lrf,
        warmup_epochs=warmup_epochs,
        # Early stopping
        patience=patience,
        # Augmentation — critical for tiny-object performance
        mosaic=mosaic,
        mixup=mixup,
        copy_paste=copy_paste,
        degrees=degrees,
        scale=scale,
        fliplr=fliplr,
        # Misc
        amp=amp,
        resume=resume,
        exist_ok=exist_ok,
        verbose=True,
    )

    return results


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate(yaml_path: Path, weights: str, imgsz: int = 1280,
             device: str = "0", split: str = "val"):
    """Run val on a trained checkpoint."""
    from ultralytics import YOLO
    model = YOLO(weights)
    metrics = model.val(
        data=str(yaml_path),
        imgsz=imgsz,
        device=device,
        split=split,
    )
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Train YOLOv8 on VisDrone2019-VID",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Data ---
    g = p.add_argument_group("Data")
    g.add_argument("--dataset-root", required=True,
                   help="Path to VisDrone2019-VID root (contains sequences/ and annotations/)")
    g.add_argument("--output-root", default=None,
                   help="Where to write YOLO-format data. Defaults to <dataset-root>-YOLO")
    g.add_argument("--splits", nargs="+", default=["train", "val"],
                   help="Dataset splits to prepare")
    g.add_argument("--image-ext", default=".jpg",
                   help="Image file extension")
    g.add_argument("--no-symlinks", action="store_true",
                   help="Copy frames instead of symlinking (slower, uses more disk)")
    g.add_argument("--skip-convert", action="store_true",
                   help="Skip annotation conversion if YOLO labels already exist")

    # --- Model ---
    g = p.add_argument_group("Model")
    g.add_argument("--model", default="yolov8s.pt",
                   help="YOLOv8 model variant or path to weights "
                        "(yolov8n/s/m/l/x.pt or a .pt checkpoint)")

    # --- Training ---
    g = p.add_argument_group("Training")
    g.add_argument("--epochs",         type=int,   default=100)
    g.add_argument("--imgsz",          type=int,   default=1280,
                   help="Input image size (both sides). 1280 recommended for tiny objects")
    g.add_argument("--batch",          type=int,   default=8,
                   help="Batch size (-1 for auto-batch)")
    g.add_argument("--workers",        type=int,   default=8)
    g.add_argument("--device",         default="0",
                   help="CUDA device(s) e.g. '0', '0,1', or 'cpu'")
    g.add_argument("--project",        default="runs/visdrone")
    g.add_argument("--name",           default="yolov8_exp")
    g.add_argument("--lr0",            type=float, default=0.01)
    g.add_argument("--lrf",            type=float, default=0.01)
    g.add_argument("--warmup-epochs",  type=int,   default=3)
    g.add_argument("--patience",       type=int,   default=50)
    g.add_argument("--mosaic",         type=float, default=1.0)
    g.add_argument("--mixup",          type=float, default=0.15)
    g.add_argument("--copy-paste",     type=float, default=0.1)
    g.add_argument("--degrees",        type=float, default=0.0)
    g.add_argument("--scale",          type=float, default=0.5)
    g.add_argument("--fliplr",         type=float, default=0.5)
    g.add_argument("--no-amp",         action="store_true",
                   help="Disable automatic mixed precision")
    g.add_argument("--resume",         action="store_true",
                   help="Resume training from last checkpoint")
    g.add_argument("--exist-ok",       action="store_true",
                   help="Allow overwriting an existing run directory")

    # --- Eval only ---
    g = p.add_argument_group("Eval only")
    g.add_argument("--eval-only",      action="store_true",
                   help="Skip training and only run validation")
    g.add_argument("--weights",        default=None,
                   help="Path to checkpoint for --eval-only")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_root  = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else dataset_root.parent / (dataset_root.name + "-YOLO")
    )

    # ---- Step 1: convert annotations ----
    yaml_path = output_root / "visdrone.yaml"

    if args.skip_convert and yaml_path.exists():
        print(f"[INFO] Skipping conversion. Using existing YAML: {yaml_path}")
    else:
        yaml_path = prepare_dataset(
            dataset_root=dataset_root,
            output_root=output_root,
            splits=tuple(args.splits),
            use_symlinks=not args.no_symlinks,
            image_ext=args.image_ext,
        )

    # ---- Step 2: train or eval ----
    if args.eval_only:
        if not args.weights:
            sys.exit("[ERROR] --eval-only requires --weights <checkpoint.pt>")
        print("\n[INFO] Evaluation mode")
        metrics = evaluate(yaml_path, args.weights, imgsz=args.imgsz, device=args.device)
        print(metrics)
    else:
        results = train(
            yaml_path=yaml_path,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=args.project,
            name=args.name,
            lr0=args.lr0,
            lrf=args.lrf,
            warmup_epochs=args.warmup_epochs,
            patience=args.patience,
            mosaic=args.mosaic,
            mixup=args.mixup,
            copy_paste=args.copy_paste,
            degrees=args.degrees,
            scale=args.scale,
            fliplr=args.fliplr,
            amp=not args.no_amp,
            resume=args.resume,
            exist_ok=args.exist_ok,
        )

        # Print summary metrics
        print("\n" + "=" * 60)
        print("  Training complete")
        print("=" * 60)
        best_ckpt = Path(args.project) / args.name / "weights" / "best.pt"
        if best_ckpt.exists():
            print(f"  Best checkpoint: {best_ckpt}")
        print("  To evaluate:")
        print(f"    python {Path(__file__).name} \\")
        print(f"      --dataset-root {dataset_root} \\")
        print(f"      --skip-convert \\")
        print(f"      --eval-only \\")
        print(f"      --weights {best_ckpt}")


if __name__ == "__main__":
    main()