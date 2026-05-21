"""
VisDrone2019-VID Dataset Loader for Object Detection in Videos

Dataset structure expected:
    root/
    ├── sequences/          # video sequences (one folder per video)
    │   ├── uav0000013_00000_v/
    │   │   ├── 0000001.jpg
    │   │   ├── 0000002.jpg
    │   │   └── ...
    │   └── ...
    └── annotations/        # per-sequence annotation files
        ├── uav0000013_00000_v.txt
        └── ...

Annotation format (one line per detection):
    frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height,
    score, object_category, truncation, occlusion
`
    object_category:
        0: ignored regions   1: pedestrian     2: people
        3: bicycle           4: car            5: van
        6: truck             7: tricycle       8: awning-tricycle
        9: bus              10: motor         11: others

    score:  0 = ignored,  1 = valid
    truncation: 0 = no truncation, 1 = partial truncation
    occlusion:  0 = no occlusion,  1 = partial, 2 = heavy
"""

import os
import glob
from pathlib import Path
from collections import defaultdict
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CATEGORY_NAMES = {
    0: "ignored",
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
    11: "others",
}

# Categories typically used for training (excludes ignored/others)
VALID_CATEGORIES = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}


# ---------------------------------------------------------------------------
# Annotation parser
# ---------------------------------------------------------------------------

def parse_annotation_file(ann_path: str) -> dict[int, list[dict]]:
    """
    Parse a VisDrone annotation .txt file.

    Returns
    -------
    dict mapping frame_index (1-based int) -> list of detection dicts:
        {
            "target_id":  int,
            "bbox":       [x, y, w, h]  (floats, pixel coords),
            "score":      int  (0=ignore, 1=valid),
            "category":   int,
            "truncation": int,
            "occlusion":  int,
        }
    """
    annotations: dict[int, list[dict]] = defaultdict(list)

    with open(ann_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 10:
                continue

            frame_idx   = int(parts[0])
            target_id   = int(parts[1])
            x, y, w, h  = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            score       = int(parts[6])
            category    = int(parts[7])
            truncation  = int(parts[8])
            occlusion   = int(parts[9])

            annotations[frame_idx].append({
                "target_id":  target_id,
                "bbox":       [x, y, w, h],
                "score":      score,
                "category":   category,
                "truncation": truncation,
                "occlusion":  occlusion,
            })

    return dict(annotations)


# ---------------------------------------------------------------------------
# Frame-level Dataset  (one sample = one frame)
# ---------------------------------------------------------------------------

class VisDroneVIDFrameDataset(Dataset):
    """
    Returns one frame at a time, along with its annotations.

    Parameters
    ----------
    root : str
        Path to dataset root containing ``sequences/`` and ``annotations/``.
    split : str
        One of ``"train"``, ``"val"``, ``"test"`` or ``None`` (loads everything).
        When not None, the loader looks for subdirectory
        ``sequences/<split>/`` and ``annotations/<split>/``.
    transform : callable, optional
        Transform applied to the PIL image before returning.
    filter_ignored : bool
        If True (default), drop detections where score == 0.
    valid_categories : set[int] | None
        If given, only keep detections whose category is in this set.
    image_ext : str
        Image file extension (default ``".jpg"``).
    """

    def __init__(
        self,
        root: str,
        split: Optional[str] = None,
        transform: Optional[Callable] = None,
        filter_ignored: bool = True,
        valid_categories: Optional[set] = None,
        image_ext: str = ".jpg",
    ):
        self.root = Path(root)
        self.transform = transform
        self.filter_ignored = filter_ignored
        self.valid_categories = valid_categories
        self.image_ext = image_ext

        seq_root = self.root / "sequences" / split if split else self.root / "sequences"
        ann_root = self.root / "annotations" / split if split else self.root / "annotations"

        if not seq_root.exists():
            raise FileNotFoundError(f"Sequences directory not found: {seq_root}")
        if not ann_root.exists():
            raise FileNotFoundError(f"Annotations directory not found: {ann_root}")

        # Build flat list of (image_path, annotation_list) for every frame
        self.samples: list[tuple[Path, list[dict]]] = []

        for ann_file in sorted(ann_root.glob("*.txt")):
            seq_name = ann_file.stem
            seq_dir  = seq_root / seq_name

            if not seq_dir.exists():
                continue  # annotation without matching frames – skip

            ann_by_frame = parse_annotation_file(str(ann_file))

            frame_paths = sorted(seq_dir.glob(f"*{image_ext}"))
            for img_path in frame_paths:
                # VisDrone frame indices are 1-based integers encoded in filename
                frame_idx = int(img_path.stem)
                dets = ann_by_frame.get(frame_idx, [])
                dets = self._filter(dets)
                self.samples.append((img_path, dets))

    # ------------------------------------------------------------------
    def _filter(self, dets: list[dict]) -> list[dict]:
        if self.filter_ignored:
            dets = [d for d in dets if d["score"] == 1]
        if self.valid_categories is not None:
            dets = [d for d in dets if d["category"] in self.valid_categories]
        return dets

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        img_path, dets = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = TF.to_tensor(image)  # [C, H, W], float32 in [0, 1]

        target = self._build_target(dets, img_path)
        return image, target

    # ------------------------------------------------------------------
    @staticmethod
    def _build_target(dets: list[dict], img_path: Path) -> dict:
        """
        Returns a dict compatible with torchvision detection models:
            boxes      : FloatTensor[N, 4]  (x1, y1, x2, y2)
            labels     : Int64Tensor[N]
            target_ids : Int64Tensor[N]
            image_path : str
        """
        if not dets:
            return {
                "boxes":      torch.zeros((0, 4), dtype=torch.float32),
                "labels":     torch.zeros((0,),   dtype=torch.int64),
                "target_ids": torch.zeros((0,),   dtype=torch.int64),
                "image_path": str(img_path),
            }

        boxes, labels, target_ids = [], [], []
        for d in dets:
            x, y, w, h = d["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(d["category"])
            target_ids.append(d["target_id"])

        return {
            "boxes":      torch.tensor(boxes,      dtype=torch.float32),
            "labels":     torch.tensor(labels,     dtype=torch.int64),
            "target_ids": torch.tensor(target_ids, dtype=torch.int64),
            "image_path": str(img_path),
        }


# ---------------------------------------------------------------------------
# Clip-level Dataset  (one sample = a temporal clip of T frames)
# ---------------------------------------------------------------------------

class VisDroneVIDClipDataset(Dataset):
    """
    Returns a temporal clip of ``clip_len`` consecutive frames from the same
    video sequence, plus per-frame annotations.

    Parameters
    ----------
    root : str
        Dataset root (same structure as ``VisDroneVIDFrameDataset``).
    clip_len : int
        Number of frames per clip.
    stride : int
        Step between the start frames of consecutive clips (default 1).
    split : str | None
        Dataset split sub-folder (``"train"``, ``"val"``, ``"test"``).
    transform : callable | None
        Applied independently to each frame's PIL image.
    filter_ignored : bool
        Drop detections where score == 0.
    valid_categories : set[int] | None
        Category filter; ``None`` keeps all.
    image_ext : str
        Image extension (default ``".jpg"``).
    """

    def __init__(
        self,
        root: str,
        clip_len: int = 8,
        stride: int = 1,
        split: Optional[str] = None,
        transform: Optional[Callable] = None,
        filter_ignored: bool = True,
        valid_categories: Optional[set] = None,
        image_ext: str = ".jpg",
    ):
        self.clip_len   = clip_len
        self.transform  = transform
        self.filter_ignored  = filter_ignored
        self.valid_categories = valid_categories
        self.image_ext  = image_ext

        root_path = Path(root)
        seq_root  = root_path / "sequences" / split if split else root_path / "sequences"
        ann_root  = root_path / "annotations" / split if split else root_path / "annotations"

        if not seq_root.exists():
            raise FileNotFoundError(f"Sequences directory not found: {seq_root}")
        if not ann_root.exists():
            raise FileNotFoundError(f"Annotations directory not found: {ann_root}")

        # clips[i] = list of (img_path, dets) for clip_len frames
        self.clips: list[list[tuple[Path, list[dict]]]] = []

        for ann_file in sorted(ann_root.glob("*.txt")):
            seq_name = ann_file.stem
            seq_dir  = seq_root / seq_name
            if not seq_dir.exists():
                continue

            ann_by_frame = parse_annotation_file(str(ann_file))
            frame_paths  = sorted(seq_dir.glob(f"*{image_ext}"))

            # build per-frame list for this sequence
            seq_frames: list[tuple[Path, list[dict]]] = []
            for img_path in frame_paths:
                frame_idx = int(img_path.stem)
                dets = self._filter(ann_by_frame.get(frame_idx, []))
                seq_frames.append((img_path, dets))

            # slide window over sequence
            for start in range(0, len(seq_frames) - clip_len + 1, stride):
                self.clips.append(seq_frames[start : start + clip_len])

    # ------------------------------------------------------------------
    def _filter(self, dets: list[dict]) -> list[dict]:
        if self.filter_ignored:
            dets = [d for d in dets if d["score"] == 1]
        if self.valid_categories is not None:
            dets = [d for d in dets if d["category"] in self.valid_categories]
        return dets

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, list[dict]]:
        """
        Returns
        -------
        frames : FloatTensor[T, C, H, W]
        targets : list of T target dicts (same format as VisDroneVIDFrameDataset)
        """
        clip = self.clips[idx]
        frames, targets = [], []

        for img_path, dets in clip:
            image = Image.open(img_path).convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
            else:
                image = TF.to_tensor(image)
            frames.append(image)
            targets.append(VisDroneVIDFrameDataset._build_target(dets, img_path))

        return torch.stack(frames, dim=0), targets


# ---------------------------------------------------------------------------
# Collate helpers
# ---------------------------------------------------------------------------

def collate_frames(batch):
    """
    Collate function for ``VisDroneVIDFrameDataset``.
    Images are stacked; targets stay as a list (variable number of boxes).
    """
    images, targets = zip(*batch)
    return torch.stack(images, 0), list(targets)


def collate_clips(batch):
    """
    Collate function for ``VisDroneVIDClipDataset``.
    Clips are stacked [B, T, C, H, W]; targets stay as a list of lists.
    """
    clips, targets = zip(*batch)
    return torch.stack(clips, 0), list(targets)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def build_frame_dataloader(
    root: str,
    split: str = "train",
    batch_size: int = 8,
    num_workers: int = 4,
    transform: Optional[Callable] = None,
    filter_ignored: bool = True,
    valid_categories: Optional[set] = None,
    shuffle: bool = True,
    pin_memory: bool = True,
) -> DataLoader:
    dataset = VisDroneVIDFrameDataset(
        root=root,
        split=split,
        transform=transform,
        filter_ignored=filter_ignored,
        valid_categories=valid_categories,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_frames,
        pin_memory=pin_memory,
    )


def build_clip_dataloader(
    root: str,
    split: str = "train",
    clip_len: int = 8,
    stride: int = 1,
    batch_size: int = 4,
    num_workers: int = 4,
    transform: Optional[Callable] = None,
    filter_ignored: bool = True,
    valid_categories: Optional[set] = None,
    shuffle: bool = True,
    pin_memory: bool = True,
) -> DataLoader:
    dataset = VisDroneVIDClipDataset(
        root=root,
        clip_len=clip_len,
        stride=stride,
        split=split,
        transform=transform,
        filter_ignored=filter_ignored,
        valid_categories=valid_categories,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_clips,
        pin_memory=pin_memory,
    )


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import torchvision.transforms as T

    ROOT = "/path/to/VisDrone2019-VID"

    transform = T.Compose([
        T.Resize((540, 960)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    # --- Frame-level ---
    print("=== Frame-level dataset ===")
    frame_loader = build_frame_dataloader(
        root=ROOT,
        split="train",
        batch_size=4,
        transform=transform,
        valid_categories=VALID_CATEGORIES,
    )
    images, targets = next(iter(frame_loader))
    print(f"  images : {images.shape}")            # [B, C, H, W]
    print(f"  targets: {len(targets)} dicts")
    print(f"  boxes[0]: {targets[0]['boxes'].shape}")

    # --- Clip-level ---
    print("\n=== Clip-level dataset ===")
    clip_loader = build_clip_dataloader(
        root=ROOT,
        split="train",
        clip_len=8,
        stride=4,
        batch_size=2,
        transform=transform,
        valid_categories=VALID_CATEGORIES,
    )
    clips, clip_targets = next(iter(clip_loader))
    print(f"  clips  : {clips.shape}")             # [B, T, C, H, W]
    print(f"  targets: {len(clip_targets)} batches x {len(clip_targets[0])} frames")