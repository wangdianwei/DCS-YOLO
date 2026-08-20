import argparse
import math
from pathlib import Path

import numpy as np


def collect_label_files(paths: list[str]) -> list[Path]:
    """Collect YOLO label txt files from files or directories."""
    label_files: list[Path] = []

    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Label path does not exist: {path}")

        if path.is_file():
            if path.suffix.lower() == ".txt":
                label_files.append(path)
        else:
            label_files.extend(path.rglob("*.txt"))

    return sorted(set(label_files))


def read_normalized_scales(label_files: list[Path]) -> tuple[np.ndarray, int, int]:
    """
    Read YOLO detection labels and return sqrt(width * height).

    Expected label format:
        class_id center_x center_y width height

    Width and height must be normalized to [0, 1].
    """
    scales: list[float] = []
    valid_boxes = 0
    invalid_lines = 0

    for label_file in label_files:
        text = label_file.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue

        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                _, _, _, width, height = map(float, parts)
            except ValueError:
                invalid_lines += 1
                continue

            if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
                invalid_lines += 1
                continue

            scales.append(math.sqrt(width * height))
            valid_boxes += 1

    if not scales:
        raise RuntimeError("No valid YOLO detection boxes were found.")

    return np.asarray(scales, dtype=np.float64), valid_boxes, invalid_lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute the MRSC reference scale from YOLO training labels."
    )
    parser.add_argument(
        "label_paths",
        nargs="+",
        help="One or more YOLO label files or label directories.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    label_files = collect_label_files(args.label_paths)
    if not label_files:
        raise RuntimeError(f"No label txt files were found in: {args.label_paths}")

    scales, valid_boxes, invalid_lines = read_normalized_scales(label_files)
    percentiles = np.percentile(scales, [5, 10, 25, 50, 75, 90, 95])

    print("=" * 64)
    print("MRSC normalized target-scale statistics")
    print("=" * 64)
    print(f"Label files       : {len(label_files)}")
    print(f"Valid boxes       : {valid_boxes}")
    print(f"Invalid lines     : {invalid_lines}")
    print(f"Mean scale        : {scales.mean():.8f}")
    print(f"Median scale      : {np.median(scales):.8f}")
    print(f"Minimum scale     : {scales.min():.8f}")
    print(f"Maximum scale     : {scales.max():.8f}")
    print("-" * 64)

    for percentile, value in zip([5, 10, 25, 50, 75, 90, 95], percentiles):
        print(f"P{percentile:02d} scale          : {value:.8f}")

    print("=" * 64)
    print(f"Use this value as scale_ref: {np.median(scales):.8f}")


if __name__ == "__main__":
    main()
