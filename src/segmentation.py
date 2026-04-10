from __future__ import annotations

"""Simple segmentation pipeline driven by horizontal/vertical projections."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


Point = Tuple[int, int]
Box = Tuple[int, int, int, int]
LineBounds = Tuple[int, int]


@dataclass
class SymbolProfile:
    box: Box
    width: int
    height: int
    centroid: Point
    vertical_profile: List[float]


def load_grayscale(image_path: Path) -> Image.Image:
    return Image.open(image_path).convert("L")


def binarize(image: Image.Image, threshold: int | None = None) -> np.ndarray:
    arr = np.asarray(image)
    if threshold is None:
        threshold = int(np.percentile(arr, 80))
    binary = (arr < threshold).astype(np.uint8)
    return binary


def projection_profiles(binary: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    horizontal = binary.sum(axis=1)
    vertical = binary.sum(axis=0)
    return horizontal, vertical


def find_segments(
    profile: np.ndarray,
    threshold_ratio: float,
    min_length: int,
    merge_gap: int,
) -> List[Tuple[int, int]]:
    if profile.size == 0 or profile.max() == 0:
        return []

    threshold = max(int(profile.max() * threshold_ratio), 1)
    segments: List[Tuple[int, int]] = []
    start: int | None = None

    for idx, value in enumerate(profile):
        if value >= threshold:
            start = idx if start is None else start
        else:
            if start is not None and idx - start >= min_length:
                segments.append((start, idx))
            start = None

    if start is not None and profile.size - start >= min_length:
        segments.append((start, profile.size))

    return merge_segments(segments, merge_gap)


def merge_segments(segments: List[Tuple[int, int]], gap: int) -> List[Tuple[int, int]]:
    if not segments:
        return []

    merged: List[Tuple[int, int]] = [segments[0]]
    for start, end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def crop_to_content(binary: np.ndarray, y1: int, y2: int, x1: int, x2: int) -> Box | None:
    region = binary[y1:y2, x1:x2]
    rows = np.where(region.sum(axis=1) > 0)[0]
    cols = np.where(region.sum(axis=0) > 0)[0]
    if rows.size == 0 or cols.size == 0:
        return None
    return (x1 + int(cols[0]), y1 + int(rows[0]), x1 + int(cols[-1]) + 1, y1 + int(rows[-1]) + 1)


def pad_box(box: Box, pad: int, shape: Sequence[int]) -> Box:
    x1, y1, x2, y2 = box
    height, width = shape
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(width, x2 + pad),
        min(height, y2 + pad),
    )


def segment_lines(
    binary: np.ndarray,
    line_threshold: float,
    min_line_height: int,
    merge_gap: int,
) -> List[LineBounds]:
    horizontal, _ = projection_profiles(binary)
    return find_segments(horizontal, line_threshold, min_line_height, merge_gap)


def segment_characters(
    binary: np.ndarray,
    line_bounds: LineBounds,
    char_threshold: float,
    min_char_width: int,
    merge_gap: int,
    pad: int,
) -> List[Box]:
    y1, y2 = line_bounds
    line_region = binary[y1:y2, :]
    _, vertical = projection_profiles(line_region)
    segments = find_segments(vertical, char_threshold, min_char_width, merge_gap)
    refined: List[Box] = []
    for x1, x2 in segments:
        candidate = crop_to_content(binary, y1, y2, x1, x2)
        if candidate is None:
            continue
        refined.append(pad_box(candidate, pad, binary.shape))
    return refined


def visualize_boxes(image_path: Path, line_boxes: List[LineBounds], symbol_boxes: List[Box], output_path: Path) -> Path:
    base = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(base)
    for y1, y2 in line_boxes:
        draw.rectangle([0, y1, base.width - 1, y2], outline=(0, 150, 255), width=2)
    for x1, y1, x2, y2 in symbol_boxes:
        draw.rectangle([x1, y1, x2, y2], outline=(255, 80, 80), width=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(output_path)
    return output_path


def plot_profiles(
    horizontal: np.ndarray,
    vertical: np.ndarray,
    size: Tuple[int, int],
    output_path: Path,
) -> Path:
    fig, (ax_h, ax_v) = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    ax_h.plot(horizontal, color="#2a6f9e")
    ax_h.set_title("Horizontal profile (lines)")
    ax_h.set_ylabel("Ink pixels")
    ax_h.grid(True)

    ax_v.plot(vertical, color="#c93b3b")
    ax_v.set_title("Vertical profile (characters)")
    ax_v.set_xlabel("Column")
    ax_v.set_ylabel("Ink pixels")
    ax_v.grid(True)

    fig.suptitle(f"Projection profiles ({size[0]}x{size[1]})", y=0.98)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def describe_symbols(symbol_boxes: List[Box], binary: np.ndarray) -> List[SymbolProfile]:
    profiles: List[SymbolProfile] = []
    for box in symbol_boxes:
        x1, y1, x2, y2 = box
        region = binary[y1:y2, x1:x2]
        vertical = region.sum(axis=0)
        max_val = float(vertical.max() or 1)
        normalized = (vertical / max_val).tolist()
        profiles.append(
            SymbolProfile(
                box=box,
                width=x2 - x1,
                height=y2 - y1,
                centroid=((x1 + x2) // 2, (y1 + y2) // 2),
                vertical_profile=normalized,
            )
        )
    return profiles


def summarize_profiles(profiles: Sequence[SymbolProfile]) -> None:
    if not profiles:
        print("No symbols were segmented.")
        return
    widths = [profile.width for profile in profiles]
    heights = [profile.height for profile in profiles]
    print(f"symbol count: {len(profiles)}, width (min/avg/max): {np.min(widths)}/{np.mean(widths):.1f}/{np.max(widths)}")
    print(f"symbol height (min/avg/max): {np.min(heights)}/{np.mean(heights):.1f}/{np.max(heights)}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segment a monochrome text line using projection profiles.")
    parser.add_argument("image", type=Path, help="Path to the monochrome BMP/PNG file.")
    parser.add_argument("--threshold", type=int, help="Manual threshold for binarization (0-255).")
    parser.add_argument("--line-threshold", type=float, default=0.07, help="Relative threshold for line detection.")
    parser.add_argument("--char-threshold", type=float, default=0.1, help="Relative threshold for character cuts.")
    parser.add_argument("--min-line-height", type=int, default=12, help="Ignore detected lines shorter than this many pixels.")
    parser.add_argument("--min-char-width", type=int, default=6, help="Ignore character regions narrower than this many pixels.")
    parser.add_argument("--line-merge-gap", type=int, default=6, help="Merge lines separated by up to this many blank rows.")
    parser.add_argument("--char-merge-gap", type=int, default=3, help="Merge character spans separated by narrower gaps.")
    parser.add_argument("--pad", type=int, default=2, help="Padding added to each detected sprite.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for generated visualizations.")
    parser.add_argument("--show-profiles", action="store_true", help="Open the profile plot after creation (requires GUI).")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    image_path = args.image
    print(f"Loading image {image_path}")
    grayscale = load_grayscale(image_path)
    binary = binarize(grayscale, threshold=args.threshold)
    horizontal, vertical = projection_profiles(binary)

    line_boxes = segment_lines(binary, args.line_threshold, args.min_line_height, args.line_merge_gap)
    print(f"Detected {len(line_boxes)} text line(s)")

    symbol_boxes: List[Box] = []
    for bounds in line_boxes:
        symbol_boxes.extend(
            segment_characters(
                binary,
                bounds,
                args.char_threshold,
                args.min_char_width,
                args.char_merge_gap,
                args.pad,
            )
        )

    profiles = describe_symbols(symbol_boxes, binary)
    summarize_profiles(profiles)

    overlay_path = args.output_dir / f"{image_path.stem}_overlay.png"
    visualize_boxes(image_path, line_boxes, symbol_boxes, overlay_path)
    print(f"Saved overlay to {overlay_path}")

    projection_path = args.output_dir / f"{image_path.stem}_profiles.png"
    plot_profiles(horizontal, vertical, grayscale.size, projection_path)
    print(f"Saved projection plot to {projection_path}")

    if args.show_profiles:
        try:
            import subprocess

            subprocess.run(["python", "-m", "matplotlib.pyplot"], check=False)
        except Exception:
            pass


if (__name__ == "__main__"):
    main()
