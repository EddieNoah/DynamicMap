#!/usr/bin/env python3
"""Apply a 4x4 transform to a PCD/PLY cloud for evaluation or inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from point_cloud import read_pcd_xyz, read_ply_xyz, transform_points


def load_matrix(path: Path) -> np.ndarray:
    matrix = np.loadtxt(path, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise RuntimeError(f"Expected a finite 4x4 matrix: {path}")
    return matrix


def read_xyz(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".pcd":
        return read_pcd_xyz(path)
    if path.suffix.lower() == ".ply":
        return read_ply_xyz(path)
    raise RuntimeError(f"Unsupported point-cloud extension: {path}")


def write_pcd(path: Path, points: np.ndarray) -> None:
    data = np.asarray(points, dtype="<f4")
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {len(data)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(data)}\nDATA binary\n"
    )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        data.tofile(handle)


def write_ply(path: Path, points: np.ndarray) -> None:
    data = np.asarray(points, dtype="<f4")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment transformed point cloud\n"
        f"element vertex {len(data)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        data.tofile(handle)


def bounds(points: np.ndarray):
    if len(points) == 0:
        return {"min": [], "max": [], "extent": []}
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    return {
        "min": minimum.tolist(),
        "max": maximum.tolist(),
        "extent": (maximum - minimum).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path)
    args = parser.parse_args()

    points = read_xyz(args.input)
    points = points[np.isfinite(points).all(axis=1)]
    transformed = transform_points(points, load_matrix(args.transform))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".pcd":
        write_pcd(args.output, transformed)
    elif args.output.suffix.lower() == ".ply":
        write_ply(args.output, transformed)
    else:
        raise SystemExit("Output must end in .pcd or .ply")

    report = {
        "input": str(args.input),
        "transform": str(args.transform),
        "output": str(args.output),
        "points": int(len(transformed)),
        "bounds": bounds(transformed),
    }
    metadata = args.metadata_output or args.output.with_suffix(
        args.output.suffix + ".json"
    )
    metadata.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[transform-cloud] wrote {args.output} points={len(transformed)}")
    print(f"[transform-cloud] wrote {metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
