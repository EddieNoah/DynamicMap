#!/usr/bin/env python3
"""Convert a TorWIC OS128 trajectory to a calibrated camera trajectory.

TorWIC ``traj_gt.txt`` rows contain the world pose of the OS128 LiDAR. The
visual-localization tools need camera centres, so feeding those rows directly
as camera GT introduces a pose-dependent lever-arm error. This converter
composes the released camera extrinsic before writing the usual
``key tx ty tz qx qy qz qw`` format.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


Pose = Tuple[float, np.ndarray, np.ndarray]


def _normalized_quaternion(values: Sequence[float], context: str) -> np.ndarray:
    quaternion = np.asarray(values, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError(f"invalid quaternion in {context}")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError(f"zero quaternion in {context}")
    return quaternion / norm


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply xyzw quaternions and return a normalized xyzw quaternion."""
    x1, y1, z1, w1 = left
    x2, y2, z2, w2 = right
    result = np.asarray(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )
    return _normalized_quaternion(result, "quaternion product")


def quaternion_matrix(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = _normalized_quaternion(quaternion, "rotation")
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def load_lidar_trajectory(path: Path) -> List[Pose]:
    poses: List[Pose] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 8:
            raise ValueError(f"{path}:{line_number}: expected at least 8 values")
        values = np.asarray([float(value) for value in fields[:8]], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{path}:{line_number}: non-finite pose")
        poses.append(
            (
                float(values[0]),
                values[1:4].copy(),
                _normalized_quaternion(values[4:8], f"{path}:{line_number}"),
            )
        )
    if not poses:
        raise ValueError(f"no poses in {path}")
    timestamps = np.asarray([pose[0] for pose in poses], dtype=np.float64)
    if np.any(np.diff(timestamps) <= 0.0):
        raise ValueError(f"timestamps are not strictly increasing in {path}")
    return poses


def load_calibration(path: Path, camera: str) -> Tuple[np.ndarray, np.ndarray]:
    camera_id = {"left": "cam1", "right": "cam2"}[camera]
    pattern = re.compile(
        rf"^T_{camera_id}_os\.(p[xyz]|q[xyzw])\s*:\s*([-+0-9.eE]+)\s*$"
    )
    values: Dict[str, float] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(raw.strip())
        if match:
            values[match.group(1)] = float(match.group(2))
    required = ("px", "py", "pz", "qx", "qy", "qz", "qw")
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"missing {camera} extrinsic values in {path}: {missing}")
    translation = np.asarray([values["px"], values["py"], values["pz"]])
    rotation = _normalized_quaternion(
        [values["qx"], values["qy"], values["qz"], values["qw"]],
        f"{path} {camera} extrinsic",
    )
    return translation, rotation


def compose_camera_poses(
    lidar_poses: Iterable[Pose],
    lidar_from_camera_translation: np.ndarray,
    lidar_from_camera_rotation: np.ndarray,
) -> List[Pose]:
    output: List[Pose] = []
    for timestamp, world_lidar_position, world_from_lidar in lidar_poses:
        world_camera_position = (
            world_lidar_position
            + quaternion_matrix(world_from_lidar) @ lidar_from_camera_translation
        )
        world_from_camera = quaternion_multiply(
            world_from_lidar, lidar_from_camera_rotation
        )
        output.append((timestamp, world_camera_position, world_from_camera))
    return output


def load_frame_times(path: Path, expected_count: int) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64, ndmin=1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(values) != expected_count:
        raise ValueError(
            f"frame-time count {len(values)} does not match pose count {expected_count}"
        )
    if not np.isfinite(values).all() or np.any(np.diff(values) <= 0.0):
        raise ValueError(f"invalid frame times in {path}")
    return values


def write_trajectory(
    path: Path,
    poses: Sequence[Pose],
    key_mode: str,
    frame_times: Optional[np.ndarray],
) -> None:
    if frame_times is not None:
        pose_times = np.asarray([pose[0] for pose in poses])
        maximum_delta = float(np.max(np.abs(pose_times - frame_times)))
        if maximum_delta > 0.02:
            raise ValueError(
                "trajectory and frame timestamps differ by up to "
                f"{maximum_delta:.6f} s"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "# TorWIC camera pose: key tx ty tz qx qy qz qw; "
            "world_from_camera, quaternion xyzw\n"
        )
        for index, (timestamp, position, quaternion) in enumerate(poses):
            key = str(index) if key_mode == "frame" else f"{timestamp:.12f}"
            values = [*position.tolist(), *quaternion.tolist()]
            handle.write(key + " " + " ".join(f"{value:.12f}" for value in values) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--camera", choices=("left", "right"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-times", type=Path)
    parser.add_argument("--key", choices=("frame", "timestamp"), default="frame")
    args = parser.parse_args()

    lidar_poses = load_lidar_trajectory(args.trajectory)
    translation, rotation = load_calibration(args.calibration, args.camera)
    camera_poses = compose_camera_poses(lidar_poses, translation, rotation)
    frame_times = (
        load_frame_times(args.frame_times, len(camera_poses))
        if args.frame_times is not None
        else None
    )
    write_trajectory(args.output, camera_poses, args.key, frame_times)
    lever_arm = float(np.linalg.norm(translation))
    print(
        f"[torwic-trajectory] wrote {len(camera_poses)} {args.camera}-camera "
        f"poses to {args.output} (lever arm {lever_arm:.6f} m)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
