"""Read XYZ point clouds and apply homogeneous coordinate transforms."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def parse_pcd_header(path: Path) -> Tuple[Dict[str, str], int]:
    header: Dict[str, str] = {}
    offset = 0
    with path.open("rb") as handle:
        while True:
            line = handle.readline()
            if not line:
                raise RuntimeError(f"PCD header ended before DATA: {path}")
            offset += len(line)
            text = line.decode("ascii", errors="replace").strip()
            if not text or text.startswith("#"):
                continue
            key, *rest = text.split()
            header[key.upper()] = " ".join(rest)
            if key.upper() == "DATA":
                break
    return header, offset


def read_pcd_xyz(path: Path) -> np.ndarray:
    header, offset = parse_pcd_header(path)
    fields = header.get("FIELDS", "").split()
    sizes = [int(v) for v in header.get("SIZE", "").split()]
    types = header.get("TYPE", "").split()
    counts = [int(v) for v in header.get("COUNT", " ".join(["1"] * len(fields))).split()]
    points = int(header.get("POINTS", header.get("WIDTH", "0")))
    data_mode = header.get("DATA", "").lower()
    if not {"x", "y", "z"}.issubset(set(fields)):
        raise RuntimeError(f"PCD does not contain x/y/z fields: {path}")

    if data_mode == "ascii":
        skip = 0
        with path.open("r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                skip += 1
                if line.strip().lower().startswith("data "):
                    break
        arr = np.loadtxt(path, skiprows=skip, usecols=[fields.index(v) for v in ("x", "y", "z")])
        return np.atleast_2d(arr).astype(np.float64)

    if data_mode != "binary":
        raise RuntimeError(f"Unsupported PCD DATA mode {data_mode!r}: {path}")

    field_offsets: Dict[str, int] = {}
    step = 0
    for field, size, count in zip(fields, sizes, counts):
        field_offsets[field] = step
        step += size * count
    raw = path.read_bytes()[offset:]
    if len(raw) < points * step:
        raise RuntimeError(f"PCD binary payload too short: {path}")

    dtype_by_size_type = {
        ("F", 4): "<f4",
        ("F", 8): "<f8",
        ("I", 1): "i1",
        ("I", 2): "<i2",
        ("I", 4): "<i4",
        ("U", 1): "u1",
        ("U", 2): "<u2",
        ("U", 4): "<u4",
    }
    xyz = []
    for field in ("x", "y", "z"):
        i = fields.index(field)
        dtype = np.dtype(dtype_by_size_type.get((types[i], sizes[i]), "<f4"))
        arr = np.ndarray(
            shape=(points,),
            dtype=dtype,
            buffer=raw,
            offset=field_offsets[field],
            strides=(step,),
        ).astype(np.float64)
        xyz.append(arr)
    return np.column_stack(xyz)


def parse_ply_header(path: Path) -> Tuple[Dict[str, object], int]:
    props: List[Tuple[str, str]] = []
    fmt = ""
    vertex_count = 0
    in_vertex = False
    offset = 0
    with path.open("rb") as handle:
        while True:
            line = handle.readline()
            if not line:
                raise RuntimeError(f"PLY header ended before end_header: {path}")
            offset += len(line)
            text = line.decode("ascii", errors="replace").strip()
            if text.startswith("format "):
                fmt = text.split()[1]
            elif text.startswith("element "):
                parts = text.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif in_vertex and text.startswith("property "):
                parts = text.split()
                if len(parts) != 3 or parts[1] == "list":
                    raise RuntimeError("Only scalar vertex properties are supported")
                props.append((parts[2], parts[1]))
            elif text == "end_header":
                break
    return {"format": fmt, "vertex_count": vertex_count, "properties": props}, offset


def read_ply_xyz(path: Path) -> np.ndarray:
    header, offset = parse_ply_header(path)
    fmt = str(header["format"])
    count = int(header["vertex_count"])
    props = list(header["properties"])
    names = [name for name, _ in props]
    if not {"x", "y", "z"}.issubset(names):
        raise RuntimeError(f"PLY does not contain x/y/z properties: {path}")

    if fmt == "ascii":
        rows = np.loadtxt(path, skiprows=sum(1 for _ in path.open("rb")) - count)
        return rows[:, [names.index(v) for v in ("x", "y", "z")]].astype(np.float64)

    if fmt not in {"binary_little_endian", "binary_big_endian"}:
        raise RuntimeError(f"Unsupported PLY format {fmt!r}: {path}")

    endian = "<" if fmt == "binary_little_endian" else ">"
    dtype_map = {
        "char": "i1",
        "uchar": "u1",
        "int8": "i1",
        "uint8": "u1",
        "short": f"{endian}i2",
        "ushort": f"{endian}u2",
        "int16": f"{endian}i2",
        "uint16": f"{endian}u2",
        "int": f"{endian}i4",
        "uint": f"{endian}u4",
        "int32": f"{endian}i4",
        "uint32": f"{endian}u4",
        "float": f"{endian}f4",
        "float32": f"{endian}f4",
        "double": f"{endian}f8",
        "float64": f"{endian}f8",
    }
    dtype = np.dtype([(name, dtype_map[kind]) for name, kind in props])
    data = np.fromfile(path, dtype=dtype, count=count, offset=offset)
    return np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    h = np.column_stack([points, np.ones(len(points), dtype=np.float64)])
    out = h @ T.T
    return out[:, :3] / out[:, 3:4]
