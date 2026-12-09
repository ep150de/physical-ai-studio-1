# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""MJCF-to-URDF generator and CC BY-NC-SA-safe asset root resolver for MicroDuck 3D preview."""

from __future__ import annotations

import math
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from .plugin import MICRODUCK_JOINTS

# Bundled URDF generated from Pollen Robotics' robot_walk.xml (no CC BY-NC-SA STL binaries committed).
BUNDLED_URDF_PATH = Path(__file__).resolve().parents[2] / "urdf" / "microduck" / "microduck.urdf"

# Default standing HOME pose (radians) matching duck_control::DEFAULT_POSITION.
MICRODUCK_HOME_POSE: dict[str, float] = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": -0.0873,
    "left_hip_pitch": -0.4579,
    "left_knee": -0.0049,
    "left_ankle": 0.4530,
    "neck_pitch": 0.3491,
    "head_pitch": 0.3491,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0873,
    "right_hip_pitch": 0.4579,
    "right_knee": 0.0049,
    "right_ankle": -0.4530,
}


def _quat_wxyz_to_rpy(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert unit quaternion (w, x, y, z) to URDF fixed-axis XYZ roll-pitch-yaw (radians)."""
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 0.0:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _parse_floats(raw: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not raw:
        return default
    return tuple(float(v) for v in raw.split())


def _fmt(vals: tuple[float, ...]) -> str:
    return " ".join(f"{0.0 if abs(v) < 1e-12 else v:.6g}" for v in vals)


def generate_microduck_urdf(mjcf_path: Path, out_urdf_path: Path) -> Path:
    """Convert Pollen's robot_walk.xml MJCF into a Studio-compatible URDF with materials and joints."""
    tree = ET.parse(mjcf_path)  # noqa: S314 - trusted local robot MJCF
    mj = tree.getroot()

    mesh_files: dict[str, str] = {}
    materials: dict[str, str] = {}
    asset_el = mj.find("asset")
    if asset_el is not None:
        for m in asset_el.findall("mesh"):
            name = m.attrib.get("name") or Path(m.attrib["file"]).stem
            mesh_files[name] = m.attrib["file"]
        for mat in asset_el.findall("material"):
            if "name" in mat.attrib and "rgba" in mat.attrib:
                materials[mat.attrib["name"]] = mat.attrib["rgba"]

    robot = ET.Element("robot", {"name": "microduck"})

    # Emit URDF material palette
    for mat_name, rgba in sorted(materials.items()):
        mat_el = ET.SubElement(robot, "material", {"name": mat_name})
        ET.SubElement(mat_el, "color", {"rgba": rgba})

    # Root floor link so MicroDuck stands upright at z = 0 on Studio's checkerboard floor
    ET.SubElement(robot, "link", {"name": "base_link"})

    worldbody = mj.find("worldbody")
    if worldbody is None:
        msg = f"No <worldbody> found in {mjcf_path}"
        raise ValueError(msg)

    def emit_body(body_el: ET.Element, parent_link: str) -> None:
        link_name = body_el.attrib["name"]
        pos = _parse_floats(body_el.attrib.get("pos"), (0.0, 0.0, 0.0))
        quat = _parse_floats(body_el.attrib.get("quat"), (1.0, 0.0, 0.0, 0.0))
        rpy = _quat_wxyz_to_rpy(*quat)

        link_el = ET.SubElement(robot, "link", {"name": link_name})
        for geom in body_el.findall("geom"):
            if geom.attrib.get("type") != "mesh":
                continue
            if geom.attrib.get("class") != "visual":
                continue
            mesh_name = geom.attrib.get("mesh", "")
            mesh_file = mesh_files.get(mesh_name)
            if not mesh_file:
                continue
            gpos = _parse_floats(geom.attrib.get("pos"), (0.0, 0.0, 0.0))
            gquat = _parse_floats(geom.attrib.get("quat"), (1.0, 0.0, 0.0, 0.0))
            grpy = _quat_wxyz_to_rpy(*gquat)

            vis = ET.SubElement(link_el, "visual")
            ET.SubElement(vis, "origin", {"xyz": _fmt(gpos), "rpy": _fmt(grpy)})
            geom_el = ET.SubElement(vis, "geometry")
            ET.SubElement(geom_el, "mesh", {"filename": f"assets/{mesh_file}"})
            mat_name = geom.attrib.get("material")
            if mat_name and mat_name in materials:
                ET.SubElement(vis, "material", {"name": mat_name})

        # Connect body to parent via its hinge joint (or fixed joint for root/rigid links)
        hinge = next((j for j in body_el.findall("joint") if j.attrib.get("type", "hinge") == "hinge"), None)
        if hinge is not None:
            jname = hinge.attrib["name"]
            axis = _parse_floats(hinge.attrib.get("axis"), (0.0, 0.0, 1.0))
            jrange = _parse_floats(hinge.attrib.get("range"), (-3.14159, 3.14159))
            j_el = ET.SubElement(robot, "joint", {"name": jname, "type": "revolute"})
            ET.SubElement(j_el, "parent", {"link": parent_link})
            ET.SubElement(j_el, "child", {"link": link_name})
            ET.SubElement(j_el, "origin", {"xyz": _fmt(pos), "rpy": _fmt(rpy)})
            ET.SubElement(j_el, "axis", {"xyz": _fmt(axis)})
            ET.SubElement(
                j_el,
                "limit",
                {"lower": f"{jrange[0]:.6g}", "upper": f"{jrange[1]:.6g}", "effort": "1.0", "velocity": "10.0"},
            )
        else:
            j_el = ET.SubElement(robot, "joint", {"name": f"{parent_link}_to_{link_name}", "type": "fixed"})
            ET.SubElement(j_el, "parent", {"link": parent_link})
            ET.SubElement(j_el, "child", {"link": link_name})
            ET.SubElement(j_el, "origin", {"xyz": _fmt(pos), "rpy": _fmt(rpy)})

        for child in body_el.findall("body"):
            emit_body(child, link_name)

    for top_body in worldbody.findall("body"):
        emit_body(top_body, "base_link")

    ET.indent(robot, space="  ")
    out_urdf_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(robot).write(out_urdf_path, encoding="utf-8", xml_declaration=True)
    return out_urdf_path


def _find_local_stl_dir() -> Path | None:
    """Locate Pollen MicroDuck STL meshes on disk without vendoring CC BY-NC-SA binaries."""
    env_dir = os.environ.get("MICRODUCK_ASSETS_DIR")
    candidates: list[Path] = []
    if env_dir:
        p = Path(env_dir)
        candidates.extend([p, p / "assets", p / "microduck" / "assets"])

    here = Path(__file__).resolve()
    search_bases = [here.parents[i] for i in (5, 6) if i < len(here.parents)]
    for base in search_bases:
        candidates.extend([
            base / "microduck-rl-torch" / "assets" / "robot" / "microduck" / "assets",
            base / "microduck_rl" / "src" / "mjlab_microduck" / "robot" / "microduck" / "assets",
        ])
    candidates.extend([
        Path.home() / "Pollen" / "microduck_rl" / "src" / "mjlab_microduck" / "robot" / "microduck" / "assets",
        Path.home() / ".cache" / "physicalai-microduck-plugin" / "microduck" / "assets",
    ])
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.stl")):
            return cand
    return None


def resolve_microduck_asset_root() -> Path:
    """Return a self-contained root dir containing `microduck/microduck.urdf` and `microduck/assets/*.stl`.

    Studio's asset security check requires every resolved mesh file to live strictly inside the
    returned root directory (after resolving symlinks). We materialize a lightweight cache under
    `~/.cache/physicalai-microduck-plugin/` with the bundled URDF + local STLs so all relative
    lookups pass cleanly across Windows, macOS, and Linux.
    """
    cache_root = (Path.home() / ".cache" / "physicalai-microduck-plugin").resolve()
    urdf_dst = cache_root / "microduck" / "microduck.urdf"
    assets_dst = cache_root / "microduck" / "assets"
    assets_dst.mkdir(parents=True, exist_ok=True)

    if BUNDLED_URDF_PATH.is_file():
        if not urdf_dst.exists() or BUNDLED_URDF_PATH.stat().st_mtime > urdf_dst.stat().st_mtime:
            shutil.copy2(BUNDLED_URDF_PATH, urdf_dst)

    stl_src = _find_local_stl_dir()
    if stl_src is not None and stl_src.resolve() != assets_dst.resolve():
        for stl in stl_src.glob("*.stl"):
            dst = assets_dst / stl.name
            if not dst.exists():
                shutil.copy2(stl, dst)

    return cache_root


def microduck_joint_map() -> dict[str, list[str]]:
    """Observation joint name (`<joint>.pos`) -> URDF revolute joint name mapping."""
    return {f"{joint}.pos": [joint] for joint in MICRODUCK_JOINTS}
