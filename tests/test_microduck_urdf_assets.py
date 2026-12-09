# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""End-to-end verification of MicroDuck 3D URDF & STL asset serving through Studio's catalog API."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.dependencies import get_robot_catalog_service
from api.robot_catalog import router as robot_catalog_router
from physicalai_microduck_plugin.plugin import MICRODUCK_JOINTS, build_catalog_definition
from physicalai_microduck_plugin.urdf_gen import BUNDLED_URDF_PATH
from robots.catalog.registry import RobotCatalogRegistry
from services.robot_catalog_service import RobotCatalogService


def _build_test_client() -> TestClient:
    app = FastAPI()
    app.include_router(robot_catalog_router)
    service = RobotCatalogService()
    app.dependency_overrides[get_robot_catalog_service] = lambda: service
    return TestClient(app)


def test_microduck_urdf_catalog_entry_and_asset_endpoints() -> None:
    assert BUNDLED_URDF_PATH.is_file(), f"Missing bundled URDF at {BUNDLED_URDF_PATH}"
    client = _build_test_client()

    # 1. Catalog listing exposes MicroDuck_Biped with URDF path, package_map, and all 14 joints
    resp = client.get("/api/robots/catalog")
    assert resp.status_code == 200
    entries = {item["type"]: item for item in resp.json()}
    assert "MicroDuck_Biped" in entries
    md = entries["MicroDuck_Biped"]
    assert md["role"] == "autonomous"
    assert md["urdf_path"] == "/api/robots/catalog/MicroDuck_Biped/urdf"
    assert md["package_map"] == {"microduck": "/api/robots/catalog/MicroDuck_Biped"}
    for j in MICRODUCK_JOINTS:
        assert md["joint_map"][f"{j}.pos"] == [j]

    # 2. URDF endpoint returns valid XML with all 14 revolute joints and visual meshes
    urdf_resp = client.get(md["urdf_path"])
    assert urdf_resp.status_code == 200
    root = ET.fromstring(urdf_resp.text)
    assert root.tag == "robot"
    rev_joints = {j.attrib["name"] for j in root.findall("joint") if j.attrib.get("type") == "revolute"}
    assert rev_joints == set(MICRODUCK_JOINTS)

    # 3. Every referenced mesh URI resolves with HTTP 200 (and path traversal is rejected with 403)
    mesh_uris = sorted({m.attrib["filename"] for m in root.iter("mesh")})
    assert len(mesh_uris) >= 35
    for uri in mesh_uris:
        mesh_resp = client.get(f"/api/robots/catalog/MicroDuck_Biped/{uri}")
        assert mesh_resp.status_code == 200, f"Failed fetching {uri}: {mesh_resp.status_code}"
        assert len(mesh_resp.content) > 84, f"Empty STL for {uri}"

    # Verify path traversal protection remains intact
    bad = client.get("/api/robots/catalog/MicroDuck_Biped/..%2F..%2Fetc/passwd")
    assert bad.status_code in (400, 403, 404)
