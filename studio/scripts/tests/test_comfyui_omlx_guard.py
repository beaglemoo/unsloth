# SPDX-License-Identifier: AGPL-3.0-only

"""Regression checks for the local native-oMLX ComfyUI patch."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest


STUDIO = Path(__file__).resolve().parents[2]
COMFYUI = STUDIO / "engines" / "comfyui"
PATCH = STUDIO / "engines" / "comfyui-patches" / "0002-native-omlx-memory-guard.patch"


@pytest.fixture
def guard(tmp_path, monkeypatch):
    subprocess.run(["git", "-C", str(COMFYUI), "archive", "v0.49.0"], check=True, stdout=(tmp_path / "src.tar").open("wb"))
    subprocess.run(["tar", "-xf", str(tmp_path / "src.tar"), "-C", str(tmp_path)], check=True)
    subprocess.run(["patch", "-p1", "-F0", "-N", "-s", "--no-backup-if-mismatch", "-i", str(PATCH)], cwd=tmp_path, check=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("comfy.omlx_guard", None)
    return importlib.import_module("comfy.omlx_guard")


def test_patch_applies_and_rejects_active_omlx(guard, monkeypatch):
    monkeypatch.setattr(guard, "_json", lambda method, path: {
        "active_models": {"total_active_requests": 1, "total_waiting_requests": 0}
    } if path.endswith("stats") else {"models": []})
    with pytest.raises(guard.OmlxGuardError, match="active or waiting"):
        guard._admit()


def test_guard_unloads_only_after_idle_preflight(guard, monkeypatch):
    calls = []
    resident = {"value": True}

    def fake_json(method, path):
        calls.append((method, path))
        if path.endswith("stats"):
            return {"active_models": {"total_active_requests": 0, "total_waiting_requests": 0}}
        if path == "/v1/models/status":
            return {"models": [{"id": "qwen", "loaded": resident["value"], "is_loading": False}]}
        assert method == "POST" and path == "/v1/models/qwen/unload"
        resident["value"] = False
        return {}

    monkeypatch.setattr(guard, "_json", fake_json)
    guard._admit()
    assert calls[4] == ("POST", "/v1/models/qwen/unload")
