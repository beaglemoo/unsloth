# SPDX-License-Identifier: AGPL-3.0-only

"""Regression checks for the local native-oMLX ComfyUI patch."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest


STUDIO = Path(__file__).resolve().parents[2]
COMFYUI = STUDIO / "engines" / "comfyui"
PATCH = STUDIO / "engines" / "comfyui-patches" / "0002-native-omlx-memory-guard.patch"


@pytest.fixture
def guard(tmp_path, monkeypatch):
    shutil.copy(COMFYUI / "main.py", tmp_path)
    (tmp_path / "comfy").mkdir()
    subprocess.run(
        ["patch", "-p1", "-F0", "-N", "-s", "--no-backup-if-mismatch", "-i", str(PATCH)],
        cwd = tmp_path,
        check = True,
    )
    compile((tmp_path / "main.py").read_text(), "main.py", "exec")
    spec = importlib.util.spec_from_file_location("guard", tmp_path / "comfy/omlx_guard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_patch_applies_and_rejects_active_omlx(guard, monkeypatch):
    monkeypatch.setattr(
        guard,
        "_json",
        lambda method, path: {
            "active_models": {"total_active_requests": 1, "total_waiting_requests": 0}
        }
        if path.endswith("stats")
        else {"models": []},
    )
    with pytest.raises(guard.OmlxGuardError, match = "active or waiting"):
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


@pytest.mark.parametrize(
    "row",
    [
        {"id": "x", "is_loading": True, "loaded": False},
        {"id": "x", "is_loading": False, "loaded": True, "pinned": True},
        {"id": "x", "is_loading": False, "loaded": "false"},
        {"is_loading": False, "loaded": True},
    ],
)
def test_unsafe_state_never_unloads(guard, monkeypatch, row):
    def respond(method, path):
        assert method == "GET"
        if path.endswith("stats"):
            return {"active_models": {"total_active_requests": 0, "total_waiting_requests": 0}}
        return {"models": [row]}

    monkeypatch.setattr(guard, "_json", respond)
    with pytest.raises(guard.OmlxGuardError):
        guard._admit()


def test_request_arriving_before_unload(guard, monkeypatch):
    replies = iter(
        [
            {"active_models": {"total_active_requests": 0, "total_waiting_requests": 0}},
            {"models": [{"id": "x", "loaded": True, "is_loading": False}]},
            {"active_models": {"total_active_requests": 0, "total_waiting_requests": 1}},
            {"models": [{"id": "x", "loaded": True, "is_loading": False}]},
        ]
    )
    monkeypatch.setattr(guard, "_json", lambda method, path: next(replies))
    with pytest.raises(guard.OmlxGuardError, match = "waiting"):
        guard._admit()
