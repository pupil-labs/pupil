"""
(*)~---------------------------------------------------------------------------
Pupil - eye tracking platform
Copyright (C) Pupil Labs

Distributed under the terms of the GNU
Lesser General Public License (LGPL v3.0).
See COPYING and COPYING.LESSER for license details.
---------------------------------------------------------------------------~(*)
"""
import gc
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import background_helper
import file_methods
import numpy as np
import pytest
from player_methods import Affiliator, Bisector
from surface_tracker import background_tasks


def _start_export(tmp_path, gaze):
    marker_cache_path = tmp_path / "markers"
    marker_cache = file_methods.Persistent_Dict(marker_cache_path)
    marker_cache["marker_cache"] = [[], []]
    marker_cache.save()
    return background_tasks.get_export_proxy(
        tmp_path,
        (0, 2),
        [],
        np.array([0.0, 1.0]),
        gaze,
        Affiliator(),
        None,
        marker_cache_path,
        mp.get_context("spawn"),
    )


def test_surface_export_spawn_arguments_do_not_contain_recording(monkeypatch, tmp_path):
    sample = file_methods.Serialized_Dict(
        {"timestamp": 0.5, "confidence": 0.9, "blob": b"x" * 262144}
    )
    gaze = Bisector([sample], [0.5])

    def capture_worker(name, target, args=(), context=None):
        assert len(pickle.dumps((target, args))) < 4096
        path = Path(args[0])
        assert path.is_file()
        assert path.stat().st_size >= len(sample.serialized)
        list(target(*args))
        assert not path.exists()
        return background_helper.Task_Proxy.__new__(background_helper.Task_Proxy)

    monkeypatch.setattr(background_helper, "IPC_Logging_Task_Proxy", capture_worker)
    _start_export(tmp_path, gaze)


def test_surface_export_restores_snapshot_in_spawned_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(
        background_helper, "IPC_Logging_Task_Proxy", background_helper.Task_Proxy
    )
    sample = file_methods.Serialized_Dict({"timestamp": 0.5, "confidence": 0.9})
    proxy = _start_export(tmp_path, Bisector([sample], [0.5]))
    try:
        deadline = time.monotonic() + 20
        while not proxy.completed and time.monotonic() < deadline:
            list(proxy.fetch())
            time.sleep(0.01)
        assert proxy.completed
        report = tmp_path / "surfaces" / "surface_gaze_distribution.csv"
        assert (
            report.read_text(encoding="utf-8").splitlines()[0]
            == "total_gaze_point_count,1"
        )
    finally:
        proxy.cancel()


def test_surface_export_removes_snapshot_when_start_fails(monkeypatch, tmp_path):
    paths = []

    def fail_to_start(name, target, args=(), context=None):
        paths.append(Path(args[0]))
        assert paths[0].is_file()
        raise RuntimeError("worker did not start")

    monkeypatch.setattr(background_helper, "IPC_Logging_Task_Proxy", fail_to_start)
    with pytest.raises(RuntimeError, match="worker did not start"):
        _start_export(tmp_path, Bisector())
    assert not paths[0].exists()


def test_surface_export_removes_snapshot_if_proxy_is_dropped(monkeypatch, tmp_path):
    paths = []

    def save_path(name, target, args=(), context=None):
        paths.append(Path(args[0]))
        return background_helper.Task_Proxy.__new__(background_helper.Task_Proxy)

    monkeypatch.setattr(background_helper, "IPC_Logging_Task_Proxy", save_path)
    proxy = _start_export(tmp_path, Bisector())
    assert paths[0].is_file()
    del proxy
    gc.collect()
    assert not paths[0].exists()
