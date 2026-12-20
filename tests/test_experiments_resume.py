# -*- coding: utf-8 -*-
"""Pruebas del guardado incremental / reanudación y de la importación perezosa."""

import os
import subprocess
import sys

import pytest

from raoi_simulator import experiments as ex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_import_does_not_load_pygame_or_opencv():
    code = ("import sys, raoi_simulator; "
            "assert 'pygame' not in sys.modules and 'cv2' not in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_partial_roundtrip_discards_truncated_row(tmp_path):
    path = str(tmp_path / "x.partial.csv")
    ex._append_row(path, {"condition_id": 1, "replica": 0, "m": 1.5})
    ex._append_row(path, {"condition_id": 1, "replica": 1, "m": 2.0})
    with open(path, "a", encoding="utf-8") as f:
        f.write("2,0")                      # fila cortada por una caída
    rows = ex._load_partial(path)
    assert [(r["condition_id"], r["replica"]) for r in rows] == [(1, 0), (1, 1)]
    assert rows[0]["m"] == 1.5


def test_pending_jobs_skips_done_and_rejects_foreign_rows():
    jobs = [("t", {"condition_id": c}, r) for c in (1, 2) for r in (0, 1)]
    done = [{"condition_id": 1, "replica": 0}, {"condition_id": 2, "replica": 1}]
    left = ex._pending_jobs(jobs, done)
    assert [(j[1]["condition_id"], j[2]) for j in left] == [(1, 1), (2, 0)]
    with pytest.raises(ValueError):
        ex._pending_jobs(jobs, [{"condition_id": 9, "replica": 0}])


def test_resume_completes_interrupted_factorial(tmp_path):
    factors = {"use_fuzzy": [False, True]}
    base = {"n_predators": 10, "n_preys": 1, "rule_set": "stimulus_count"}
    conds = ex.build_conditions("prey_predator", factors, base)
    assert len(conds) == 2

    partial = str(tmp_path / "prey_predator_factorial_test.partial.csv")
    ex._append_row(partial, ex._run_one(("prey_predator", conds[0], 0)))   # "ya hecha"

    rows = ex.run_factorial("prey_predator", replicas=1, factors=factors, base=base,
                            output_dir=str(tmp_path), resume=partial)

    assert [(r["condition_id"], r["replica"]) for r in rows] == [(1, 0), (2, 0)]
    assert (tmp_path / "prey_predator_factorial_test.csv").exists()
    assert not os.path.exists(partial)


def test_resume_requires_partial_suffix(tmp_path):
    with pytest.raises(ValueError):
        ex.run_factorial("foraging", 1, resume=str(tmp_path / "foraging.csv"))
