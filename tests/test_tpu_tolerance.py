# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the per-platform TPU tolerance helper."""

import json

import numpy as np
import pytest

import tests._tpu_tolerance as tt


def test_tolerance_is_unchanged_off_tpu(monkeypatch):
    monkeypatch.setattr(tt, "on_tpu", lambda: False)
    assert tt.tolerance("standard", rtol=1e-12, atol=1e-12) == {
        "rtol": 1e-12,
        "atol": 1e-12,
    }
    assert tt.tolerance("near_singular", rtol=0.0, atol=1e-9) == {
        "rtol": 0.0,
        "atol": 1e-9,
    }


def test_tolerance_uses_the_tier_on_tpu_but_never_tightens(monkeypatch):
    monkeypatch.setattr(tt, "on_tpu", lambda: True)
    assert tt.tolerance("standard", rtol=1e-12, atol=1e-12) == {
        "rtol": 1e-6,
        "atol": 1e-7,
    }
    assert tt.tolerance("standard", rtol=1e-5, atol=1e-6) == {
        "rtol": 1e-5,
        "atol": 1e-6,
    }


def test_unknown_tier_is_rejected():
    with pytest.raises(ValueError, match="unknown tolerance tier"):
        tt.tolerance("loose", rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(
    ("angle", "tier"),
    [
        (0.0, "near_singular"),
        (1e-4, "near_singular"),
        (2e-4, "log_grad"),
        (np.pi - 1e-3, "near_singular"),
        (np.pi - 2e-3, "log_grad"),
        (-np.pi, "near_singular"),
    ],
)
def test_log_tier_follows_the_documented_boundaries(angle, tier):
    assert tt.log_tier(angle) == tier


def test_cond_tier_boundary():
    assert tt.cond_tier(1e4) == "near_singular"
    assert tt.cond_tier(9.9e3) == "standard"


def test_assert_close_records_the_measured_error(tmp_path, monkeypatch):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    tt.assert_close([1.0, 2.0], [1.0, 2.0 + 2e-9], tier="standard", rtol=1e-8)
    entry = json.loads(log.read_text().splitlines()[-1])
    assert entry["tier"] == "standard" and entry["passed"] is True
    assert entry["max_abs"] == pytest.approx(2e-9, rel=1e-3)
    assert entry["max_rel"] == pytest.approx(1e-9, rel=1e-3)
    assert "test_assert_close_records_the_measured_error" in entry["test"]


def test_assert_close_records_then_raises_on_failure(tmp_path, monkeypatch):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    with pytest.raises(AssertionError):
        tt.assert_close([1.0], [1.1], tier="standard", rtol=1e-6)
    assert json.loads(log.read_text().splitlines()[-1])["passed"] is False
