"""Tests for secondlook.live_risk with the real tracked frozen artifacts and SYNTHETIC analyses.

The artifacts under ``data/`` are the real D39/D41 files. The analyses are synthetic (see
``tests/app_fixtures.py``) and exist only to exercise the code; they are not results.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import app_fixtures as af
from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import final_test as ft
from secondlook import live_risk as lr
from secondlook import state_policy as sp

QUESTION = "Which planet is closest to the Sun?"
T_LOW = -0.7463451139679005
T_HIGH = 0.9114991776084105


def analysis(pieces: Any = af.CONFIDENT, samples: Any = af.AGREE) -> dict[str, Any]:
    result: dict[str, Any] = af.analyzer(pieces, samples).analyze(QUESTION).to_dict()
    return result


@pytest.fixture(scope="module")
def artifacts() -> lr.RiskArtifacts:
    return af.real_artifacts()


def copy_artifacts(tmp_path: Path) -> Path:
    for relative in (lr.COMBINER_FILE, lr.CALIBRATOR_FILE, lr.POLICY_FILE):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(af.ROOT / relative, target)
    return tmp_path


# --- loading and integrity --------------------------------------------------------------------


def test_loads_the_frozen_token_only_artifacts(artifacts: lr.RiskArtifacts) -> None:
    identity = artifacts.identity()
    assert identity["combiner"] == dict(
        zip(("artifact_sha256", "file_sha256"), cal.FROZEN_COMBINERS[cb.TOKEN], strict=True)
    )
    assert identity["calibrator"] == dict(
        zip(("artifact_sha256", "file_sha256"), ft.FROZEN_CALIBRATORS[cb.TOKEN], strict=True)
    )
    assert identity["state_policy"] == dict(
        zip(("artifact_sha256", "file_sha256"), ft.FROZEN_POLICY, strict=True)
    )
    assert identity["calibration_run_id"] == ft.CALIBRATION_RUN_ID
    assert identity["calibration_protocol_id"] == cal.FROZEN_PROTOCOL_ID
    assert artifacts.combiner["method"] == cb.TOKEN
    assert tuple(artifacts.combiner["feature_order"]) == lr.FEATURE_ORDER == cb.TOKEN_INPUTS
    assert lr.FEATURE_ORDER == (
        "mean_nll",
        "negative_logprob_p10",
        "mean_token_entropy",
        "answer_token_count",
    )
    assert artifacts.consistent_threshold == T_LOW
    assert artifacts.high_risk_threshold == T_HIGH
    assert (artifacts.slope, artifacts.intercept) == (
        artifacts.calibrator["slope"],
        artifacts.calibrator["intercept"],
    )


@pytest.mark.parametrize("which", ["combiner", "calibrator", "policy"])
def test_any_changed_byte_is_refused(tmp_path: Path, which: str) -> None:
    root = copy_artifacts(tmp_path)
    relative = {
        "combiner": lr.COMBINER_FILE,
        "calibrator": lr.CALIBRATOR_FILE,
        "policy": lr.POLICY_FILE,
    }[which]
    path = root / relative
    data = path.read_bytes()
    path.write_bytes(data.replace(b"0", b"1", 1))
    with pytest.raises(lr.LiveRiskError, match="differs from the frozen"):
        lr.load_risk_artifacts(root)


def test_crlf_checkout_is_refused(tmp_path: Path) -> None:
    root = copy_artifacts(tmp_path)
    path = root / lr.POLICY_FILE
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(lr.LiveRiskError):
        lr.load_risk_artifacts(root)


def test_missing_artifact_is_refused(tmp_path: Path) -> None:
    root = copy_artifacts(tmp_path)
    (root / lr.CALIBRATOR_FILE).unlink()
    with pytest.raises(lr.LiveRiskError, match="cannot be read"):
        lr.load_risk_artifacts(root)


def _file_hashes(path: Path) -> tuple[str, str]:
    data = path.read_bytes()
    return cb.load_artifact(data)["artifact_sha256"], hashlib.sha256(data).hexdigest()


def test_a_valid_artifact_of_another_method_is_refused(tmp_path: Path) -> None:
    """Even with hashes that match, only the token-only model is accepted."""
    root = copy_artifacts(tmp_path)
    semantic = af.ROOT / ft.COMBINER_DIR / "semantic_only.json"
    shutil.copyfile(semantic, root / lr.COMBINER_FILE)
    frozen = dataclasses.replace(lr.FROZEN_RISK_ARTIFACTS, combiner=_file_hashes(semantic))
    with pytest.raises(lr.LiveRiskError, match="not the token-only model"):
        lr.load_risk_artifacts(root, frozen)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("combiner_protocol_id", "combiner is invalid"),
        ("calibration_protocol_id", "calibrator is invalid"),
        ("calibration_run_id", "different calibration run"),
    ],
)
def test_wrong_protocol_or_run_links_are_refused(field: str, message: str) -> None:
    changes: dict[str, Any] = {field: "0" * 64}
    frozen = dataclasses.replace(lr.FROZEN_RISK_ARTIFACTS, **changes)
    with pytest.raises(lr.LiveRiskError, match=message):
        lr.load_risk_artifacts(af.ROOT, frozen)


def test_wrong_content_hash_is_refused() -> None:
    frozen = dataclasses.replace(
        lr.FROZEN_RISK_ARTIFACTS, policy=("f" * 64, lr.FROZEN_RISK_ARTIFACTS.policy[1])
    )
    with pytest.raises(lr.LiveRiskError, match="state-policy content"):
        lr.load_risk_artifacts(af.ROOT, frozen)


def test_other_package_versions_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    versions = {**cb.REQUIRED_PACKAGE_VERSIONS, "numpy": "0.0.0"}
    monkeypatch.setattr(cb, "installed_package_versions", lambda: dict(versions))
    with pytest.raises(lr.LiveRiskError, match="pinned analysis packages"):
        lr.load_risk_artifacts(af.ROOT)


# --- features and arithmetic ------------------------------------------------------------------


def test_feature_order_and_the_negative_logprob_p10_sign(artifacts: lr.RiskArtifacts) -> None:
    data = analysis(af.DOUBTFUL)
    features = data["primary"]["basic_token_features"]
    values = lr.token_only_features(data["primary"])
    assert values == (
        features["mean_nll"],
        -features["logprob_p10"],
        features["mean_token_entropy"],
        float(features["answer_token_count"]),
    )
    assert features["logprob_p10"] < 0 < values[1]
    assert type(values[3]) is float and values[3] == 4.0


def test_logit_and_probability_reproduce_the_frozen_model(artifacts: lr.RiskArtifacts) -> None:
    data = analysis(af.DOUBTFUL)
    risk = lr.score_analysis(artifacts, data)
    assert risk is not None
    combiner = artifacts.combiner
    by_hand = combiner["intercept"] + sum(
        c * (x - m) / s
        for x, m, s, c in zip(
            risk.feature_values,
            combiner["scaler"]["mean"],
            combiner["scaler"]["scale"],
            combiner["coefficients"],
            strict=True,
        )
    )
    assert math.isclose(risk.z, by_hand, rel_tol=1e-12)
    assert risk.z == float(cb.artifact_logit(combiner, np.array([risk.feature_values]))[0])
    expected = 1.0 / (1.0 + math.exp(-(artifacts.slope * risk.z + artifacts.intercept)))
    assert math.isclose(risk.probability, expected, rel_tol=1e-12)


@pytest.mark.parametrize("family", [sp.CONSISTENT, sp.HIGH_RISK])
def test_probability_at_each_threshold_equals_the_frozen_policy(
    artifacts: lr.RiskArtifacts, family: str
) -> None:
    threshold = artifacts.policy[family]["threshold_z"]
    stored = artifacts.policy[family]["probability_at_threshold"]
    live = float(
        cal.calibrator_probability(
            artifacts.slope, artifacts.intercept, np.array([threshold], dtype=np.float64)
        )[0]
    )
    assert live == stored
    assert math.isclose(
        ft.math_probability(artifacts.slope, artifacts.intercept, threshold), stored
    )


# --- states ----------------------------------------------------------------------------------


@pytest.fixture
def fixed_z(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[float], None]]:
    """Make both logit paths return a chosen z, to test the exact threshold boundaries."""
    chosen: list[float] = [0.0]
    monkeypatch.setattr(cb, "artifact_logit", lambda _a, v: np.array([chosen[0]]))
    monkeypatch.setattr(lr, "_independent_logit", lambda _a, _v: chosen[0])

    def set_z(z: float) -> None:
        chosen[0] = z

    yield set_z


@pytest.mark.parametrize(
    ("z", "samples", "state"),
    [
        (T_LOW, af.AGREE, sp.CONSISTENT),
        (math.nextafter(T_LOW, -math.inf), af.AGREE, sp.CONSISTENT),
        (math.nextafter(T_LOW, math.inf), af.AGREE, sp.UNCERTAIN),
        (T_LOW, af.SPLIT, sp.UNCERTAIN),
        (-50.0, af.SPLIT, sp.UNCERTAIN),
        (T_HIGH, af.AGREE, sp.HIGH_RISK),
        (T_HIGH, af.SPLIT, sp.HIGH_RISK),
        (math.nextafter(T_HIGH, -math.inf), af.AGREE, sp.UNCERTAIN),
        (math.nextafter(T_HIGH, math.inf), af.SPLIT, sp.HIGH_RISK),
    ],
)
def test_threshold_boundaries_and_the_agreement_guard(
    artifacts: lr.RiskArtifacts,
    fixed_z: Callable[[float], None],
    z: float,
    samples: Any,
    state: str,
) -> None:
    fixed_z(z)
    risk = lr.score_analysis(artifacts, analysis(af.CONFIDENT, samples))
    assert risk is not None
    assert (risk.z, risk.risk_state) == (z, state)
    assert risk.agreement_guard_met == (samples == af.AGREE)


def test_synthetic_analyses_reach_every_assessed_state(artifacts: lr.RiskArtifacts) -> None:
    states = {
        (pieces, samples): lr.score_analysis(artifacts, analysis(pieces, samples))
        for pieces, samples in [
            (af.CONFIDENT, af.AGREE),
            (af.CONFIDENT, af.SPLIT),
            (af.DOUBTFUL, af.AGREE),
        ]
    }
    assert [r.risk_state if r else None for r in states.values()] == [
        sp.CONSISTENT,
        sp.UNCERTAIN,
        sp.HIGH_RISK,
    ]


def test_cant_tell_has_no_risk(artifacts: lr.RiskArtifacts) -> None:
    built = af.analyzer(samples=("Mercury", "", "Mercury", "Mercury", "Mercury"))
    data = built.analyze(QUESTION).to_dict()
    assert data["status"] == "cant_tell"
    assert lr.score_analysis(artifacts, data) is None


# --- failing closed --------------------------------------------------------------------------


def _edit(path: tuple[Any, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def apply(data: dict[str, Any]) -> None:
        target = data
        for key in path[:-1]:
            target = target[key]
        if value is KeyError:
            del target[path[-1]]
        else:
            target[path[-1]] = value

    return apply


BTF = ("primary", "basic_token_features")


@pytest.mark.parametrize(
    "edit",
    [
        _edit((*BTF, "mean_nll"), math.nan),
        _edit((*BTF, "mean_nll"), math.inf),
        _edit((*BTF, "mean_nll"), -0.5),
        _edit((*BTF, "mean_nll"), 1),
        _edit((*BTF, "mean_nll"), KeyError),
        _edit((*BTF, "logprob_p10"), -math.inf),
        _edit((*BTF, "logprob_p10"), 0.25),
        _edit((*BTF, "mean_token_entropy"), None),
        _edit((*BTF, "answer_token_count"), 0),
        _edit((*BTF, "answer_token_count"), True),
        _edit((*BTF, "answer_token_count"), 2),
        _edit((*BTF, "extra_feature"), 1.0),
        _edit(("primary", "tokens"), None),
        _edit(("primary",), None),
        _edit(("clustering", "features", "dominant_cluster_share"), 0.8),
        _edit(("clustering", "features", "dominant_cluster_share"), math.nan),
        _edit(("clustering", "features", "sample_count"), 4),
        _edit(("clustering", "clusters"), []),
        _edit(("clustering",), None),
        _edit(("status",), "finished"),
    ],
)
def test_missing_inconsistent_or_non_finite_inputs_fail_closed(
    artifacts: lr.RiskArtifacts, edit: Callable[[dict[str, Any]], None]
) -> None:
    data = copy.deepcopy(analysis())
    edit(data)
    with pytest.raises(lr.LiveRiskError):
        lr.score_analysis(artifacts, data)


def test_a_cant_tell_with_clusters_is_inconsistent(artifacts: lr.RiskArtifacts) -> None:
    data = analysis()
    data["status"] = "cant_tell"
    with pytest.raises(lr.LiveRiskError):
        lr.score_analysis(artifacts, data)


def test_disagreeing_independent_logit_fails_closed(
    artifacts: lr.RiskArtifacts, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lr, "_independent_logit", lambda a, v: 123.0)
    with pytest.raises(lr.LiveRiskError, match="independent"):
        lr.score_analysis(artifacts, analysis())


def test_disagreeing_independent_probability_fails_closed(
    artifacts: lr.RiskArtifacts, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ft, "math_probability", lambda s, i, z: 0.5)
    with pytest.raises(lr.LiveRiskError, match="independent"):
        lr.score_analysis(artifacts, analysis())


def test_artifacts_must_come_from_the_loader() -> None:
    with pytest.raises(lr.LiveRiskError):
        lr.score_analysis(object(), analysis())  # type: ignore[arg-type]


class RecordingMapping(Mapping[str, Any]):
    def __init__(self, data: Mapping[str, Any], seen: set[str]) -> None:
        self._data, self._seen = data, seen

    def __getitem__(self, key: str) -> Any:
        self._seen.add(key)
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def test_reads_only_the_status_primary_answer_and_clustering(
    artifacts: lr.RiskArtifacts,
) -> None:
    """No question, reference, alias or label is consulted at live inference time."""
    seen: set[str] = set()
    data = analysis()
    data["reference_answer"] = "must never be read"
    risk = lr.score_analysis(artifacts, RecordingMapping(data, seen))
    assert risk is not None
    assert seen <= {"status", "primary", "clustering"}


def test_import_loads_no_torch_transformers_duckdb_or_web_framework() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src'); import secondlook.live_risk;"
        "bad = sorted(m for m in ('torch', 'transformers', 'duckdb', 'fastapi', 'starlette',"
        " 'pydantic', 'uvicorn') if m in sys.modules); assert not bad, bad"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=af.ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
