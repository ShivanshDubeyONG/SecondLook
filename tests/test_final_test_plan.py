"""Tests for the frozen final-test plan and its input check.

Every combiner, calibrator and policy here is fitted on INVENTED data; no real partition,
artifact or model store is opened.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import final_test_plan as fp
from secondlook import partition_evaluation as pe
from secondlook import state_policy as sp
from secondlook.datasets import partitions as pt
from secondlook.datasets.triviaqa import canonical_json
from test_calibration import FROZEN_PROTOCOL_ID, synthetic_combiners, synthetic_result

FROZEN_PLAN_ID = "fc4dea5074bef704718de1d30b883393998237c2d05e7935e4444944945e1f7c"


def test_plan_is_frozen_and_linked_to_the_protocol() -> None:
    assert fp.plan_id() == fp.FROZEN_PLAN_ID == FROZEN_PLAN_ID
    assert fp.check_plan() == FROZEN_PLAN_ID
    plan = fp.plan_definition()
    assert plan["calibration_protocol_id"] == FROZEN_PROTOCOL_ID
    assert plan["rules"]["evaluation_only"] is True
    assert "post-test analysis" in plan["rules"]["after_results"]
    assert plan["methods"]["deployment"] == cb.TOKEN
    assert plan["bootstrap"]["resamples"] == 2000
    assert plan["bootstrap"]["seed_name"] != cal.BOOTSTRAP_SEED_NAME
    assert plan["states"]["vocabulary"] == {s: sp.UI_LABELS[s] for s in sp.STATES}
    assert plan["input"]["partition"] == pt.FINAL_TEST


def test_report_layout_is_complete_before_inference() -> None:
    sections = [s["section"] for s in fp.REPORT_LAYOUT]
    assert sections == [
        "Identity",
        "Population",
        "Primary endpoint (token-only, calibrated)",
        "All methods",
        "Paired comparisons",
        "Reliability",
        "Selective accuracy and risk",
        "Answer states (token-only)",
        "Answer type (descriptive)",
        "Limitations",
    ]
    states = next(s for s in fp.REPORT_LAYOUT if s["section"].startswith("Answer states"))
    assert states["rows"] == list(sp.STATES)
    pairs = next(s for s in fp.REPORT_LAYOUT if s["section"] == "Paired comparisons")
    assert len(pairs["rows"]) == 6


def test_plan_text_makes_no_truth_claims() -> None:
    text = json.dumps(fp.plan_definition()).lower()
    for phrase in (
        "hallucination",
        "fact-check",
        "verified",
        "verifies",
        "guarantee",
        "truth detector",
    ):
        if phrase == "truth detector":
            assert "not a truth detector" in text
        else:
            assert phrase not in text


def test_a_changed_plan_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fp, "BOOTSTRAP_SEED_NAME", "another-seed")
    with pytest.raises(fp.FinalTestPlanError, match="frozen"):
        fp.check_plan()


def test_the_final_test_partition_needs_the_runner_and_an_authorization() -> None:
    assert pt.FINAL_TEST not in pe.REFUSED_PARTITIONS
    rule = pe.PARTITION_RULES[pt.FINAL_TEST]
    assert rule.required_runner == pe.FINAL_TEST_RUNNER == "run_triviaqa_final_test"
    assert rule.requires_authorization and not rule.requires_pilot_prefix


def synthetic_inputs() -> dict[str, Any]:
    """Frozen-input bundle built entirely from INVENTED data."""
    result = synthetic_result(5)
    files, combiner_hashes = synthetic_combiners()
    calibrator_files = {
        m: (canonical_json(result.calibrators[m]) + "\n").encode("utf-8") for m in cb.METHODS
    }
    policy_file = sp.policy_artifact_bytes(result.policy)
    return {
        "combiner_files": files,
        "calibrator_files": calibrator_files,
        "policy_file": policy_file,
        "expected_calibrators": {
            m: (result.calibrators[m]["artifact_sha256"], hashlib.sha256(d).hexdigest())
            for m, d in calibrator_files.items()
        },
        "expected_policy": (
            result.policy["artifact_sha256"],
            hashlib.sha256(policy_file).hexdigest(),
        ),
        "plan": FROZEN_PLAN_ID,
        "expected_combiners": combiner_hashes,
    }


def test_matching_frozen_inputs_pass() -> None:
    checked = fp.check_final_test_inputs(**synthetic_inputs())
    assert set(checked["calibrators"]) == set(cb.METHODS)
    assert checked["policy"]["method"] == cb.TOKEN


def test_wrong_plan_or_protocol_is_refused() -> None:
    inputs = synthetic_inputs()
    with pytest.raises(fp.FinalTestPlanError, match="plan"):
        fp.check_final_test_inputs(**{**inputs, "plan": "0" * 64})
    with pytest.raises(fp.FinalTestPlanError, match="protocol"):
        fp.check_final_test_inputs(**inputs, protocol="0" * 64)


def test_d39_combiners_are_required_by_default() -> None:
    inputs = synthetic_inputs()
    del inputs["expected_combiners"]
    with pytest.raises(fp.FinalTestPlanError):
        fp.check_final_test_inputs(**inputs)


def test_a_changed_calibrator_file_is_refused() -> None:
    inputs = synthetic_inputs()
    files = dict(inputs["calibrator_files"])
    files[cb.SEMANTIC] = files[cb.SEMANTIC].replace(b"\n", b"\r\n")
    with pytest.raises(fp.FinalTestPlanError, match="semantic_only calibrator file"):
        fp.check_final_test_inputs(**{**inputs, "calibrator_files": files})


def test_swapped_calibrators_are_refused() -> None:
    inputs = synthetic_inputs()
    files = dict(inputs["calibrator_files"])
    expected = dict(inputs["expected_calibrators"])
    files[cb.SEMANTIC], files[cb.COMBINED] = files[cb.COMBINED], files[cb.SEMANTIC]
    expected[cb.SEMANTIC], expected[cb.COMBINED] = expected[cb.COMBINED], expected[cb.SEMANTIC]
    with pytest.raises(fp.FinalTestPlanError, match="calibrator"):
        fp.check_final_test_inputs(
            **{**inputs, "calibrator_files": files, "expected_calibrators": expected}
        )


def test_missing_calibrator_is_refused() -> None:
    inputs = synthetic_inputs()
    files = {m: d for m, d in inputs["calibrator_files"].items() if m != cb.SINGLE}
    with pytest.raises(fp.FinalTestPlanError, match="four"):
        fp.check_final_test_inputs(**{**inputs, "calibrator_files": files})


def test_a_changed_policy_is_refused() -> None:
    inputs = synthetic_inputs()
    with pytest.raises(fp.FinalTestPlanError, match="state-policy file"):
        fp.check_final_test_inputs(**{**inputs, "policy_file": inputs["policy_file"] + b" "})
    with pytest.raises(fp.FinalTestPlanError, match="state-policy content"):
        fp.check_final_test_inputs(
            **{**inputs, "expected_policy": ("0" * 64, inputs["expected_policy"][1])}
        )
