"""Build the curated application result ``secondlook.app_result.v1`` (``docs/API_CONTRACT.md``).

The input is the engine's own serialization (``AnalysisResult.to_dict()``), which is never
returned as is. Field names are kept; prompt token IDs, rendered prompts, sample token IDs, raw
directed NLI records and operating-system details are dropped. The engine status is never
rewritten: a complete analysis whose risk could not be computed keeps ``analysis_status``
``complete`` and gets the application state ``not_assessed`` with reason ``risk_failure``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from secondlook import live_risk as lr
from secondlook import state_policy as sp
from secondlook.app import APP_VERSION
from secondlook.app.about import APP_RESULT_SCHEMA_VERSION
from secondlook.app.schemas import AppResult
from secondlook.primary_relationship import classify_primary_relationship


def utc_timestamp(moment: datetime | None = None) -> str:
    """``YYYY-MM-DDTHH:MM:SS.mmmZ`` in UTC."""
    value = (moment or datetime.now(UTC)).astimezone(UTC)
    return value.strftime("%Y-%m-%dT%H:%M:%S.") + f"{value.microsecond // 1000:03d}Z"


def _answer(primary: Mapping[str, Any]) -> dict[str, Any]:
    tokens = []
    for token in primary["tokens"]:
        statistic = token["statistic"]
        tokens.append(
            {
                "generation_index": token["generation_index"],
                "token_id": statistic["token_id"],
                "token_text": statistic["token_text"],
                "is_special_token": statistic["is_special_token"],
                "char_start": token["char_start"],
                "char_end": token["char_end"],
                "selected_probability": statistic["selected_probability"],
                "selected_log_probability": statistic["selected_log_probability"],
                "surprisal": statistic["surprisal"],
                "entropy": statistic["entropy"],
                "vocab_tail_probability_mass": statistic["vocab_tail_probability_mass"],
                "top_alternatives": [
                    {
                        "token_id": alt["token_id"],
                        "token_text": alt["token_text"],
                        "probability": alt["probability"],
                        "log_probability": alt["log_probability"],
                        "is_special_token": alt["is_special_token"],
                    }
                    for alt in statistic["top_alternatives"]
                ],
            }
        )
    return {
        "text": primary["answer_text"],
        "stopped_on_eos": primary["stopped_on_eos"],
        "is_truncated": not primary["stopped_on_eos"],
        "character_offsets_available": primary["character_offsets_available"],
        "character_offsets_unavailable_reason": primary["character_offsets_unavailable_reason"],
        "tokens": tokens,
        "basic_token_features": dict(primary["basic_token_features"]),
    }


def _samples(samples: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "sample_answer_id": f"sample-{s['sample_index']}",
            "sample_index": s["sample_index"],
            "text": s["text"],
            "stopped_on_eos": s["stopped_on_eos"],
            "is_truncated": s["is_truncated"],
        }
        for s in samples["samples"]
    ]


def _semantic(clustering: Mapping[str, Any]) -> dict[str, Any]:
    relation = clustering["primary_relationship"]
    kind, count, largest = classify_primary_relationship(clustering)
    return {
        "rule_version": clustering["rule_version"],
        "algorithm_version": clustering["algorithm_version"],
        "clusters": [dict(c) for c in clustering["clusters"]],
        "features": dict(clustering["features"]),
        "evidence": [dict(e) for e in clustering["evidence"]],
        "primary_relationship": {
            "primary_relationship": kind,
            "primary_equivalent_sample_count": count,
            "primary_matches_largest_cluster": largest,
            "equivalent_sample_ids": list(relation["equivalent_sample_ids"]),
            "fully_matching_cluster_indices": list(relation["fully_matching_cluster_indices"]),
            "evidence": [dict(e) for e in relation["evidence"]],
        },
    }


def _risk(risk: lr.LiveRisk, artifacts: lr.RiskArtifacts) -> dict[str, Any]:
    return {
        "method": lr.METHOD,
        "score": lr.SCORE,
        "feature_order": list(lr.FEATURE_ORDER),
        "feature_values": dict(zip(lr.FEATURE_ORDER, risk.feature_values, strict=True)),
        "z": risk.z,
        "estimated_risk_of_incorrect_answer": risk.probability,
        "consistent_threshold_z": artifacts.consistent_threshold,
        "high_risk_threshold_z": artifacts.high_risk_threshold,
        "dominant_cluster_share": risk.dominant_cluster_share,
        "agreement_guard_met": risk.agreement_guard_met,
    }


def _versions(analysis: Mapping[str, Any], artifacts: lr.RiskArtifacts) -> dict[str, Any]:
    config = analysis["config"]
    primary, sampling, nli = config["primary"], config["sampling"], config["nli"]
    fingerprint = analysis["execution_fingerprint"]
    return {
        "app_version": APP_VERSION,
        "analysis_schema_version": analysis["schema_version"],
        "analysis_pipeline_version": fingerprint["analysis_pipeline_version"],
        "live_risk_version": lr.LIVE_RISK_VERSION,
        "model": {
            "model_name": primary["model_name"],
            "revision": primary["revision"],
            "dtype": primary["dtype"],
        },
        "prompt_version": primary["prompt"]["prompt_version"],
        "primary_generation": {
            "max_new_tokens": primary["max_new_tokens"],
            "num_alternatives": primary["num_alternatives"],
        },
        "sampling": {
            name: sampling[name]
            for name in (
                "num_samples",
                "seed",
                "temperature",
                "top_p",
                "top_k",
                "repetition_penalty",
                "max_new_tokens",
            )
        },
        "nli": {"model_id": nli["model_id"], "revision": nli["revision"], "dtype": nli["dtype"]},
        "risk_artifacts": artifacts.identity(),
        "runtime": {
            "python_version": fingerprint["python_version"],
            "torch_version": fingerprint["torch_version"],
            "transformers_version": fingerprint["transformers_version"],
            "tokenizers_version": fingerprint["tokenizers_version"],
            "cuda_runtime": fingerprint["cuda_runtime"],
            "devices": [
                {"device": d["device"], "gpu_name": d["gpu_name"]} for d in fingerprint["devices"]
            ],
        },
    }


def build_app_result(
    analysis: Mapping[str, Any],
    risk: lr.LiveRisk | None,
    *,
    risk_failed: bool,
    artifacts: lr.RiskArtifacts,
    record_id: str | None,
    created_at: str,
) -> AppResult:
    """The validated curated result of one serialized analysis and its live risk."""
    status = analysis["status"]
    if status == "cant_tell":
        if risk is not None or risk_failed:
            raise ValueError("a cant_tell analysis has no risk to compute")
        state = sp.NOT_ASSESSED
        assessment = {
            "assessed": False,
            "not_assessed_reason": "pipeline_failure",
            "reason_code": analysis["reason_code"],
            "failed_stage": analysis["failed_stage"],
            "message": analysis["message"],
        }
    elif risk is None:
        if not risk_failed:
            raise ValueError("a complete analysis needs a risk or a recorded risk failure")
        state = sp.NOT_ASSESSED
        assessment = {
            "assessed": False,
            "not_assessed_reason": "risk_failure",
            "reason_code": "risk_failure",
            "failed_stage": None,
            "message": None,
        }
    else:
        if risk_failed:
            raise ValueError("a risk cannot both exist and have failed")
        state = risk.risk_state
        assessment = {
            "assessed": True,
            "not_assessed_reason": None,
            "reason_code": None,
            "failed_stage": None,
            "message": None,
        }
    primary, samples = analysis.get("primary"), analysis.get("samples")
    clustering = analysis.get("clustering")
    data = {
        "schema_version": APP_RESULT_SCHEMA_VERSION,
        "record_id": record_id,
        "saved": record_id is not None,
        "created_at": created_at,
        "analysis_id": analysis["analysis_id"],
        "analysis_status": status,
        "question": analysis["question"],
        "state": {"risk_state": state, "ui_label": sp.UI_LABELS[state]},
        "assessment": assessment,
        "risk": None if risk is None else _risk(risk, artifacts),
        "answer": None if primary is None else _answer(primary),
        "samples": None if samples is None else _samples(samples),
        "semantic": None if clustering is None else _semantic(clustering),
        "timings": dict(analysis["timings"]),
        "versions": _versions(analysis, artifacts),
    }
    return AppResult.model_validate(data)
