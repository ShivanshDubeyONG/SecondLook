"""Static product information served by ``GET /v1/about`` (``docs/UI_BEHAVIOUR.md``).

Every user-facing sentence the backend supplies lives here, so that one test can check it for
prohibited wording and against ``docs/UI_BEHAVIOUR.md``. The D43 evaluation context is held as
the counts printed in ``docs/FINAL_TEST_RESULTS.md``; a test ties them to that report and its
recorded SHA-256. Observations are generated from the counts, so the frontend never needs to
hard-code a percentage.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from secondlook import live_risk as lr
from secondlook import state_policy as sp
from secondlook.analysis import ANALYSIS_SCHEMA_VERSION
from secondlook.app import APP_VERSION
from secondlook.datasets.partitions import frozen_experiment_config
from secondlook.fingerprint import ANALYSIS_PIPELINE_VERSION
from secondlook.prompting import PROMPT_SYSTEM_MESSAGES

APP_RESULT_SCHEMA_VERSION: Final = "secondlook.app_result.v1"
ABOUT_SCHEMA_VERSION: Final = "secondlook.app_about.v1"
HISTORY_SCHEMA_VERSION: Final = "secondlook.app_history.v1"
MAX_QUESTION_LENGTH: Final = 500
DEFAULT_HISTORY_LIMIT: Final = 200

TAGLINE: Final = "Local uncertainty signal, not a truth detector."
RISK_LABEL: Final = "Estimated risk of an incorrect answer"
RISK_HELP: Final = (
    "Estimated from a model calibrated on TriviaQA questions. It is not certainty and can "
    "degrade on other kinds of question."
)
TOKEN_CAPTION: Final = (
    "Local uncertainty indicator—not a calibrated sentence correctness probability."
)
ALTERNATIVES_LABEL: Final = "Next-token alternatives"
AGREEMENT_NOTE: Final = "Agreement among samples is not proof of truth."
LIMITATIONS: Final = (
    "Measures model uncertainty, not factual truth.",
    "A confident, consistent answer can still be wrong.",
    "The risk estimate was calibrated on TriviaQA questions and can degrade on other kinds of "
    "question.",
    "Token colouring is a local uncertainty indicator, not a calibrated correctness probability.",
    "Agreement among samples is not proof of truth.",
    "Everything runs on this computer; saved questions are stored here as plain text.",
)

STATE_DESCRIPTIONS: Final[Mapping[str, str]] = {
    sp.CONSISTENT: (
        "Lower risk: the risk score is low and all five sampled answers agree in meaning. "
        "Agreement among samples is not proof of truth, and answers in this group can still be "
        "wrong. Check anything important."
    ),
    sp.UNCERTAIN: (
        "The signals support neither a lower-risk nor a high-risk statement. No error rate is "
        "promised for this group."
    ),
    sp.HIGH_RISK: (
        "Verification strongly recommended: the risk score is high. This is not proof that the "
        "answer is wrong."
    ),
    sp.NOT_ASSESSED: (
        "The pipeline could not assess this answer, so no risk is estimated. This says nothing "
        "about whether the answer is right or wrong."
    ),
}
RISK_FAILURE_MESSAGE: Final = "The answer was generated, but its risk could not be computed."

# --- D43 evaluation context (docs/FINAL_TEST_RESULTS.md section 8) ------------------------------

FINAL_TEST_REPORT_SHA256: Final = "42b129780413c69e22f7ffa0fb1b3bda6b5b40b1528e258a91cc553f3df0979f"
FINAL_TEST_RUN_ID: Final = "112a6a6c8bae4b4cab626b6b88e69c3ba10d9aa35cdaf1d24d432d891e43c58e"
FINAL_TEST_RECORDS: Final = 11313
FINAL_TEST_DETERMINATE: Final = 11008

# (records, correct, incorrect, ambiguous, observed error, CI low, CI high, promise, bound, met)
_STATE_ROWS: Final[Mapping[str, tuple[Any, ...]]] = {
    sp.CONSISTENT: (
        1249, 1013, 227, 9, 0.1831, 0.1619, 0.2057,
        "one-sided 97.5% upper error bound <= 0.25", 0.2057, True,
    ),
    sp.UNCERTAIN: (3414, 1479, 1849, 86, 0.5556, 0.5385, 0.5726, None, None, None),
    sp.HIGH_RISK: (
        6650, 592, 5848, 210, 0.9081, 0.9008, 0.9150,
        "one-sided 97.5% lower error bound >= 0.90", 0.9008, True,
    ),
}  # fmt: skip
EVALUATION_SOURCE: Final = (
    "Untouched TriviaQA final test (D43), automatic labels, in-distribution only"
)
EVALUATION_CAVEATS: Final = (
    "These figures come from TriviaQA questions and may not hold for other kinds of question.",
    "Labels were assigned automatically by matching reference answers and have known limits.",
    "Group rates describe many answers; they say nothing certain about any single answer.",
    "The model may have seen TriviaQA questions during pretraining.",
    "No out-of-distribution evaluation exists yet.",
)


def _percent(part: int, whole: int) -> int:
    return round(100 * part / whole)


def observation(state: str) -> str:
    """The served D43 observation for a state, generated from the counts.

    It carries no "untouched TriviaQA test" prefix: the evaluation source is served once in
    ``evaluation_context.source`` and the interface labels the sentence "Untouched final test"
    (D53), so repeating it inside the sentence read twice.
    """
    _, correct, incorrect, *_ = _STATE_ROWS[state]
    labelled = correct + incorrect
    if state == sp.HIGH_RISK:
        return (
            f"About {_percent(correct, labelled)}% of labelled "
            f"answers in this group ({correct:,} of {labelled:,}) were labelled correct."
        )
    text = (
        f"About {_percent(incorrect, labelled)}% of labelled "
        f"answers in this group ({incorrect:,} of {labelled:,}) were labelled incorrect."
    )
    if state == sp.UNCERTAIN:
        text += " This is an observation, not a promise."
    return text


def evaluation_context() -> dict[str, Any]:
    states = {}
    for state, row in _STATE_ROWS.items():
        records, correct, incorrect, ambiguous, error, low, high, promise, bound, met = row
        states[state] = {
            "records": records,
            "correct": correct,
            "incorrect": incorrect,
            "ambiguous": ambiguous,
            "observed_error_rate": error,
            "error_rate_ci95": [low, high],
            "promise": promise,
            "bound": bound,
            "promise_met": met,
            "observation": observation(state),
        }
    return {
        "source": EVALUATION_SOURCE,
        "report_sha256": FINAL_TEST_REPORT_SHA256,
        "final_test_run_id": FINAL_TEST_RUN_ID,
        "records": FINAL_TEST_RECORDS,
        "determinate": FINAL_TEST_DETERMINATE,
        "states": states,
        "caveats": list(EVALUATION_CAVEATS),
    }


def frozen_risk_identity() -> dict[str, Any]:
    """The identity every live artifact must have (``live_risk.FROZEN_RISK_ARTIFACTS``)."""
    frozen = lr.FROZEN_RISK_ARTIFACTS
    return {
        "combiner": {"artifact_sha256": frozen.combiner[0], "file_sha256": frozen.combiner[1]},
        "calibrator": {
            "artifact_sha256": frozen.calibrator[0],
            "file_sha256": frozen.calibrator[1],
        },
        "state_policy": {"artifact_sha256": frozen.policy[0], "file_sha256": frozen.policy[1]},
        "combiner_protocol_id": frozen.combiner_protocol_id,
        "calibration_protocol_id": frozen.calibration_protocol_id,
        "calibration_run_id": frozen.calibration_run_id,
    }


def about(history_limit: int = DEFAULT_HISTORY_LIMIT) -> dict[str, Any]:
    experiment = frozen_experiment_config()
    primary = experiment["primary_generation"]
    return {
        "schema_version": ABOUT_SCHEMA_VERSION,
        "app_version": APP_VERSION,
        "app_result_schema_version": APP_RESULT_SCHEMA_VERSION,
        "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_pipeline_version": ANALYSIS_PIPELINE_VERSION,
        "live_risk_version": lr.LIVE_RISK_VERSION,
        "max_question_length": MAX_QUESTION_LENGTH,
        "history_retention_limit": history_limit,
        "experiment": {
            "experiment_contract_version": experiment["experiment_contract_version"],
            "primary_generation": dict(primary),
            "sampling": dict(experiment["sampling"]),
            "nli": dict(experiment["nli"]),
            "prompt_system_message": PROMPT_SYSTEM_MESSAGES[primary["prompt_version"]],
        },
        "risk_artifacts": frozen_risk_identity(),
        "states": [
            {
                "risk_state": state,
                "ui_label": sp.UI_LABELS[state],
                "description": STATE_DESCRIPTIONS[state],
            }
            for state in sp.STATES
        ],
        "evaluation_context": evaluation_context(),
        "honesty": {
            "tagline": TAGLINE,
            "risk_label": RISK_LABEL,
            "risk_help": RISK_HELP,
            "token_caption": TOKEN_CAPTION,
            "alternatives_label": ALTERNATIVES_LABEL,
            "agreement_note": AGREEMENT_NOTE,
            "limitations": list(LIMITATIONS),
        },
    }
