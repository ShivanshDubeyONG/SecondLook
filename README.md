# SecondLook

**Visualizing and Evaluating Uncertainty in Language-Model Answers**

> *A confidence signal, not a truth detector.*

SecondLook is an interactive question-answering system that combines token-level confidence and semantic disagreement to identify answers worth verifying. It calibrates and evaluates that uncertainty signal using held-out QA datasets, while documenting confident mistakes and domain failures.

> **Note:** SecondLook measures model uncertainty—not factual truth. A confident answer can still be wrong.

## Core Idea

- **Token Uncertainty:** Exposes next-token probabilities, entropy, and alternative tokens considered during generation.
- **Semantic Disagreement:** Samples multiple answers for the same question and groups them by meaning using bidirectional Natural Language Inference (NLI).
- **Calibrated Risk & Evaluation:** Combines uncertainty signals with logistic regression + Platt scaling, evaluated on held-out datasets (AUROC, AUPRC, ECE, Brier score, and selective-accuracy curves).
- **Honest UI States:** Categorizes outputs as **Consistent**, **Uncertain**, or **Can't tell**, alongside documented failure modes.

## Status

Initial repository setup. Architecture and implementation in progress.
