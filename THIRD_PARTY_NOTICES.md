# Third-party notices

The MIT License in [`LICENSE`](LICENSE) covers the code and documentation written for this project. It does not relicense, and grants no rights in, any of the third-party material below. Each remains under its own license and terms, which you must check and follow yourself.

## Not distributed by this repository

This repository contains no model weights and no raw or processed dataset files. They are downloaded separately by the user into git-ignored folders (`hf_cache/`, `data/raw/`, `data/processed/`) and remain subject to their own terms.

| Material | Used for | Pinned source | Terms |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct (Qwen team, Alibaba Cloud) | Answer and sample generation | `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | The license on its Hugging Face model card |
| cross-encoder/nli-deberta-v3-small (Sentence Transformers; based on Microsoft DeBERTa-v3) | Grouping answers by meaning | `cross-encoder/nli-deberta-v3-small`, revision `fa2804872c3b4bd748f38c0185cc85775361e735` | The license on its Hugging Face model card |
| TriviaQA (Joshi et al., 2017), `unfiltered.nocontext` | Training, calibration and final-test questions | Pinned in `data/manifests/triviaqa_unfiltered_nocontext.json` | The dataset's own license and terms |

Model outputs and evaluation results reported in `docs/` were produced with these models and this dataset; they are summaries and aggregate statistics and are not a redistribution of the models or the dataset. The tracked manifests in `data/manifests/` hold hashes, counts and digests, not dataset records.

## Software dependencies

Python packages (pinned in the `requirements-*.txt` files) and frontend packages (pinned in `frontend/package-lock.json`) are installed by the user and are not vendored here. Each is distributed under its own license, recorded in its package metadata.

## Fonts in the built page

The built frontend (`frontend/dist`, generated and not tracked) bundles two typefaces from their npm packages as same-origin files: Bricolage Grotesque (`@fontsource-variable/bricolage-grotesque`) and JetBrains Mono (`@fontsource-variable/jetbrains-mono`). Both are licensed under the SIL Open Font License 1.1; the license text ships in each package's `LICENSE` file.
