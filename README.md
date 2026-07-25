# Qwen3-4B resume screener QLoRA sprint code

This repo contains the Colab code and captured outputs for a small open-weight model sprint.

## What this proves

The goal was not to claim a production-ready hiring model. The goal was to close a practical gap: show that I can work hands-on with an open-weight model, train a small adapter, recover from notebook/runtime issues, publish the artifact, and evaluate it honestly.

## Model artifact

Public Hugging Face adapter: https://huggingface.co/arupkd/qwen3-4b-resume-screener-lora

## What is included

- `qwen3_4b_resume_screener_qlora.ipynb`: reconstructed notebook from the Colab run.
- `qwen3_4b_resume_screener_qlora.py`: script version of the notebook cells.
- `colab_output_log.md`: captured cell outputs from the notebook UI.
- `screenshots/`: visual proof from Colab and Hugging Face.

## Screenshot evidence

- `colab-gpu-runtime-t4.png`: the run used a Tesla T4 with CUDA available and bf16 support.
- `colab-model-load-vram.png`: Qwen3 model files loaded successfully; peak VRAM after 4-bit load was 2.72 GB.
- `colab-bf16-smoke-test.png`: the bf16 smoke test ran and showed peak VRAM of 5.26 GB.
- `colab-final-eval-panel.png`: final base-vs-adapter eval summary.
- `huggingface-public-model.png`: public Hugging Face model repo page.

## Architecture notes

Why QLoRA: full fine-tuning a 4B model is too heavy for a free Colab T4. QLoRA keeps the base model in 4-bit form and trains a small LoRA adapter.

Why an adapter: in an enterprise AI platform, base models and adapters should be governed separately. That makes model routing, rollback, evaluation, and cost attribution cleaner.

Why strict JSON: resume screening output needs to be parsed by software. A model that writes prose around the answer is harder to govern and harder to integrate.

Why before/after eval: training loss is not enough. The adapter must be compared with the base model on held-out examples.

Why the result is limited: the held-out eval has only 30 rows and the label quality needs more work. This is a workflow proof, not a production hiring decision system.

## Final observed eval

| Model | N | Strict JSON | Schema-valid | Decision accuracy |
|---|---:|---:|---:|---:|
| Base Qwen | 30 | 100.0% | 100.0% | 43.3% |
| Uploaded LoRA adapter | 30 | 100.0% | 100.0% | 46.7% |

The adapter improved decision accuracy by one extra correct answer out of 30. Small lift, real workflow.
