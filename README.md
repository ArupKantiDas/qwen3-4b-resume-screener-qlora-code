# Qwen3-4B resume screener QLoRA sprint code

This repo contains the Colab code and captured outputs for a small open-weight model sprint.

## Evidence trail

- [Decision-led case study](https://arupdas.com/work/qwen-qlora-model-lifecycle?utm_source=github&utm_medium=referral&utm_campaign=decision_series&utm_content=qwen_qlora)
- [LinkedIn decision post](https://www.linkedin.com/feed/update/urn:li:activity:7486989841176518656/)
- [Public LoRA adapter](https://huggingface.co/arupkd/qwen3-4b-resume-screener-lora)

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

## Options and tradeoffs considered

| Option | Why consider it | Tradeoff | Decision |
|---|---|---|---|
| Hosted API only | Fastest path and strong general models | Does not prove open-weight model handling | Not enough for this proof |
| Full fine-tune | Maximum control over all weights | Too heavy for a free T4 and harder to govern quickly | Rejected for this sprint |
| QLoRA adapter | Fits a T4 and creates a real open-weight artifact | Quality depends heavily on data and eval quality | Chosen |
| RAG-only | Good when facts must stay fresh or private | Does not prove fine-tuning skill | Not the right proof |
| Larger model | Likely better raw quality | Higher cost and slower iteration | Later option |

## What I would do differently in production

- Use approved datasets, protect PII, and track data lineage.
- Expand the eval set well beyond 30 examples.
- Add slice metrics, adversarial cases, and regression tests in CI.
- Run bias and adverse-impact checks before any employment workflow use.
- Serve the model through a gateway with tenant, prompt, model, adapter, output, parse, and cost logs.
- Keep a human review path, rollback plan, and clear owner for every deployed model version.

## MLOps when an open model is involved

Open-model MLOps is artifact lifecycle management. The platform has to track more than prompt text.

- Pin the base model revision, adapter checkpoint, tokenizer, prompt template, dataset snapshot, and eval set.
- Keep the base model and LoRA adapter as separate versioned artifacts.
- Promote adapters only after CI gates pass: JSON validity, schema validity, task metrics, bias checks, and regression tests.
- Use a model gateway to log model version, adapter version, prompt version, parse result, latency, cost, tenant, and user context.
- Check model license, dependency versions, downloaded files, secrets handling, and artifact storage rules.
- Keep rollback simple: a bad adapter should be removable without rebuilding the whole product.

## Final observed eval

| Model | N | Strict JSON | Schema-valid | Decision accuracy |
|---|---:|---:|---:|---:|
| Base Qwen | 30 | 100.0% | 100.0% | 43.3% |
| Uploaded LoRA adapter | 30 | 100.0% | 100.0% | 46.7% |

The adapter improved decision accuracy by one extra correct answer out of 30. Small lift, real workflow.
