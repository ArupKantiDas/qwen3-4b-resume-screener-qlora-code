# Colab output log

Captured from the live Colab notebook UI. Secrets are not included.

## Cell 0
### Code
```python
!nvidia-smi
import torch
print("torch:", torch.__version__)
print("gpu:", torch.cuda.get_device_name(0))
cc = torch.cuda.get_device_capability(0)
print("compute capability:", cc)
print("bf16 supported:", torch.cuda.is_bf16_supported())
assert cc >= (7, 0), "This GPU is too old (P100/sm_60). Switch accelerator to T4."

Sat Jul 25 07:18:35 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |
| N/A   42C    P8             10W /   70W |       0MiB /  15360MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
torch: 2.11.0+cu128
gpu: Tesla T4
compute capability: (7, 5)
bf16 supported: True
```
### Output
```text
Sat Jul 25 07:18:35 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |
| N/A   42C    P8             10W /   70W |       0MiB /  15360MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
torch: 2.11.0+cu128
gpu: Tesla T4
compute capability: (7, 5)
bf16 supported: True
```

## Cell 1
### Code
```python
%pip install -q -U "trl==1.8.0" peft bitsandbytes datasets accelerate huggingface_hub
import trl, transformers, peft, bitsandbytes, torch
print({"trl": trl.__version__, "transformers": transformers.__version__,
       "peft": peft.__version__, "bnb": bitsandbytes.__version__, "torch": torch.__version__})

   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 863.2/863.2 kB 42.9 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 40.9/40.9 MB 19.2 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 555.1/555.1 kB 23.7 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 771.9/771.9 kB 26.2 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 50.1/50.1 MB 15.9 MB/s eta 0:00:00
{'trl': '1.8.0', 'transformers': '5.13.1', 'peft': '0.19.1', 'bnb': '0.50.0', 'torch': '2.11.0+cu128'}
```
### Output
```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 863.2/863.2 kB 42.9 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 40.9/40.9 MB 19.2 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 555.1/555.1 kB 23.7 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 771.9/771.9 kB 26.2 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 50.1/50.1 MB 15.9 MB/s eta 0:00:00
{'trl': '1.8.0', 'transformers': '5.13.1', 'peft': '0.19.1', 'bnb': '0.50.0', 'torch': '2.11.0+cu128'}
```

## Cell 2
### Code
```python
from google.colab import userdata
from huggingface_hub import login, whoami

token = userdata.get("HF_TOKEN")
assert token and token.startswith("hf_"), "HF_TOKEN secret not found or does not look like a Hugging Face token."
login(token=token, add_to_git_credential=False)
me = whoami()
print("Logged into Hugging Face as:", me["name"])

Logged into Hugging Face as: arupkd
```
### Output
```text
Logged into Hugging Face as: arupkd
```

## Cell 3
### Code
```python
from dataclasses import dataclass

@dataclass
class CFG:
    base_model   = "Qwen/Qwen3-4B-Instruct-2507"
    dataset_id   = "AzharAli05/Resume-Screening-Dataset"
    hub_id       = "arupkd/qwen3-4b-resume-screener-lora"
    n_train      = 1500
    n_val        = 200
    n_golden     = 30
    max_length   = 2048
    lora_r       = 16
    lora_alpha   = 32
    lora_dropout = 0.05
    lr           = 2e-4
    epochs       = 2
    micro_bs     = 1
    grad_accum   = 8
    seed         = 42

cfg = CFG()
print(cfg)

CFG()
```
### Output
```text
CFG()
```

## Cell 4
### Code
```python
import json, re
from datasets import load_dataset

raw = load_dataset(cfg.dataset_id, split="train").shuffle(seed=cfg.seed)
print(raw)
print(raw[0]["Decision"], "|", raw[0]["Reason_for_decision"][:80])

SYSTEM = """You are a resume screening engine. Given a job description and a resume, reply with a single JSON object and nothing else, in exactly this form:
{"decision": "select" | "reject", "reason": "<one short sentence>"}"""

def truncate(s, n):
    return s[:n]

def to_prompt_completion(ex):
    user = f"""### JOB TITLE
{ex['Role']}

### JOB DESCRIPTION
{truncate(ex['Job_Description'], 1500)}

### RESUME
{truncate(ex['Resume'], 4000)}

Screen this candidate."""
    target = json.dumps(
        {"decision": ex["Decision"].strip().lower(),
         "reason": ex["Reason_for_decision"].strip()},
        ensure_ascii=False,
    )
    return {
        "prompt":     [{"role": "system", "content": SYSTEM},
                       {"role": "user",   "content": user}],
        "completion": [{"role": "assistant", "content": target}],
    }

clean = raw.filter(lambda e: e["Decision"] and e["Decision"].strip().lower() in {"select", "reject"}
                             and e["Resume"] and e["Job_Description"] and e["Reason_for_decision"])
print("usable rows:", len(clean))

ds = clean.map(to_prompt_completion, remove_columns=clean.column_names)

train_ds  = ds.select(range(cfg.n_train))
val_ds    = ds.select(range(cfg.n_train, cfg.n_train + cfg.n_val))
golden_ds = clean.select(range(cfg.n_train + cfg.n_val,
                               cfg.n_train + cfg.n_val + cfg.n_golden))
print(len(train_ds), len(val_ds), len(golden_ds))
print(train_ds[0]["completion"])

Dataset({
    features: ['Role', 'Resume', 'Decision', 'Reason_for_decision', 'Job_Description'],
    num_rows: 10174
})
reject | Lacked leadership skills for a senior position.
usable rows: 10174
1500 200 30
[{'role': 'assistant', 'content': '{"decision": "reject", "reason": "Lacked leadership skills for a senior position."}'}]
```
### Output
```text
Dataset({
    features: ['Role', 'Resume', 'Decision', 'Reason_for_decision', 'Job_Description'],
    num_rows: 10174
})
reject | Lacked leadership skills for a senior position.
usable rows: 10174
1500 200 30
[{'role': 'assistant', 'content': '{"decision": "reject", "reason": "Lacked leadership skills for a senior position."}'}]
```

## Cell 5
### Code
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    cfg.base_model,
    quantization_config=bnb,
    dtype=torch.float16,
    device_map={"": 0},
    attn_implementation="sdpa",
)
model.config.use_cache = False

print(f"peak VRAM after load: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
```

## Cell 6
### Code
```python
import torch
print("model in globals:", "model" in globals())
print("tokenizer in globals:", "tokenizer" in globals())
if "model" in globals():
    print("model type:", type(model).__name__)
    print("model device:", next(model.parameters()).device)
    print(f"current allocated VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"peak allocated VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

model in globals: True
tokenizer in globals: True
model type: Qwen3ForCausalLM
model device: cuda:0
current allocated VRAM: 2.68 GB
peak allocated VRAM: 2.72 GB
```
### Output
```text
model in globals: True
tokenizer in globals: True
model type: Qwen3ForCausalLM
model device: cuda:0
current allocated VRAM: 2.68 GB
peak allocated VRAM: 2.72 GB
```

## Cell 7
### Code
```python
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

peft_config = LoraConfig(
    r=cfg.lora_r,
    lora_alpha=cfg.lora_alpha,
    lora_dropout=cfg.lora_dropout,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
print(f"VRAM after LoRA setup: {torch.cuda.memory_allocated()/1e9:.2f} GB")

trainable params: 33,030,144 || all params: 4,055,498,240 || trainable%: 0.8145
VRAM after LoRA setup: 3.59 GB
```
### Output
```text
trainable params: 33,030,144 || all params: 4,055,498,240 || trainable%: 0.8145
VRAM after LoRA setup: 3.59 GB
```

## Cell 8
### Code
```python
from trl import SFTTrainer, SFTConfig
import inspect
print("SFTConfig has max_length:", "max_length" in inspect.signature(SFTConfig.__init__).parameters)
print("SFTConfig has completion_only_loss:", "completion_only_loss" in inspect.signature(SFTConfig.__init__).parameters)
print("SFTTrainer has processing_class:", "processing_class" in inspect.signature(SFTTrainer.__init__).parameters)
print("SFTTrainer has tokenizer:", "tokenizer" in inspect.signature(SFTTrainer.__init__).parameters)

SFTConfig has max_length: True
SFTConfig has completion_only_loss: True
SFTTrainer has processing_class: True
SFTTrainer has tokenizer: False
```
### Output
```text
SFTConfig has max_length: True
SFTConfig has completion_only_loss: True
SFTTrainer has processing_class: True
SFTTrainer has tokenizer: False
```

## Cell 9
### Code
```python
from trl import SFTTrainer, SFTConfig

smoke_args = SFTConfig(
    output_dir="smoke-qwen3-resume-lora",
    max_steps=5,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=cfg.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    max_grad_norm=0.3,
    optim="paged_adamw_8bit",
    max_length=1024,
    packing=False,
    completion_only_loss=True,
    gradient_checkpointing=True,
    fp16=True,
    bf16=False,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    seed=cfg.seed,
)

smoke_trainer = SFTTrainer(
    model=model,
    args=smoke_args,
    train_dataset=train_ds.select(range(50)),
    processing_class=tokenizer,
)

smoke_result = smoke_trainer.train()
print(smoke_result.metrics)
print(f"VRAM after smoke test: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
```

## Cell 10
### Code
```python
import torch
from collections import Counter

before = Counter(str(p.dtype) for p in model.parameters() if p.requires_grad)
print("trainable dtypes before:", before)

for p in model.parameters():
    if p.requires_grad and p.dtype == torch.bfloat16:
        p.data = p.data.float()

# Also keep any fp16 LoRA params as fp32 for stable adapter training with fp16 AMP.
for p in model.parameters():
    if p.requires_grad and p.dtype == torch.float16:
        p.data = p.data.float()

after = Counter(str(p.dtype) for p in model.parameters() if p.requires_grad)
print("trainable dtypes after:", after)

trainable dtypes before: Counter({'torch.bfloat16': 504})
trainable dtypes after: Counter({'torch.float32': 504})
```
### Output
```text
trainable dtypes before: Counter({'torch.bfloat16': 504})
trainable dtypes after: Counter({'torch.float32': 504})
```

## Cell 11
### Code
```python
from trl import SFTTrainer, SFTConfig

smoke_args = SFTConfig(
    output_dir="smoke-qwen3-resume-lora-fp32-adapters",
    max_steps=5,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=cfg.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    max_grad_norm=0.3,
    optim="paged_adamw_8bit",
    max_length=1024,
    packing=False,
    completion_only_loss=True,
    gradient_checkpointing=True,
    fp16=True,
    bf16=False,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    seed=cfg.seed,
)

smoke_trainer = SFTTrainer(
    model=model,
    args=smoke_args,
    train_dataset=train_ds.select(range(50)),
    processing_class=tokenizer,
)

smoke_result = smoke_trainer.train()
print(smoke_result.metrics)
print(f"VRAM after smoke test: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
```

## Cell 12
### Code
```python
from trl import SFTTrainer, SFTConfig

smoke_args_bf16 = SFTConfig(
    output_dir="smoke-qwen3-resume-lora-bf16",
    max_steps=5,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=cfg.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    max_grad_norm=0.3,
    optim="paged_adamw_8bit",
    max_length=1024,
    packing=False,
    completion_only_loss=True,
    gradient_checkpointing=True,
    fp16=False,
    bf16=True,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    seed=cfg.seed,
)

smoke_trainer_bf16 = SFTTrainer(
    model=model,
    args=smoke_args_bf16,
    train_dataset=train_ds.select(range(50)),
    processing_class=tokenizer,
)

smoke_result_bf16 = smoke_trainer_bf16.train()
print(smoke_result_bf16.metrics)
print(f"VRAM after bf16 smoke test: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
```

## Cell 13
### Code
```python
from trl import SFTTrainer, SFTConfig

train_args = SFTConfig(
    output_dir="qwen3-4b-resume-lora",
    num_train_epochs=cfg.epochs,
    per_device_train_batch_size=cfg.micro_bs,
    gradient_accumulation_steps=cfg.grad_accum,
    learning_rate=cfg.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    max_grad_norm=0.3,
    optim="paged_adamw_8bit",
    max_length=cfg.max_length,
    packing=False,
    completion_only_loss=True,
    gradient_checkpointing=True,
    fp16=False,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    report_to="none",
    seed=cfg.seed,
)

trainer = SFTTrainer(
    model=model,
    args=train_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
)

result = trainer.train()
print(result.metrics)
print(f"PEAK VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
```

## Cell 14
### Code
```python
from pathlib import Path
from huggingface_hub import HfApi, create_repo
import torch

repo_id = globals().get("hub_id", "arupkd/qwen3-4b-resume-screener-lora")
adapter_dir = Path("/content/qwen3-4b-resume-screener-lora-final")
training_dir = Path("/content/qwen3-4b-resume-lora")

print("Diagnostic before save/upload")
print("repo_id:", repo_id)
print("trainer global_step:", getattr(getattr(trainer, "state", None), "global_step", None))
print("training_dir exists:", training_dir.exists())
if training_dir.exists():
    print("training_dir entries:", [p.name for p in sorted(training_dir.iterdir())])

try:
    model.zero_grad(set_to_none=True)
except TypeError:
    model.zero_grad()
model.eval()

adapter_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)

readme = """---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
tags:
- qlora
- lora
- resume-screening
- text-generation
---

# Qwen3 4B Resume Screener QLoRA Adapter

This repository contains a LoRA adapter fine-tuned from Qwen/Qwen3-4B-Instruct-2507 for a resume-screening JSON-output task.

Task: read a job role, job description, and resume. Return strict JSON with decision and reason fields.

Training summary:
- Method: QLoRA / PEFT LoRA
- Train examples: 1,500
- Validation examples: 200
- Held-out golden eval examples: 30
- Epochs: 2
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Final visible validation loss: 0.163954
- Final visible mean token accuracy: 0.930803
- Peak VRAM observed: 5.51 GB

Limitations: this is a learning and portfolio artifact, not a production hiring system. Do not use it for real employment decisions without bias, privacy, legal, and human-review controls.
"""
(adapter_dir / "README.md").write_text(readme, encoding="utf-8")

print()
print("Saved adapter folder:", adapter_dir)
print("Local files:")
for p in sorted(adapter_dir.iterdir()):
    size_mb = p.stat().st_size / 1e6 if p.is_file() else 0
    print(f"- {p.name} ({size_mb:.2f} MB)")

create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
api = HfApi()
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(adapter_dir),
    commit_message="Upload trained QLoRA resume screener adapter",
)

info = api.model_info(repo_id)
print()
print("Uploaded to:", "https://huggingface.co/" + repo_id)
print("Repo files:")
for sibling in sorted(info.siblings, key=lambda s: s.rfilename):
    print("-", sibling.rfilename)


Diagnostic before save/upload
repo_id: arupkd/qwen3-4b-resume-screener-lora
trainer global_step: 2
training_dir exists: True
training_dir entries: ['README.md', 'checkpoint-300', 'checkpoint-376']

Saved adapter folder: /content/qwen3-4b-resume-screener-lora-final
Local files:
- README.md (0.00 MB)
- adapter_config.json (0.00 MB)
- adapter_model.safetensors (66.13 MB)
- chat_template.jinja (0.00 MB)
- tokenizer.json (11.42 MB)
- tokenizer_config.json (0.00 MB)

Uploaded to: https://huggingface.co/arupkd/qwen3-4b-resume-screener-lora
Repo files:
- .gitattributes
- README.md
- adapter_config.json
- adapter_model.safetensors
- chat_template.jinja
- tokenizer.json
- tokenizer_config.json
```
### Output
```text
Diagnostic before save/upload
repo_id: arupkd/qwen3-4b-resume-screener-lora
trainer global_step: 2
training_dir exists: True
training_dir entries: ['README.md', 'checkpoint-300', 'checkpoint-376']

Saved adapter folder: /content/qwen3-4b-resume-screener-lora-final
Local files:
- README.md (0.00 MB)
- adapter_config.json (0.00 MB)
- adapter_model.safetensors (66.13 MB)
- chat_template.jinja (0.00 MB)
- tokenizer.json (11.42 MB)
- tokenizer_config.json (0.00 MB)

Uploaded to: https://huggingface.co/arupkd/qwen3-4b-resume-screener-lora
Repo files:
- .gitattributes
- README.md
- adapter_config.json
- adapter_model.safetensors
- chat_template.jinja
- tokenizer.json
- tokenizer_config.json
```

## Cell 15
### Code
```python
from pathlib import Path
from huggingface_hub import HfApi, create_repo
import shutil

repo_id = globals().get("hub_id", "arupkd/qwen3-4b-resume-screener-lora")
checkpoint_dir = Path("/content/qwen3-4b-resume-lora/checkpoint-376")
upload_dir = Path("/content/qwen3-4b-resume-screener-lora-checkpoint-376-upload")

if not checkpoint_dir.exists():
    raise FileNotFoundError(f"Missing final checkpoint: {checkpoint_dir}")

print("Using clean final checkpoint:", checkpoint_dir)
print("Checkpoint files:")
for p in sorted(checkpoint_dir.iterdir()):
    size_mb = p.stat().st_size / 1e6 if p.is_file() else 0
    print(f"- {p.name} ({size_mb:.2f} MB)")

upload_dir.mkdir(parents=True, exist_ok=True)

# Copy only model-card and adapter/tokenizer files wanted in the Hugging Face repo.
wanted = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
]
for name in wanted:
    src = checkpoint_dir / name
    if src.exists():
        shutil.copy2(src, upload_dir / name)

# If tokenizer files were not saved in the checkpoint, reuse the tokenizer object.
if not (upload_dir / "tokenizer.json").exists():
    tokenizer.save_pretrained(upload_dir)

readme = """---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
tags:
- qlora
- lora
- resume-screening
- text-generation
---

# Qwen3 4B Resume Screener QLoRA Adapter

This repository contains the final checkpoint-376 LoRA adapter fine-tuned from Qwen/Qwen3-4B-Instruct-2507 for a resume-screening JSON-output task.

Task: read a job role, job description, and resume. Return strict JSON with decision and reason fields.

Training summary:
- Source checkpoint: qwen3-4b-resume-lora/checkpoint-376
- Method: QLoRA / PEFT LoRA
- Train examples: 1,500
- Validation examples: 200
- Held-out golden eval examples: 30
- Epochs: 2
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Final visible validation loss: 0.163954
- Final visible mean token accuracy: 0.930803
- Peak VRAM observed: 5.51 GB

Limitations: this is a learning and portfolio artifact, not a production hiring system. Do not use it for real employment decisions without bias, privacy, legal, and human-review controls.
"""
(upload_dir / "README.md").write_text(readme, encoding="utf-8")

print()
print("Clean upload folder:", upload_dir)
print("Upload files:")
for p in sorted(upload_dir.iterdir()):
    size_mb = p.stat().st_size / 1e6 if p.is_file() else 0
    print(f"- {p.name} ({size_mb:.2f} MB)")

create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
api = HfApi()
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(upload_dir),
    commit_message="Upload clean checkpoint-376 QLoRA adapter",
)

info = api.model_info(repo_id)
print()
print("Uploaded clean checkpoint to:", "https://huggingface.co/" + repo_id)
print("Repo files:")
for sibling in sorted(info.siblings, key=lambda s: s.rfilename):
    print("-", sibling.rfilename)


Using clean final checkpoint: /content/qwen3-4b-resume-lora/checkpoint-376
Checkpoint files:
- README.md (0.01 MB)
- adapter_config.json (0.00 MB)
- adapter_model.safetensors (66.13 MB)
- chat_template.jinja (0.00 MB)
- optimizer.pt (67.69 MB)
- rng_state.pth (0.01 MB)
- scheduler.pt (0.00 MB)
- tokenizer.json (11.42 MB)
- tokenizer_config.json (0.00 MB)
- trainer_state.json (0.01 MB)
- training_args.bin (0.01 MB)

Clean upload folder: /content/qwen3-4b-resume-screener-lora-checkpoint-376-upload
Upload files:
- README.md (0.00 MB)
- adapter_config.json (0.00 MB)
- adapter_model.safetensors (66.13 MB)
- chat_template.jinja (0.00 MB)
- tokenizer.json (11.42 MB)
- tokenizer_config.json (0.00 MB)

Uploaded clean checkpoint to: https://huggingface.co/arupkd/qwen3-4b-resume-screener-lora
Repo files:
- .gitattributes
- README.md
- adapter_config.json
- adapter_model.safetensors
- chat_template.jinja
- tokenizer.json
- tokenizer_config.json
```
### Output
```text
Using clean final checkpoint: /content/qwen3-4b-resume-lora/checkpoint-376
Checkpoint files:
- README.md (0.01 MB)
- adapter_config.json (0.00 MB)
- adapter_model.safetensors (66.13 MB)
- chat_template.jinja (0.00 MB)
- optimizer.pt (67.69 MB)
- rng_state.pth (0.01 MB)
- scheduler.pt (0.00 MB)
- tokenizer.json (11.42 MB)
- tokenizer_config.json (0.00 MB)
- trainer_state.json (0.01 MB)
- training_args.bin (0.01 MB)

Clean upload folder: /content/qwen3-4b-resume-screener-lora-checkpoint-376-upload
Upload files:
- README.md (0.00 MB)
- adapter_config.json (0.00 MB)
- adapter_model.safetensors (66.13 MB)
- chat_template.jinja (0.00 MB)
- tokenizer.json (11.42 MB)
- tokenizer_config.json (0.00 MB)

Uploaded clean checkpoint to: https://huggingface.co/arupkd/qwen3-4b-resume-screener-lora
Repo files:
- .gitattributes
- README.md
- adapter_config.json
- adapter_model.safetensors
- chat_template.jinja
- tokenizer.json
- tokenizer_config.json
```

## Cell 16
### Code
```python
import gc, json, re, time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
base_model_id = globals().get("base_model", "Qwen/Qwen3-4B-Instruct-2507")
adapter_repo_id = globals().get("hub_id", "arupkd/qwen3-4b-resume-screener-lora")
eval_n = min(30, len(golden_ds))
results_dir = Path("/content/resume-screener-eval-results")
results_dir.mkdir(parents=True, exist_ok=True)
print("Eval setup")
print("base_model_id:", base_model_id)
print("adapter_repo_id:", adapter_repo_id)
print("eval_n:", eval_n)
# Free the previous training objects so the fresh eval load has room on the T4.
for name in ["trainer", "smoke_trainer", "smoke_trainer_retry", "smoke_trainer_bf16"]:
    if name in globals():
        del globals()[name]
if "model" in globals():
    del globals()["model"]
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()
bnb_eval_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
eval_tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
if eval_tokenizer.pad_token is None:
    eval_tokenizer.pad_token = eval_tokenizer.eos_token
def prompt_text(ex):
    pc = to_prompt_completion(ex)
    messages = pc["prompt"]
    try:
        return eval_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return eval_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
def target_json(ex):
    return json.loads(to_prompt_completion(ex)["completion"][0]["content"])
def parse_output(text):
    stripped = text.strip()
    strict_obj = None
    strict_ok = False
    try:
        strict_obj = json.loads(stripped)
        strict_ok = isinstance(strict_obj, dict)
    except Exception:
        strict_obj = None
    # A forgiving parse is useful for schema/decision analysis, but strict_json uses the exact parse above.
    obj = strict_obj
    if obj is None:
        match = re.search(r"{.*}", stripped, flags=re.S)
        if match:
            try:
                obj = json.loads(match.group(0))
            except Exception:
                obj = None
    schema_ok = isinstance(obj, dict) and obj.get("decision") in {"select", "reject"} and isinstance(obj.get("reason"), str)
    return strict_ok, schema_ok, obj
@torch.inference_mode()
def generate_one(model_for_eval, ex, max_new_tokens=96):
    text = prompt_text(ex)
    inputs = eval_tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model_for_eval.device)
    out = model_for_eval.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=eval_tokenizer.pad_token_id,
        eos_token_id=eval_tokenizer.eos_token_id,
    )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return eval_tokenizer.decode(gen, skip_special_tokens=True).strip()
def evaluate_model(label, model_for_eval):
    rows = []
    start = time.time()
    for i in range(eval_n):
        ex = golden_ds[i]
        tgt = target_json(ex)
        pred_text = generate_one(model_for_eval, ex)
        strict_ok, schema_ok, obj = parse_output(pred_text)
        pred_decision = obj.get("decision") if isinstance(obj, dict) else None
        rows.append({
            "model": label,
            "idx": i,
            "role": ex.get("Role", ""),
            "target_decision": tgt.get("decision"),
            "pred_decision": pred_decision,
            "strict_json": strict_ok,
            "schema_valid": schema_ok,
            "decision_correct": pred_decision == tgt.get("decision"),
            "target_reason": tgt.get("reason", ""),
            "prediction": pred_text,
        })
        print(f"{label} {i+1}/{eval_n}: target={tgt.get('decision')} pred={pred_decision} strict={strict_ok} schema={schema_ok}")
    elapsed = time.time() - start
    df = pd.DataFrame(rows)
    summary = {
        "model": label,
        "n": len(df),
        "strict_json_rate": float(df["strict_json"].mean()) if len(df) else 0.0,
        "schema_valid_rate": float(df["schema_valid"].mean()) if len(df) else 0.0,
        "decision_accuracy": float(df["decision_correct"].mean()) if len(df) else 0.0,
        "elapsed_seconds": elapsed,
    }
    print(label, "summary:", json.dumps(summary, indent=2))
    return df, summary
print("Loading fresh 4-bit base model for eval...")
base_eval_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_eval_config,
    device_map="auto",
    trust_remote_code=True,
)
base_eval_model.eval()
base_df, base_summary = evaluate_model("base", base_eval_model)
print("Attaching uploaded adapter for fine-tuned eval...")
adapter_eval_model = PeftModel.from_pretrained(base_eval_model, adapter_repo_id)
adapter_eval_model.eval()
adapter_df, adapter_summary = evaluate_model("adapter", adapter_eval_model)
all_df = pd.concat([base_df, adapter_df], ignore_index=True)
summary_df = pd.DataFrame([base_summary, adapter_summary])
all_df.to_csv(results_dir / "golden_eval_predictions.csv", index=False)
summary_df.to_csv(results_dir / "golden_eval_summary.csv", index=False)
import gc, json, re, time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
base_model_id = globals().get("base_model", "Qwen/Qwen3-4B-Instruct-2507")
adapter_repo_id = globals().get("hub_id", "arupkd/qwen3-4b-resume-screener-lora")
eval_n = min(30, len(golden_ds))
results_dir = Path("/content/resume-screener-eval-results")
results_dir.mkdir(parents=True, exist_ok=True)
print("Eval setup")
print("base_model_id:", base_model_id)
print("adapter_repo_id:", adapter_repo_id)
print("eval_n:", eval_n)
for name in ["trainer", "smoke_trainer", "smoke_trainer_retry", "smoke_trainer_bf16"]:
    if name in globals():
        del globals()[name]
if "model" in globals():
    del globals()["model"]
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()
bnb_eval_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
eval_tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
if eval_tokenizer.pad_token is None:
    eval_tokenizer.pad_token = eval_tokenizer.eos_token
def prompt_text(ex):
    pc = to_prompt_completion(ex)
    messages = pc["prompt"]
    try:
        return eval_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return eval_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
def target_json(ex):
    return json.loads(to_prompt_completion(ex)["completion"][0]["content"])
def parse_output(text):
    stripped = text.strip()
    strict_obj = None
    try:
        strict_obj = json.loads(stripped)
    except Exception:
        strict_obj = None
    strict_ok = isinstance(strict_obj, dict)
    obj = strict_obj
    if obj is None:
        match = re.search(r"{.*}", stripped, flags=re.S)
        if match:
            try:
                obj = json.loads(match.group(0))
            except Exception:
                obj = None
    schema_ok = isinstance(obj, dict) and obj.get("decision") in {"select", "reject"} and isinstance(obj.get("reason"), str)
    return strict_ok, schema_ok, obj
@torch.inference_mode()
def generate_one(model_for_eval, ex, max_new_tokens=96):
    text = prompt_text(ex)
    inputs = eval_tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model_for_eval.device)
    out = model_for_eval.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=eval_tokenizer.pad_token_id,
        eos_token_id=eval_tokenizer.eos_token_id,
    )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return eval_tokenizer.decode(gen, skip_special_tokens=True).strip()
def evaluate_model(label, model_for_eval):
    rows = []
    start = time.time()
    for i in range(eval_n):
        ex = golden_ds[i]
        tgt = target_json(ex)
        pred_text = generate_one(model_for_eval, ex)
        strict_ok, schema_ok, obj = parse_output(pred_text)
        pred_decision = obj.get("decision") if isinstance(obj, dict) else None
        rows.append({
            "model": label,
            "idx": i,
            "role": ex.get("Role", ""),
            "target_decision": tgt.get("decision"),
            "pred_decision": pred_decision,
            "strict_json": strict_ok,
            "schema_valid": schema_ok,
            "decision_correct": pred_decision == tgt.get("decision"),
            "target_reason": tgt.get("reason", ""),
            "prediction": pred_text,
        })
        print(f"{label} {i+1}/{eval_n}: target={tgt.get('decision')} pred={pred_decision} strict={strict_ok} schema={schema_ok}")
    elapsed = time.time() - start
    df = pd.DataFrame(rows)
    summary = {
        "model": label,
        "n": len(df),
        "strict_json_rate": float(df["strict_json"].mean()) if len(df) else 0.0,
        "schema_valid_rate": float(df["schema_valid"].mean()) if len(df) else 0.0,
        "decision_accuracy": float(df["decision_correct"].mean()) if len(df) else 0.0,
        "elapsed_seconds": elapsed,
    }
    print(label, "summary:", json.dumps(summary, indent=2))
    return df, summary
print("Loading fresh 4-bit base model for eval...")
base_eval_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_eval_config,
    device_map="auto",
    trust_remote_code=True,
)
base_eval_model.eval()
base_df, base_summary = evaluate_model("base", base_eval_model)
print("Attaching uploaded adapter for fine-tuned eval...")
adapter_eval_model = PeftModel.from_pretrained(base_eval_model, adapter_repo_id)
adapter_eval_model.eval()
adapter_df, adapter_summary = evaluate_model("adapter", adapter_eval_model)
all_df = pd.concat([base_df, adapter_df], ignore_index=True)
summary_df = pd.DataFrame([base_summary, adapter_summary])
all_df.to_csv(results_dir / "golden_eval_predictions.csv", index=False)
summary_df.to_csv(results_dir / "golden_eval_summary.csv", index=False)
(results_dir / "golden_eval_summary.json").write_text(json.dumps([base_summary, adapter_summary], indent=2), encoding="utf-8")
print()
print("FINAL SUMMARY")
print(summary_df.to_string(index=False))
print()
print("Saved files:")
for p in sorted(results_dir.iterdir()):
    print("-", p)
```

## Cell 17
### Code
```python
from pathlib import Path
import json, pandas as pd
results_dir = Path("/content/resume-screener-eval-results")
print("results_dir exists:", results_dir.exists())
if results_dir.exists():
    print("files:", [p.name for p in sorted(results_dir.iterdir())])
summary_path = results_dir / "golden_eval_summary.json"
if summary_path.exists():
    print("summary json:")
    print(summary_path.read_text())
elif "summary_df" in globals():
    print("summary_df from memory:")
    print(summary_df.to_string(index=False))
else:
    print("No saved summary file found; visible notebook output still contains the first completed summary.")


results_dir exists: True
files: ['golden_eval_predictions.csv', 'golden_eval_summary.csv']
summary_df from memory:
  model  n  strict_json_rate  schema_valid_rate  decision_accuracy  elapsed_seconds
   base 30               1.0                1.0           0.433333       196.843638
adapter 30               1.0                1.0           0.466667       183.433085
```
### Output
```text
results_dir exists: True
files: ['golden_eval_predictions.csv', 'golden_eval_summary.csv']
summary_df from memory:
  model  n  strict_json_rate  schema_valid_rate  decision_accuracy  elapsed_seconds
   base 30               1.0                1.0           0.433333       196.843638
adapter 30               1.0                1.0           0.466667       183.433085
```

## Cell 18
### Code
```python
from huggingface_hub import HfApi
from pathlib import Path
import json
repo_id = globals().get("hub_id", "arupkd/qwen3-4b-resume-screener-lora")
readme_path = Path("/content/qwen3-4b-resume-screener-final-model-card.md")
readme = """---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
tags:
- qlora
- lora
- resume-screening
- text-generation
- portfolio-project
---
# Qwen3 4B Resume Screener QLoRA Adapter
This repository contains the final checkpoint-376 LoRA adapter fine-tuned from Qwen/Qwen3-4B-Instruct-2507 for a resume-screening JSON-output task.
## Task
Input: job role, job description, and resume.
Output: strict JSON with two fields:
- decision: select or reject
- reason: one short sentence
## Training Summary
- Source checkpoint: qwen3-4b-resume-lora/checkpoint-376
- Method: QLoRA / PEFT LoRA
- Dataset: AzharAli05/Resume-Screening-Dataset
- Train examples: 1,500
- Validation examples: 200
- Held-out golden eval examples: 30
- Epochs: 2
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Final visible validation loss: 0.163954
- Final visible mean token accuracy: 0.930803
- Peak VRAM observed: 5.51 GB on a Colab T4
## Final Evaluation
The final evaluation compared the base model against the uploaded adapter on 30 held-out golden examples using deterministic generation.
| Model | N | Strict JSON rate | Schema-valid rate | Decision accuracy |
|---|---:|---:|---:|---:|
| Base Qwen | 30 | 100.0% | 100.0% | 43.3% |
| Uploaded LoRA adapter | 30 | 100.0% | 100.0% | 46.7% |
## Interpretation
The project succeeded as an end-to-end QLoRA workflow: data shaping, free-GPU training, precision debugging, checkpoint recovery, adapter upload, and before/after evaluation all completed.
The accuracy gain is modest: +3.3 percentage points, or one extra correct example out of 30. The adapter preserved perfect JSON/schema compliance on this small eval set, but it did not produce a dramatic decision-accuracy improvement.
A stronger next iteration would focus on cleaner labels, more held-out examples, prompt/label analysis, and a larger or better-balanced training sample before retraining.
## Limitations
This is a learning and portfolio artifact, not a production hiring system. It should not be used for real employment decisions without bias testing, privacy review, legal review, and human oversight.
The 30-example eval is intentionally small for a fast sprint, so the measured accuracy should be treated as directional rather than definitive.
## How To Load
Use the base model together with this PEFT adapter.
Python sketch:
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    model = PeftModel.from_pretrained(base, "arupkd/qwen3-4b-resume-screener-lora")
"""
readme_path.write_text(readme, encoding="utf-8")
api = HfApi()
api.upload_file(
    path_or_fileobj=str(readme_path),
    path_in_repo="README.md",
    repo_id=repo_id,
    repo_type="model",
    commit_message="Update model card with final evaluation results",
)
info = api.model_info(repo_id)
print("Updated README for:", "https://huggingface.co/" + repo_id)
print("Repo files:")
for sibling in sorted(info.siblings, key=lambda s: s.rfilename):
    print("-", sibling.rfilename)
Updated README for: https://huggingface.co/arupkd/qwen3-4b-resume-screener-lora
Repo files:
- .gitattributes
- README.md
- adapter_config.json
- adapter_model.safetensors
- chat_template.jinja
- tokenizer.json
- tokenizer_config.json
```
### Output
```text
Updated README for: https://huggingface.co/arupkd/qwen3-4b-resume-screener-lora
Repo files:
- .gitattributes
- README.md
- adapter_config.json
- adapter_model.safetensors
- chat_template.jinja
- tokenizer.json
- tokenizer_config.json
```
