# Offline Setup

Use this once while you still have internet. After that, the notebooks use local packages, local generated datasets, and optional local model files.

## 1. Install The Python Environment

```bash
cd /Users/tejo/projects/mlearning
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Generate Local Lesson Data

```bash
python scripts/prepare_offline_assets.py
```

This writes small local files under `data/offline/`, including tabular toy datasets, a tiny text corpus, mini RAG documents, instruction examples, and research-topic project ideas.

## 3. Cache Python Packages For No-Internet Installs

```bash
bash scripts/build_wheelhouse.sh
```

Later, on the same machine and Python/platform, install without internet:

```bash
source .venv/bin/activate
python -m pip install --no-index --find-links vendor/wheels -r requirements.txt
```

For the exact environment snapshot captured in this repo, use:

```bash
python -m pip install --no-index --find-links vendor/wheels -r requirements-lock.txt
```

The wheelhouse can be large because PyTorch is large. It is intentionally ignored by Git and kept local in `vendor/wheels/`.

## 4. Strict Offline Mode For Hugging Face Libraries

If you cached Hugging Face model files ahead of time, force local-only behavior with:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
```

The core notebooks do not require Hugging Face model downloads. Local-model notebooks use a tiny PyTorch model that trains and runs on your machine.

## 5. Optional Real Local LLMs

For real pretrained local LLMs, download model weights before going offline:

```bash
ollama pull gemma3:1b
ollama list
```

You can also use GGUF files with `llama.cpp` or a local Hugging Face cache. The course notebooks explain these routes but keep them optional so the curriculum remains runnable without paid APIs or large downloads.
