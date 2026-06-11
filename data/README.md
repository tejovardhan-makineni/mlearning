# Data Folder

The notebooks use generated data and built-in toy datasets from scikit-learn so they run without external downloads.

`data/offline/` contains committed local assets for no-internet learning:

- `toy_housing_regression.csv` for regression practice.
- `toy_customer_classification.csv` for classification practice.
- `tiny_text_corpus.txt` for local LLM/token-generation lessons.
- `tiny_instruction_data.jsonl` for instruction-tuning concepts.
- `rag_mini_docs.jsonl` for local RAG examples.
- `research_topics_2026.csv` for final project selection.

Regenerate these files with:

```bash
python scripts/prepare_offline_assets.py
```
