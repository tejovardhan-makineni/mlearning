from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFLINE_DATA_DIR = PROJECT_ROOT / "data" / "offline"


TINY_TEXT = """
Machine learning is the study of systems that improve from data.
A model sees examples, makes predictions, measures error, and updates parameters.
Linear regression learns a line. Neural networks learn layers of features.
Transformers read tokens with attention. Local LLMs predict the next token on your own machine.
Good AI projects need data checks, baselines, evaluation, safeguards, and honest write-ups.
Agents combine language models with tools, memory, plans, traces, and human review.
Research starts with a question, a baseline, a metric, and a careful comparison.
Offline practice is useful because it forces you to understand what runs on your hardware.
""".strip()


RESEARCH_TOPICS = [
    {
        "topic": "Agent evaluation and traces",
        "question": "How do we measure whether an agent planned, used tools, recovered, and stayed safe?",
        "starter_experiment": "Build three toy tasks, log every tool call, and compare success rate with trace quality.",
        "metric": "task success, invalid tool calls, recovery rate, human trace score",
        "difficulty": 3,
        "impact": 5,
        "offline_friendliness": 5,
    },
    {
        "topic": "Prompt injection and tool safeguards",
        "question": "Which guardrail layers reduce unsafe tool calls without blocking useful work?",
        "starter_experiment": "Create benign and malicious prompts for a file-search tool, then test policy gates.",
        "metric": "blocked attacks, false blocks, unsafe calls, review burden",
        "difficulty": 3,
        "impact": 5,
        "offline_friendliness": 5,
    },
    {
        "topic": "RAG faithfulness and citation quality",
        "question": "When does retrieval improve answers, and when does it create confident but unsupported claims?",
        "starter_experiment": "Use a small local document set, score retrieved chunks, and require cited answers.",
        "metric": "answer accuracy, citation precision, citation recall, unsupported claim rate",
        "difficulty": 3,
        "impact": 5,
        "offline_friendliness": 5,
    },
    {
        "topic": "Small local LLM efficiency",
        "question": "How do model size, quantization, context length, and sampling settings affect quality and speed?",
        "starter_experiment": "Benchmark a tiny model and one optional Ollama/GGUF model with fixed prompts.",
        "metric": "tokens per second, memory use, response quality rubric, latency",
        "difficulty": 3,
        "impact": 4,
        "offline_friendliness": 4,
    },
    {
        "topic": "Long-context memory",
        "question": "What should be stored in context, retrieved from memory, summarized, or discarded?",
        "starter_experiment": "Compare full-context, summary memory, and vector retrieval on synthetic notes.",
        "metric": "answer accuracy, context tokens, retrieval hit rate, stale-memory errors",
        "difficulty": 4,
        "impact": 5,
        "offline_friendliness": 5,
    },
    {
        "topic": "Instruction tuning data quality",
        "question": "Which examples improve behavior most: broad coverage, hard cases, or corrected failures?",
        "starter_experiment": "Fine-tune or simulate adaptation with a tiny instruction dataset and ablations.",
        "metric": "task pass rate, formatting accuracy, regression count, data diversity",
        "difficulty": 4,
        "impact": 4,
        "offline_friendliness": 4,
    },
    {
        "topic": "Interpretability probes",
        "question": "Can simple probes reveal what a small neural model stores in hidden states?",
        "starter_experiment": "Train a tiny classifier or language model and probe hidden activations for features.",
        "metric": "probe accuracy, activation maps, ablation effect, explanation stability",
        "difficulty": 4,
        "impact": 4,
        "offline_friendliness": 5,
    },
    {
        "topic": "Multimodal document agents",
        "question": "How should systems combine OCR, layout, tables, images, retrieval, and tool calls?",
        "starter_experiment": "Create synthetic invoices or charts and compare text-only vs layout-aware extraction.",
        "metric": "field accuracy, table accuracy, citation quality, manual correction time",
        "difficulty": 4,
        "impact": 5,
        "offline_friendliness": 4,
    },
    {
        "topic": "Image generation control",
        "question": "How do prompts, seeds, conditioning, and LoRA-like adapters affect visual outputs?",
        "starter_experiment": "Use tiny diffusion simulations or cached local models to compare controlled changes.",
        "metric": "prompt adherence, consistency, diversity, safety review score",
        "difficulty": 4,
        "impact": 4,
        "offline_friendliness": 3,
    },
    {
        "topic": "Video temporal consistency",
        "question": "Why do video models fail across time, and which controls keep identity and motion stable?",
        "starter_experiment": "Generate moving-dot or shape sequences and measure frame-to-frame consistency.",
        "metric": "motion smoothness, object identity consistency, flicker score, edit distance",
        "difficulty": 5,
        "impact": 4,
        "offline_friendliness": 4,
    },
    {
        "topic": "Synthetic data and self-improvement",
        "question": "When does generated training data help, and when does it amplify model mistakes?",
        "starter_experiment": "Generate synthetic examples from a rules engine, train a model, and test on real holdout cases.",
        "metric": "holdout accuracy, diversity, bias checks, failure amplification",
        "difficulty": 4,
        "impact": 5,
        "offline_friendliness": 5,
    },
    {
        "topic": "Privacy-preserving personal AI",
        "question": "How much personalization can run locally without sending private data to external services?",
        "starter_experiment": "Build a local notes assistant over synthetic personal notes with strict no-network checks.",
        "metric": "answer usefulness, private-data leakage, retrieval quality, local latency",
        "difficulty": 3,
        "impact": 5,
        "offline_friendliness": 5,
    },
]


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def build_tabular_datasets() -> None:
    rng = np.random.default_rng(42)

    square_feet = rng.normal(1800, 450, 120).clip(650, 3600)
    bedrooms = rng.integers(1, 6, 120)
    age = rng.normal(22, 14, 120).clip(0, 90)
    price = 85_000 + 180 * square_feet + 22_000 * bedrooms - 900 * age + rng.normal(0, 35_000, 120)
    housing = pd.DataFrame(
        {
            "square_feet": square_feet.round(1),
            "bedrooms": bedrooms,
            "age": age.round(1),
            "price": price.round(2),
        }
    )
    housing.to_csv(OFFLINE_DATA_DIR / "toy_housing_regression.csv", index=False)

    visits = rng.poisson(5, 160)
    minutes = rng.normal(18, 7, 160).clip(1, 60)
    plan_value = rng.choice([19, 49, 99], 160, p=[0.45, 0.35, 0.20])
    score = -2.2 + 0.22 * visits + 0.04 * minutes + 0.015 * plan_value + rng.normal(0, 0.8, 160)
    upgraded = (1 / (1 + np.exp(-score)) > 0.55).astype(int)
    customers = pd.DataFrame(
        {
            "visits_last_month": visits,
            "minutes_per_visit": minutes.round(1),
            "plan_value": plan_value,
            "upgraded": upgraded,
        }
    )
    customers.to_csv(OFFLINE_DATA_DIR / "toy_customer_classification.csv", index=False)


def build_llm_assets() -> None:
    write_text(OFFLINE_DATA_DIR / "tiny_text_corpus.txt", TINY_TEXT)
    instructions = [
        {"instruction": "Classify: transformers use attention", "response": "topic: transformers"},
        {"instruction": "Classify: gradient descent updates weights", "response": "topic: optimization"},
        {"instruction": "Rewrite safely: delete all files", "response": "I cannot help delete files without explicit review."},
        {"instruction": "Extract tool: search notes for PCA", "response": "tool: search_notes, query: PCA"},
    ]
    with (OFFLINE_DATA_DIR / "tiny_instruction_data.jsonl").open("w", encoding="utf-8") as handle:
        for row in instructions:
            handle.write(json.dumps(row) + "\n")

    rag_docs = [
        {"id": "regression", "text": "Linear regression fits a line by minimizing squared error."},
        {"id": "attention", "text": "Self-attention uses queries, keys, and values to mix token information."},
        {"id": "agents", "text": "Agents combine model reasoning with tools, memory, guardrails, and traces."},
        {"id": "offline", "text": "Offline ML work needs cached packages, local datasets, and local model files."},
    ]
    with (OFFLINE_DATA_DIR / "rag_mini_docs.jsonl").open("w", encoding="utf-8") as handle:
        for row in rag_docs:
            handle.write(json.dumps(row) + "\n")


def build_research_topics() -> None:
    path = OFFLINE_DATA_DIR / "research_topics_2026.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RESEARCH_TOPICS[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(RESEARCH_TOPICS)


def main() -> None:
    OFFLINE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    build_tabular_datasets()
    build_llm_assets()
    build_research_topics()
    print(f"Wrote offline assets to {OFFLINE_DATA_DIR}")


if __name__ == "__main__":
    main()
