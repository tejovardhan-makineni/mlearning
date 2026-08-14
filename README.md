<div align="center">

<img src="assets/banner.svg" alt="A-to-Z Machine Learning, LLMs and Agentic AI — a hands-on, offline curriculum" width="100%">

# 🧠 A-to-Z Machine Learning, LLM & Agentic AI

**Learn machine learning from the absolute basics to modern LLMs and agentic AI — one hands-on notebook at a time, fully offline.**

[![CI](https://github.com/tejovardhan-makineni/mlearning/actions/workflows/ci.yml/badge.svg)](https://github.com/tejovardhan-makineni/mlearning/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
![Notebooks](https://img.shields.io/badge/notebooks-58-brightgreen.svg)
![Offline](https://img.shields.io/badge/runs-100%25%20offline-blueviolet.svg)

[Quick start](#-quick-start) · [Curriculum](#-curriculum-at-a-glance) · [Full lesson list](#-full-learning-path) · [Homework](#-homework) · [Contributing](#-contributing)

</div>

---

**58 focused Jupyter notebooks** take you from `import numpy` all the way to building and *evaluating* agentic AI systems. Every lesson follows the same rhythm — **intuition and a visual roadmap first, then heavily-commented code, then exercises and a self-check** — and every lesson runs on a laptop with **no paid APIs and no large downloads**.

### ✨ What makes this different

- 🔌 **100% offline** — local toy datasets and lightweight simulations, so nothing depends on an API key or a GPU.
- 🧩 **Intuition before code** — each notebook opens with a "Math + Visual Intuition" cell that shows the picture before the mechanics.
- 📝 **Learn by doing** — exercises and "check your understanding" questions in every notebook, plus graded [homework](HOMEWORK.md) and a full [answer key](ANSWERS.md).
- 🔁 **Reproducible by design** — every notebook is generated from a single script and verified in CI.
- 🚀 **Current** — goes beyond classical ML into RAG, reasoning/test-time compute, multi-agent orchestration, and agent evaluation.

### 🎯 Who it's for

Anyone comfortable with basic Python who wants a structured, no-fluff path into ML and modern AI — self-learners, students, and engineers moving into ML/LLM/agent work. No prior ML knowledge required.

---

## 🚀 Quick start

```bash
git clone https://github.com/tejovardhan-makineni/mlearning.git
cd mlearning

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python scripts/prepare_offline_assets.py   # generates local datasets under data/offline/
jupyter lab
```

Then open the `notebooks/` folder and start with **`01_python_numpy_visuals.ipynb`**.

> **Prefer Google Colab?** Upload a notebook, then in the first cell run
> `!pip install numpy pandas matplotlib scikit-learn torch` and
> `!git clone https://github.com/tejovardhan-makineni/mlearning.git` so `utils/` and
> `data/offline/` are importable. The lessons don't need Colab GPUs.

---

## 📚 Curriculum at a glance

| Track | Notebooks | What you'll learn |
|---|:---:|---|
| **Foundations** | 5 | NumPy, the math (vectors/calculus/probability), statistics & A/B testing, EDA, problem framing |
| **Classical ML** | 15 | Regression, classification, trees & boosting, clustering, model selection, fairness & ethics |
| **Deep Learning** | 6 | PyTorch, training tricks, CNNs, sequence models, autoencoders, generative intuition |
| **Transformers & LLMs** | 9 | Self-attention, a tiny LLM, prompting, reasoning, RAG, evaluation, reinforcement learning, fine-tuning |
| **Agentic AI** | 8 | Tool calling, ReAct, multi-agent systems, MCP-style protocols, MLOps |
| **GenAI Zero-to-Hero** | 13 | Model landscape, pretraining, LoRA, red-teaming, quantization, image/video/multimodal |
| **Building & Evaluating Agents** | 2 | Orchestration patterns and their evolution, plus a real agent-evaluation harness |

> Notebooks are numbered in study order. A few use a letter suffix (e.g. `02b`, `29b`) — focused companion lessons that slot in right after the notebook they build on, without renumbering the rest of the course.

```mermaid
flowchart LR
    A["<b>Foundations</b><br/>NumPy · math · stats · EDA"]:::a --> B["<b>Classical ML</b><br/>regression → boosting · fairness"]:::b
    B --> C["<b>Deep Learning</b><br/>PyTorch · CNNs · autoencoders"]:::c
    C --> D["<b>Transformers & LLMs</b><br/>attention · RAG · reasoning · RLHF"]:::d
    D --> E["<b>Agentic AI</b><br/>tools · ReAct · multi-agent · MLOps"]:::e
    E --> F["<b>Build & Evaluate Agents</b><br/>orchestration · eval harness"]:::f
    classDef a fill:#0ea5e9,stroke:#0369a1,color:#fff;
    classDef b fill:#6366f1,stroke:#4338ca,color:#fff;
    classDef c fill:#8b5cf6,stroke:#6d28d9,color:#fff;
    classDef d fill:#a855f7,stroke:#7e22ce,color:#fff;
    classDef e fill:#d946ef,stroke:#a21caf,color:#fff;
    classDef f fill:#ec4899,stroke:#be185d,color:#fff;
```

---

## 🗺️ Full learning path

<sub>Click any track to expand its notebooks.</sub>

<details open>
<summary><b>Foundations</b> · 5 notebooks</summary>
<br>

1. `01_python_numpy_visuals.ipynb` - Python, NumPy, arrays, shapes, and visual thinking
2. `02_math_vectors_matrices_probability.ipynb` - vectors, matrices, derivatives, and probability
   - `02b_statistics_inference_ab_testing.ipynb` - sampling distributions, confidence intervals, p-values, and A/B testing
3. `03_dataframes_eda_cleaning.ipynb` - pandas, EDA, missing values, outliers, and plots
   - `03b_problem_framing_and_metrics.ipynb` - framing a problem, choosing a metric, baselines, and target leakage

</details>

<details>
<summary><b>Classical Machine Learning</b> · 15 notebooks</summary>
<br>

4. `04_linear_regression_from_scratch.ipynb` - linear regression, loss, gradient descent, scikit-learn
5. `05_gradient_descent_optimization.ipynb` - learning rates, momentum, and loss surfaces
6. `06_polynomial_regression_regularization.ipynb` - overfitting, polynomial features, Ridge
7. `07_logistic_regression_metrics.ipynb` - classification, thresholds, precision, recall, ROC
8. `08_knn_naive_bayes_svm.ipynb` - KNN, Naive Bayes, SVM decision boundaries
9. `09_decision_trees_random_forests.ipynb` - trees, forests, feature importance
10. `10_gradient_boosting.ipynb` - boosting, staged improvement, voting & stacking, tabular learning
11. `11_model_selection_cross_validation_pipelines.ipynb` - CV, grid search, pipelines
12. `12_feature_engineering_missing_categorical_imbalance.ipynb` - preprocessing, categoricals, imbalance
    - `12b_fairness_bias_and_ethics.ipynb` - group-wise error, demographic parity vs equalized odds, proxy leakage
13. `13_clustering_kmeans_hierarchical_dbscan.ipynb` - clustering methods
14. `14_dimensionality_reduction_pca_tsne.ipynb` - PCA and t-SNE visualization
15. `15_anomaly_detection.ipynb` - Isolation Forest and One-Class SVM
16. `16_recommender_systems_matrix_factorization.ipynb` - collaborative filtering and NMF
17. `17_time_series_forecasting.ipynb` - lag features, chronological splits, forecasting

</details>

<details>
<summary><b>Deep Learning</b> · 6 notebooks</summary>
<br>

18. `18_pytorch_neural_networks.ipynb` - tensors, autograd, MLPs
19. `19_deep_learning_training_tricks.ipynb` - dropout, normalization, validation curves
20. `20_convolutional_neural_networks.ipynb` - CNN filters and digit classification
21. `21_sequence_models_embeddings_rnn_lstm.ipynb` - token IDs, embeddings, LSTMs
22. `22_autoencoders_representation_learning.ipynb` - bottlenecks, reconstruction, representations
23. `23_generative_ai_vae_gan_diffusion_intuition.ipynb` - VAE/GAN/diffusion intuition

</details>

<details>
<summary><b>Transformers and LLMs</b> · 9 notebooks</summary>
<br>

24. `24_transformers_self_attention.ipynb` - queries, keys, values, attention masks
25. `25_tiny_transformer_language_model.ipynb` - next-token prediction with a tiny transformer
26. `26_llm_foundations_tokenization_scaling.ipynb` - tokenization, sampling, scaling
27. `27_prompt_engineering_structured_outputs.ipynb` - prompts, few-shot examples, JSON outputs
    - `27b_reasoning_and_test_time_compute.ipynb` - chain-of-thought, self-consistency, and test-time compute as a scaling axis
28. `28_embeddings_vector_search_rag.ipynb` - bag-of-words/TF-IDF, embeddings, vector search, RAG, retrieval eval
29. `29_llm_evaluation_safety_alignment.ipynb` - evals, prompt injection, safety rubrics
    - `29b_reinforcement_learning_foundations.ipynb` - MDPs, reward, tabular Q-learning on a gridworld, and the bridge to RLHF
30. `30_finetuning_peft_rlhf_dpo_concepts.ipynb` - fine-tuning, adapters, RLHF, DPO concepts

</details>

<details>
<summary><b>Agentic AI and Advanced Systems</b> · 8 notebooks</summary>
<br>

31. `31_tool_calling_function_calling.ipynb` - tools, schemas, validation, observations
32. `32_agentic_workflows_react_memory_guardrails.ipynb` - ReAct, memory, context management, guardrails
33. `33_multi_agent_systems_agentic_swarms.ipynb` - role-based multi-agent orchestration
34. `34_openclaw_style_self_hosted_agents.ipynb` - OpenClaw-style architecture, policy gates, and safety
35. `35_kimi_k2_k26_frontier_agentic_models.ipynb` - Kimi K2/K2.6, MoE, long context, agentic coding
36. `36_mcp_skills_plugins_workflows.ipynb` - MCP-style tool protocols, skills, plugins, connectors
37. `37_mlops_deployment_monitoring_governance.ipynb` - deployment, monitoring, drift, experiment tracking, model cards
38. `38_capstone_projects_review_roadmap.ipynb` - project roadmap and review checklist

</details>

<details>
<summary><b>Current GenAI Zero-to-Hero Deep Dive</b> · 13 notebooks</summary>
<br>

This section is a deliberate **second, hands-on pass** over the LLM and agent arc from a 2026 practitioner's angle (pretraining, instruction tuning, safeguards, agents, self-hosting). It intentionally revisits earlier concepts at greater depth and with current-model context — treat it as reinforcement and application, not brand-new theory.

39. `39_current_llm_landscape_open_closed_models.ipynb` - DeepSeek, OpenAI gpt-oss, Kimi, Gemini/Gemma, Hermes, open vs closed models
40. `40_tiny_llm_pretraining_from_scratch.ipynb` - train a very small local transformer with next-token prediction
41. `41_instruction_tuning_lora_and_model_improvement.ipynb` - instruction data, fine-tuning choices, LoRA/PEFT
42. `42_safeguards_guardrails_red_teaming.ipynb` - safeguards, prompt injection, tool permissions, red-team sets
43. `43_agents_tools_schemas_mcp_deep_dive.ipynb` - tool schemas, traces, memory, MCP-style protocols
44. `44_openclaw_hermes_agent_deep_dive.ipynb` - OpenClaw, Hermes models, Hermes Agent, self-hosted agent risks
45. `45_local_deployment_quantization_serving.ipynb` - local inference, quantization, KV cache, serving stacks
46. `46_image_generation_diffusion_lora_control.ipynb` - diffusion, latent spaces, LoRA, image-control concepts
47. `47_video_generation_motion_world_models.ipynb` - video frames, motion, temporal consistency, world models
48. `48_multimodal_models_vision_audio_computer_use.ipynb` - vision, audio, documents, and computer-use agents
49. `49_zero_to_hero_genai_capstone.ipynb` - complete build roadmap and final review checklist
50. `50_running_local_llms_offline.ipynb` - train, save, reload, and sample from a tiny local LLM; optional Ollama/llama.cpp/Hugging Face local routes
51. `51_research_frontiers_and_projects.ipynb` - current research topics, project selection, proposal templates, metrics, and ablations

</details>

<details>
<summary><b>Building and Evaluating Agents</b> · 2 notebooks</summary>
<br>

52. `52_building_agents_patterns_orchestration.ipynb` - agent patterns from single prompt to orchestrator + workers, and how they evolved
53. `53_agentic_evaluations_and_benchmarks.ipynb` - agent eval harness, outcome vs trajectory metrics, LLM-as-judge, regression checks

---

</details>

## 📝 Homework

Beyond the exercises at the end of every notebook, [`HOMEWORK.md`](HOMEWORK.md) contains graded, module-by-module assignments with clear deliverables and self-check rubrics, plus three larger capstone projects. A full reference key for every "Check your understanding" question lives in [`ANSWERS.md`](ANSWERS.md). Keep your solutions in a `my_homework/` folder (git-ignored) so you can track your own progress.

## 🧑‍🏫 How to study

- Run notebooks in order the first time.
- Start each notebook with the **"Math + Visual Intuition"** section; it gives the formula, the reason, and a simple visual roadmap before the code starts.
- Re-run each notebook after changing at least one parameter.
- Do every exercise in a scratch cell, then attempt the matching assignment in [`HOMEWORK.md`](HOMEWORK.md).
- Keep a notes file with the "Check your understanding" answers, then compare against the reference key in [`ANSWERS.md`](ANSWERS.md).
- Read the inline code comments as part of the lesson; they explain what key lines do and why.
- For the advanced notebooks, re-check current model/framework docs before using anything in a real project.

## 🗂️ Repository layout

```
mlearning/
├── notebooks/        # 58 lessons (01 … 53, plus companion lessons like 02b)
├── utils/            # small shared helpers (metrics, plotting, agents)
├── data/offline/     # generated local datasets and tiny text assets
├── scripts/          # generate_notebooks.py (source of truth) + offline asset builder
├── HOMEWORK.md       # graded assignments and capstones
├── ANSWERS.md        # reference answer key
└── OFFLINE.md        # full no-internet workflow
```

## 🔧 Regenerate notebooks

The notebooks are generated from `scripts/generate_notebooks.py`, which is the **single source of truth**. Edit the builder functions there (never the `.ipynb` files directly), then run:

```bash
python scripts/generate_notebooks.py
```

Regeneration is deterministic and byte-reproducible (CI enforces this). Notebooks are committed without executed outputs; see [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full workflow. The generator preserves existing `01_` and `02_` notebooks so early learning progress is not overwritten.

## 📴 Offline use

This course is designed to run without an internet connection. See [`OFFLINE.md`](OFFLINE.md) for the full no-internet workflow, a local wheelhouse for package installs, Hugging Face offline flags, and optional local-LLM model-cache notes.

## 🙌 Contributing

Contributions are welcome — new lessons, clearer explanations, and bug fixes. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) first.

## ⚠️ A note on scope

- Code cells are intentionally comment-rich so beginners can follow the purpose of each important line.
- API-based and heavyweight model deployment examples are intentionally not required.
- Advanced model-landscape and research sections are date-stamped snapshots — re-check current model cards before serious use.
- The project is **learning-first, not production infrastructure**.

## 📄 License

Released under the [MIT License](LICENSE). If you use this curriculum in your own work, a citation is appreciated — see [`CITATION.cff`](CITATION.cff).

<div align="center">

⭐ **If this helped you learn, consider starring the repo so others can find it.**

</div>
