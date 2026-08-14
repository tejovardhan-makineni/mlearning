# A-to-Z Machine Learning, LLM, and Agentic AI Curriculum

[![CI](https://github.com/tejovardhan-makineni/mlearning/actions/workflows/ci.yml/badge.svg)](https://github.com/tejovardhan-makineni/mlearning/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)

A hands-on notebook curriculum for learning machine learning from foundations through modern LLMs, generative media, local LLMs, research projects, and agentic AI systems. It is intentionally split into many focused notebooks so each topic has room for explanation, visuals, exercises, and review questions.

Every lesson is **offline-friendly**: it uses small local datasets and lightweight simulations, so nothing requires a paid API or a large download. You can run the entire course on a laptop.

## Quick start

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

Then open the `notebooks/` folder and start with `01_python_numpy_visuals.ipynb`.

> **Running on Google Colab?** Upload a notebook, then in the first cell run
> `!pip install numpy pandas matplotlib scikit-learn torch` and clone the repo
> (`!git clone https://github.com/tejovardhan-makineni/mlearning.git`) so `utils/` and
> `data/offline/` are importable. The lessons do not depend on Colab GPUs.

## Learning Path

Notebooks are numbered in study order. A few lessons use a letter suffix (e.g. `02b`, `29b`) — these are focused companion lessons that slot in right after the notebook they build on, without renumbering the rest of the course.

### Foundations

1. `01_python_numpy_visuals.ipynb` - Python, NumPy, arrays, shapes, and visual thinking
2. `02_math_vectors_matrices_probability.ipynb` - vectors, matrices, derivatives, and probability
   - `02b_statistics_inference_ab_testing.ipynb` - sampling distributions, confidence intervals, p-values, and A/B testing
3. `03_dataframes_eda_cleaning.ipynb` - pandas, EDA, missing values, outliers, and plots
   - `03b_problem_framing_and_metrics.ipynb` - framing a problem, choosing a metric, baselines, and target leakage

### Classical Machine Learning

4. `04_linear_regression_from_scratch.ipynb` - linear regression, loss, gradient descent, scikit-learn
5. `05_gradient_descent_optimization.ipynb` - learning rates, momentum, and loss surfaces
6. `06_polynomial_regression_regularization.ipynb` - overfitting, polynomial features, Ridge
7. `07_logistic_regression_metrics.ipynb` - classification, thresholds, precision, recall, ROC
8. `08_knn_naive_bayes_svm.ipynb` - KNN, Naive Bayes, SVM decision boundaries
9. `09_decision_trees_random_forests.ipynb` - trees, forests, feature importance
10. `10_gradient_boosting.ipynb` - boosting, staged improvement, tabular learning
11. `11_model_selection_cross_validation_pipelines.ipynb` - CV, grid search, pipelines
12. `12_feature_engineering_missing_categorical_imbalance.ipynb` - preprocessing, categoricals, imbalance
    - `12b_fairness_bias_and_ethics.ipynb` - group-wise error, demographic parity vs equalized odds, proxy leakage
13. `13_clustering_kmeans_hierarchical_dbscan.ipynb` - clustering methods
14. `14_dimensionality_reduction_pca_tsne.ipynb` - PCA and t-SNE visualization
15. `15_anomaly_detection.ipynb` - Isolation Forest and One-Class SVM
16. `16_recommender_systems_matrix_factorization.ipynb` - collaborative filtering and NMF
17. `17_time_series_forecasting.ipynb` - lag features, chronological splits, forecasting

### Deep Learning

18. `18_pytorch_neural_networks.ipynb` - tensors, autograd, MLPs
19. `19_deep_learning_training_tricks.ipynb` - dropout, normalization, validation curves
20. `20_convolutional_neural_networks.ipynb` - CNN filters and digit classification
21. `21_sequence_models_embeddings_rnn_lstm.ipynb` - token IDs, embeddings, LSTMs
22. `22_autoencoders_representation_learning.ipynb` - bottlenecks, reconstruction, representations
23. `23_generative_ai_vae_gan_diffusion_intuition.ipynb` - VAE/GAN/diffusion intuition

### Transformers and LLMs

24. `24_transformers_self_attention.ipynb` - queries, keys, values, attention masks
25. `25_tiny_transformer_language_model.ipynb` - next-token prediction with a tiny transformer
26. `26_llm_foundations_tokenization_scaling.ipynb` - tokenization, sampling, scaling
27. `27_prompt_engineering_structured_outputs.ipynb` - prompts, few-shot examples, JSON outputs
    - `27b_reasoning_and_test_time_compute.ipynb` - chain-of-thought, self-consistency, and test-time compute as a scaling axis
28. `28_embeddings_vector_search_rag.ipynb` - embeddings, vector search, RAG, retrieval eval
29. `29_llm_evaluation_safety_alignment.ipynb` - evals, prompt injection, safety rubrics
    - `29b_reinforcement_learning_foundations.ipynb` - MDPs, reward, tabular Q-learning on a gridworld, and the bridge to RLHF
30. `30_finetuning_peft_rlhf_dpo_concepts.ipynb` - fine-tuning, adapters, RLHF, DPO concepts

### Agentic AI and Advanced Systems

31. `31_tool_calling_function_calling.ipynb` - tools, schemas, validation, observations
32. `32_agentic_workflows_react_memory_guardrails.ipynb` - ReAct, memory, planning, guardrails
33. `33_multi_agent_systems_agentic_swarms.ipynb` - role-based multi-agent orchestration
34. `34_openclaw_style_self_hosted_agents.ipynb` - OpenClaw-style architecture and safety
35. `35_kimi_k2_k26_frontier_agentic_models.ipynb` - Kimi K2/K2.6, MoE, long context, agentic coding
36. `36_mcp_skills_plugins_workflows.ipynb` - MCP-style tool protocols, skills, plugins, connectors
37. `37_mlops_deployment_monitoring_governance.ipynb` - deployment, monitoring, drift, model cards
38. `38_capstone_projects_review_roadmap.ipynb` - project roadmap and review checklist

### Current GenAI Zero-to-Hero Deep Dive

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

### Building and Evaluating Agents

52. `52_building_agents_patterns_orchestration.ipynb` - agent patterns from single prompt to orchestrator + workers, and how they evolved
53. `53_agentic_evaluations_and_benchmarks.ipynb` - agent eval harness, outcome vs trajectory metrics, LLM-as-judge, regression checks

## Homework

Beyond the exercises at the end of every notebook, [`HOMEWORK.md`](HOMEWORK.md) contains graded, module-by-module assignments with clear deliverables and self-check rubrics, plus three larger capstone projects. Keep your answers in a `my_homework/` folder (git-ignored) so you can track your own progress.

## How To Study

- Run notebooks in order the first time.
- Start each notebook with the "Math + Visual Intuition" section; it gives the formula, the reason, and a simple visual roadmap before the code starts.
- Re-run each notebook after changing at least one parameter.
- Do every exercise in a scratch cell, then attempt the matching assignment in `HOMEWORK.md`.
- Keep a notes file with the "Check your understanding" answers, then compare against the reference key in [`ANSWERS.md`](ANSWERS.md).
- Read the inline code comments as part of the lesson; they explain what key lines do and why they are there.
- For the advanced notebooks, re-check current model/framework docs before using anything in a real project.

## Notes

- The notebooks use local toy datasets and lightweight simulations wherever possible.
- `data/offline/` contains generated local datasets and tiny text assets so lessons do not depend on external data sources.
- Code cells are intentionally comment-rich so beginners can follow the purpose of each important line.
- Every notebook includes a visual roadmap cell near the top so you can connect the math idea to an image before running the full lesson.
- API-based and heavyweight model deployment examples are intentionally not required.
- Advanced model landscape and research sections are date-stamped snapshots. Re-check current model cards before serious use.
- The project is learning-first, not production infrastructure.

## Regenerate Notebooks

The notebooks are generated from `scripts/generate_notebooks.py`, which is the single source of truth. Edit the builder functions there (never the `.ipynb` files directly), then run:

```bash
python scripts/generate_notebooks.py
```

The generator preserves existing `01_` and `02_` notebooks when regenerating so early learning progress is not overwritten. Notebooks are committed without executed outputs; see [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full workflow.

## Offline use

This course is designed to run without an internet connection. See [`OFFLINE.md`](OFFLINE.md) for the full no-internet workflow, a local wheelhouse for package installs, Hugging Face offline flags, and optional local-LLM model-cache notes.

## Contributing

Contributions are welcome — new lessons, clearer explanations, and bug fixes. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) first.

## License

Released under the [MIT License](LICENSE). If you use this curriculum in your own work, a citation is appreciated — see [`CITATION.cff`](CITATION.cff).
