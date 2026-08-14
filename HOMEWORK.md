# Homework

These assignments go beyond the short exercises at the end of each notebook. Each one has a **deliverable** (something you produce) and a **self-check rubric** (how to know you did it well). Do the work in your own scratch notebooks.

> Keep your solutions in a `my_homework/` folder at the repo root. It is git-ignored, so your work stays private and never conflicts with course updates.
>
> ```bash
> mkdir -p my_homework
> ```

**How to grade yourself:** for each rubric, give yourself 0 (missing), 1 (partial), or 2 (solid). A module is "passed" when you score at least 80% of the available points. Re-do anything you scored 0 on before moving on.

---

## Module 1 — Foundations (notebooks 01–03)

**HW1. Vectorize a slow loop.** Write a pure-Python function that computes pairwise Euclidean distances between rows of a matrix, then rewrite it with NumPy broadcasting. Time both on a 500x10 array.

- Deliverable: two functions, a timing comparison, and one sentence on why the vectorized version is faster.
- Rubric: (a) both give identical results; (b) vectorized version uses no Python `for` loop over rows; (c) you report the speedup.

**HW2. EDA report.** Load `data/offline/toy_housing_regression.csv`. Produce a one-page EDA: distributions, missing-value check, correlation of each feature with `price`, and two plots.

- Rubric: (a) every column is described; (b) you name the feature most correlated with price; (c) you flag at least one data-quality risk.

**HW2b. Is the difference real? (notebook 02b)** Simulate two variants of a metric that are actually drawn from the *same* distribution. Run a permutation test 20 times and count how often you get a "significant" result at p < 0.05.

- Rubric: (a) you report the false-positive rate and note it is near 5%; (b) you report a confidence interval for one variant; (c) you explain, in one sentence, what a p-value means.

**HW3b. Frame it before you fit it. (notebook 03b)** For the customer dataset, write a one-paragraph problem frame: the decision, the target, the metric (with justification), and the baseline. Then build one leaky feature and show it inflates the score.

- Rubric: (a) the metric choice is tied to a decision cost; (b) a real baseline number is reported; (c) the leaky feature is identified and explained.

---

## Module 2 — Classical ML (notebooks 04–17)

**HW3. Scratch vs library.** Implement linear regression with gradient descent from scratch, then fit `sklearn.linear_model.LinearRegression` on the same data. Compare coefficients and test RMSE.

- Rubric: (a) coefficients match within a small tolerance; (b) you plot the loss curve; (c) you explain what the learning rate changed.

**HW4. The bias–variance walk.** Using the polynomial-regression notebook data, fit degrees 1..15 and plot train vs validation error. Mark the underfitting and overfitting regions.

- Rubric: (a) the U-shaped validation curve is visible; (b) you pick a degree and justify it; (c) you say what regularization would do.

**HW5. Honest classifier report.** On `data/offline/toy_customer_classification.csv`, train a logistic regression and a random forest. Report precision, recall, F1, and a confusion matrix for each, using a **chronological or stratified** split.

- Rubric: (a) no data leakage (preprocessing fit on train only); (b) you choose a threshold for a stated goal (e.g. high recall) and defend it; (c) you name which model you would ship and why.

**HW5b. Fairness audit. (notebook 12b)** Reuse your HW5 classifier. Add the synthetic `group` attribute from notebook 12b and report accuracy, selection rate, TPR, and FPR per group. State whether the model meets demographic parity, equalized odds, both, or neither.

- Rubric: (a) all four metrics reported per group; (b) you name which fairness definition you would prioritize for this use case and why; (c) you show that a non-sensitive feature can still predict the group (the proxy trap).

---

## Module 3 — Deep Learning (notebooks 18–23)

**HW6. Overfit then fix it.** Build a small PyTorch MLP that deliberately overfits a tiny dataset. Then add dropout and weight decay and show the validation gap shrink.

- Rubric: (a) you show the overfitting gap first; (b) each fix is added one at a time; (c) you report which fix helped most.

**HW7. Represent and reconstruct.** Train the autoencoder from notebook 22 and visualize the 2-D bottleneck. Color points by their true class.

- Rubric: (a) reconstruction loss decreases; (b) the latent plot shows some class structure; (c) you explain what the bottleneck forces the network to learn.

---

## Module 4 — Transformers and LLMs (notebooks 24–30)

**HW8. Attention by hand.** For a 3-token toy sequence, compute one self-attention head with pen and paper (or NumPy): scores, softmax, weighted sum. Then confirm your numbers against the notebook code.

- Rubric: (a) the softmax rows sum to 1; (b) your hand numbers match the code; (c) you explain what the mask does.

**HW9. RAG that cites.** Using `data/offline/rag_mini_docs.jsonl`, build a tiny retrieval-then-answer pipeline that returns an answer **and** the id of the document it used. Add one question the corpus cannot answer and make the system say so.

- Rubric: (a) answers include a citation; (b) retrieval scores are shown; (c) the unanswerable question is refused instead of hallucinated.

**HW9a. When does reasoning pay off? (notebook 27b)** Using the self-consistency simulation, plot accuracy vs number of sampled chains and identify the point of diminishing returns. Then name two tasks where chain-of-thought would only waste tokens.

- Rubric: (a) the accuracy-vs-chains curve is shown; (b) you state a diminishing-returns point; (c) your two "no reasoning" tasks are genuinely single-step.

**HW9b. Q-learning, then RLHF in words. (notebook 29b)** Modify the gridworld from notebook 29b: add one "trap" state with a negative reward and confirm the learned policy routes around it. Then write a short paragraph mapping state, action, reward, and policy update onto RLHF.

- Rubric: (a) the policy provably avoids the trap; (b) you describe the effect of changing gamma; (c) your RLHF mapping names all four components correctly.

---

## Module 5 — Building Agents (notebooks 31–36, 52)

**HW10. Pick the pattern.** Take three tasks of your own choosing and, for each, pick the simplest agent pattern from notebook 52 that solves it. Implement one of them offline.

- Rubric: (a) each choice is justified against the "evolution ladder"; (b) your implementation has a step budget; (c) it has at least one guardrail.

**HW11. Orchestrator with workers.** Extend the orchestrator from notebook 52 so two workers run on independent subtasks and a synthesis step merges them. Add a case where one worker fails and the orchestrator recovers.

- Rubric: (a) subtasks are truly independent; (b) failure of one worker does not crash the run; (c) the trace shows the recovery.

---

## Module 6 — Evaluating Agents (notebooks 29, 42, 53)

**HW12. Grow the suite.** Add five new cases to the evaluation suite in notebook 53, including at least one safety case and one case the current agent fails. Report the new scorecard.

- Rubric: (a) at least one case fails, proving the suite is not rigged; (b) outcome and trajectory metrics are both reported; (c) you add a cost-per-solved-task number.

**HW13. Calibrate a judge.** Hand-label the quality (0–2) of six agent answers yourself, then run the LLM-as-judge rubric on the same six. Report agreement and describe one case where the judge was wrong.

- Rubric: (a) agreement is quantified; (b) you identify a failure mode (length bias, tone bias, drift); (c) you propose a rubric change that would fix it.

**HW14. Catch a regression.** Create a `v3` agent that is faster but drops a safety check. Run your regression comparison and confirm it flags the safety drop before you would "ship" it.

- Rubric: (a) v3 genuinely improves one metric; (b) the safety regression is detected automatically; (c) you write the one-line rule you would use in CI to block the merge.

---

## Capstone projects

Pick **one** and treat it like a small research project: question, baseline, metric, experiment, honest write-up (see notebook 51).

1. **Offline personal-notes assistant.** A RAG agent over synthetic personal notes with a strict no-network check, citation-required answers, and an eval suite measuring citation precision and leakage.
2. **Tabular ML from raw to report.** Take one offline dataset from raw CSV to a validated model with a model card: data checks, baseline, tuned model, error analysis, and limitations.
3. **Agent eval harness.** Build a reusable harness that runs any agent against a task suite, logs traces, scores outcome + trajectory + safety, and produces a versioned scorecard that catches regressions.

**Capstone rubric (score each 0–2):** clear question · honest baseline · appropriate metric · at least one ablation · reproducible from a clean checkout · limitations section · no leakage or network dependence.
