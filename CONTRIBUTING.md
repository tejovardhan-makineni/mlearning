# Contributing

Thanks for your interest in improving this curriculum! This is a learning
project, and contributions from beginners are just as welcome as those from
experts. Whether you found a typo, hit a confusing explanation, or want to add a
whole new lesson, we're glad to have your help.

Please also read our [Code of Conduct](CODE_OF_CONDUCT.md). By participating,
you agree to keep this a friendly and respectful space.

## The most important thing: notebooks are generated

The Jupyter notebooks in `notebooks/` are **generated** by
`scripts/generate_notebooks.py`. **Do not hand-edit the notebooks** — your
changes would be overwritten the next time anyone regenerates them, and CI will
reject the pull request.

To change a notebook, edit the generator instead:

1. Open `scripts/generate_notebooks.py`.
2. Find (or add) the builder function for your lesson. Each notebook is produced
   by a function named `nbNN_*` (for example, `nb05_linear_regression`).
   - To modify an existing lesson, edit its `nbNN_*` function.
   - To add a new lesson, write a new `nbNN_*` builder function and register it
     in the `NOTEBOOK_BUILDERS` list so the generator picks it up.
3. Regenerate the notebooks:

   ```bash
   python scripts/generate_notebooks.py
   ```

4. Commit both the generator change and the regenerated notebook(s).

### Keep notebooks output-free

Notebooks are committed **without executed outputs** to keep diffs clean and
reviewable. The generator produces clean notebooks, so as long as you commit the
freshly generated files (without running all cells first) you're fine. If you
did execute a notebook locally, strip the outputs before committing, e.g.:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```

CI verifies reproducibility by regenerating the notebooks and checking that
`git diff` is clean. If the committed notebooks differ from a fresh
regeneration, the build fails — so always commit exactly what the generator
produces.

## Offline data assets

Some notebooks rely on small, locally generated datasets. Produce them with:

```bash
python scripts/prepare_offline_assets.py
```

Run this after cloning, and again if you add a lesson that needs new offline
data. See [OFFLINE.md](OFFLINE.md) for details.

## Development setup

Python 3.12 is required.

```bash
# Clone your fork, then:
python3.12 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Generate the local data assets:
python scripts/prepare_offline_assets.py

# (Re)generate the notebooks:
python scripts/generate_notebooks.py
```

## Code style

- **Helper functions belong in `utils/`.** Shared logic for metrics, plotting,
  and agents lives in `utils/metrics.py`, `utils/plotting.py`, and
  `utils/agents.py`. Keep notebooks focused on teaching; push reusable code into
  utilities so lessons stay short and readable.
- **Stay offline-friendly.** No paid APIs, no API keys, and no large downloads
  should be required to run a lesson. If a topic normally needs a hosted model
  or a big dataset, provide a small local stand-in via
  `scripts/prepare_offline_assets.py` or a lightweight generated example.
- **Run the linter** if you have it available:

  ```bash
  ruff check utils scripts
  ```

  CI runs a focused check (`ruff check --select E9,F63,F7,F82`) that catches real
  errors like syntax mistakes and undefined names. Cleaner code is always
  appreciated, but those are the hard gates.
- **Notebooks must be reproducible from the generator.** CI regenerates them and
  checks that `git diff` is clean.

## Reporting issues

Found a bug, a broken cell, or a confusing explanation? Please
[open an issue](../../issues/new/choose) using the **Bug report** template.
Include the affected notebook or file, the steps to reproduce, your OS and
Python version, and what you expected to happen.

## Proposing a new lesson

Have an idea for a topic we should cover? Open an issue with the **Lesson or
content request** template. Tell us the topic, why it matters, where it fits in
the curriculum, and whether it can be done offline. If you'd like to implement
it yourself, follow the generator workflow above and open a pull request.

## Commit messages and pull requests

- Write **concise, imperative** commit messages, e.g. `Add lesson on gradient
  descent` or `Fix typo in metrics utility` — not `Added...` or `Fixes...`.
- Keep pull requests focused on a single change where possible.
- Fill out the pull request template checklist.
- **CI must pass** before a pull request can be merged.

Happy learning, and thank you for contributing!
