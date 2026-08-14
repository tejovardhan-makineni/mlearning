## Description

<!-- Describe what this pull request changes and why. -->

## Checklist

- [ ] I edited the notebook **generator** (`scripts/generate_notebooks.py`), not
      the `.ipynb` files directly.
- [ ] I ran `python scripts/generate_notebooks.py` and committed the regenerated
      notebooks.
- [ ] Notebook outputs are stripped (notebooks are committed without executed
      outputs).
- [ ] I ran `python scripts/prepare_offline_assets.py` if this change needs new
      or updated local data.
- [ ] Lint passes (`ruff check utils scripts`).
- [ ] The change is offline-friendly (no paid APIs, no large downloads
      required).
- [ ] I described the change above.

## Related issues

<!-- e.g. Closes #123 -->
