## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Related Issue

<!-- Link any related issue, e.g., Fixes #12 -->

## Type of Change

- [ ] Bug fix
- [ ] Feature / enhancement
- [ ] Documentation update
- [ ] Security / hardening
- [ ] Tests / evaluation

## Checklist

- [ ] Changes are focused and do not include unrelated refactoring or formatting churn.
- [ ] No API keys, credentials, large media files, or temporary outputs are committed.
- [ ] Documentation (`README.md`, `CHANGELOG.md`, etc.) is updated if behavior, flags, or endpoints changed.
- [ ] Preserves local-first inference without mandatory cloud APIs.

## Verification

<!-- Check what you ran and note OS, Python version, and CPU/GPU if relevant. -->

- [ ] `python -m py_compile app.py evaluate.py run_samples.py pipeline/*.py`
- [ ] `python run_samples.py samples/clips` (note any `--skip-*` flags used)
- [ ] `python evaluate.py samples/clips`
- [ ] Manual browser check at `http://localhost:8400`
- [ ] Documentation-only change (links and paths verified)
