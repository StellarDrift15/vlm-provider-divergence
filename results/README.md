# results/

One folder per run (`pilot`, `main`; mock runs end in `_mock` and are not committed).

| File | Contents |
|---|---|
| `responses/<condition>.jsonl` | every reply: endpoint, provider requested and served, item, image SHA-256, usage, cost, errors |
| `scored.jsonl` | each reply scored against the benchmark answer, with its normalised answer |
| `summary.json` | accuracy, excess disagreement and H1-H4 tests per provider pair, canaries, controls, health |
| `GATE_REPORT.md`, `gate.json` | the pre-registered go/no-go decision |
| `*_run_meta.json` | git commit, config hash, prompt digest, Python version, spend per stage |
