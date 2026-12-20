"""vpd: VLM provider divergence.

Measures whether the same open-weight vision-language model (one OpenRouter
slug) gives different answers depending on which provider serves it, beyond
that provider's own run-to-run noise.

Modules
-------
config      paths, TOML config, run metadata
openrouter  OpenRouter client: image input, provider pinning, SQLite cache, budget guards
endpoints   which providers serve each model (snapshot of OpenRouter's endpoint list)
images      resizing, encoding and hashing of images; blank-image control
canaries    construction-labelled digit images (silent image drops, resolution caps)
benchmarks  benchmark loading from Hugging Face, deterministic sampling, frozen item lists
prompts     prompt files checked against a frozen SHA-256 manifest
scoring     per-benchmark scorers and answer normalisation for disagreement
conditions  the A1-A6 conditions as lists of requests
analysis    disagreement, excess disagreement, hypotheses H1-H4
stats       exact McNemar, Wilson intervals, bootstrap, Holm, TOST
health      response-health checks (empty replies, provider mismatches)
mock        deterministic fake replies for offline runs
"""

__version__ = "0.1.0"
