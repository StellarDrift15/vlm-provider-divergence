# data/

| Path | Committed | What it holds |
|---|---|---|
| `items/<run>.jsonl` | yes | sampled benchmark items: source row, question, answers, gold box, sent size, SHA-256 of the image bytes sent |
| `items/<run>_canaries.jsonl` | yes | canary codes, canvas and font sizes, SHA-256 |
| `endpoints/<date>.json` | yes | OpenRouter's provider list for each model on that day (raw + summary) |
| `images/<run>/` | no | resized benchmark images, re-created from the frozen source rows |
| `canaries/<run>/` | no | rendered canary PNGs |

On a new machine, `make items` re-creates the images from the frozen rows and
checks every SHA-256. A mismatch (different Pillow or dataset version) stops the
run, so it can be recorded as a deviation before any paid call.
