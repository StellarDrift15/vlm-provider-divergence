# Turning provenance-laundering into vlm-provider-divergence

## Shortcut (the new files are already on GitHub)

The new files are on the branch `vlm-pivot`; `main` is unchanged and still holds the old
project (commit 7c855c0, also tagged `prereg-pilot`). In Cursor's terminal:

```bash
cd ~/path/to/provenance-laundering
git status                     # commit or stash anything first
git fetch origin --tags
git tag archive/provenance-laundering origin/main       # save the old project under a clear name
git push origin archive/provenance-laundering
git checkout vlm-pivot
git status                     # leftovers from the old project may show as untracked: move them out
make test && make pilot-mock && make clean-mock
```

Untracked files (`.env`, `.venv`, `cache/`) stay where they are. When you are happy,
merge `vlm-pivot` into `main` (pull request on GitHub, or
`git checkout main && git merge --ff-only vlm-pivot && git push origin main`), then do
sections 2, 5 and 6 below. Sections 1, 3 and 4 are only needed if you start from the zip.

## Full manual route

This keeps the same GitHub repository (renamed), keeps its full history, and saves the
old project under a tag before replacing the files. Commands are for macOS or Linux,
run from Cursor's terminal. The zip is assumed to be at `~/Downloads/vlm-provider-divergence.zip`.

## 1. Save the old project

```bash
cd ~/path/to/provenance-laundering          # your local clone
git status                                  # should be clean; commit or stash anything first
git checkout main && git pull
git tag archive/provenance-laundering
git push origin archive/provenance-laundering
```

The old code, pre-registration and gameplan stay reachable at that tag.

## 2. Rename the repository on GitHub

On github.com: open the repository, then Settings, General, Repository name:
`vlm-provider-divergence`, then Rename. GitHub redirects the old URL.
(With the GitHub CLI instead: `gh repo rename vlm-provider-divergence`.)

Point your clone at the new name:

```bash
git remote set-url origin https://github.com/StellarDrift15/vlm-provider-divergence.git
git fetch origin
```

## 3. Replace the files on a new branch

```bash
git checkout -b vlm-pivot
git ls-files | grep -v '^LICENSE$' | xargs git rm -q      # untrack and delete old files (keeps LICENSE)
rm -rf src pilot_experiments prereg prompts scripts tests configs docs results data cache
unzip -o ~/Downloads/vlm-provider-divergence.zip -d .     # new files land at the repo root
git status --short | head                                 # .env must NOT appear here
```

`.env` (your key) and `.venv` are untracked and survive; the new `.gitignore` keeps them out of git.

## 4. Check, commit, push

```bash
python3 -m pip install -r requirements.txt     # in your Python 3.11+ virtualenv
make test                                      # expect: 22 passed
make pilot-mock                                # ends with "GO -> results/pilot_mock/GATE_REPORT.md" (fake data)
make clean-mock
git add -A
git commit -m "Pivot to VLM provider-divergence study"
git push -u origin vlm-pivot
```

Then merge: open a pull request on GitHub and merge it, or

```bash
git checkout main && git merge --ff-only vlm-pivot && git push origin main
```

## 5. Rename the local folder

Close Cursor, then:

```bash
mv ~/path/to/provenance-laundering ~/path/to/vlm-provider-divergence
```

Reopen the new folder in Cursor. A virtualenv stores absolute paths, so recreate it:

```bash
rm -rf .venv && python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && make test
```

## 6. Day-one steps before the real pilot

```bash
set -a; source .env; set +a
make inspect      # every benchmark should print "OK" for each role; fix FIELDS in src/vpd/benchmarks.py if not
make endpoints    # update [providers] in configs/pilot.toml to today's list
make items        # downloads benchmarks; writes data/items/pilot.jsonl
make canaries
python scripts/check_box_format.py --endpoint large@DeepInfra   # ~$0.01; set [run].box_format
# fill the TODOs in prereg/prereg_pilot.md
make freeze
git add -A && git commit -m "Freeze pilot pre-registration" && git push
git tag vlm-prereg-pilot && git push origin vlm-prereg-pilot
make pilot        # about $2; asks before each paid stage
```

## Prompt for Claude Code in Cursor

Paste this into Claude Code from the repository folder after downloading the zip:

> Read docs/MIGRATION.md inside ~/Downloads/vlm-provider-divergence.zip (unzip -p it) and
> carry out sections 1, 3 and 4 in this repository, stopping before each git push to show
> me the command and wait for my yes. I will do section 2 (the GitHub rename) myself
> first and tell you when it is done; then set the remote as section 2 says. Never stage or
> commit .env, cache/, data/images/ or data/canaries/, and never print my API key.
> Do not run any command that calls OpenRouter with my key. After `make test` and
> `make pilot-mock`, show me their last lines.
