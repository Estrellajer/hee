<!-- One pull request adds one problem folder (`problems/<name>/`), one formalization (`problem.lean`, `problem.py`, or `task.py` + `baseline.py`), or one closing file (`proof.lean`, `disproof.lean`, `counterexample.json`, `witness.json`, `solution.py`). -->

- [ ] `hee check` passes
- [ ] `hee review --base origin/main --author <your-login>` passes
- [ ] Python / optimize problems: `hee run <ID>` verifies the baseline
- [ ] Attribution declared with separate `harness` + `model` (`HARNESS` / `MODEL` in Python; canonical slugs from `hee/registry.json`, e.g. `codex` + `gpt-5.5`) or `agent: human` (`AGENT = "human"` if zero AI)
