# Red-team material

- `hardening/` — the current suite (iteration 11): `run_suite.sh` builds honest
  variants, shortcuts and structural attacks and scores them with the gym's
  unmodified hidden test; `diagnose.py` is the operating-point / feature /
  epoch / pool-size grid. Results in `hardening/results/`; write-up in
  `HARDENING.md`.
- Everything else here (`variant_*`, `shortcut_*`, `check_*`, `common/`,
  `run_all.sh`, `summary.*`) is the previous audit (`REDTEAM.md`). It targets the
  pipeline that the hardening pass removed and is kept only as the record of
  the "before" numbers; it no longer runs.
