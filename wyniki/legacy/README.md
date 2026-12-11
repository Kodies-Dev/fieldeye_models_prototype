# wyniki/legacy - results of earlier experiments

Results and scripts of the experiments that led to the final model. They were removed from the
working tree during the clean-up (commit 0e8ba72) and are restored here, unchanged, because the
project documentation (chapters 3-6) refers to them.

| Where | Restored from |
|---|---|
| `dni_*_wg.json`, `prog_*.json`, `wg100_*.json`, `wg_sudars_*.json`, `models/` | commit `24e7e2e` |
| `ewis1_test/`, `inferencja/`, `kandydaci/`, `kolory/`, `sezon/`, `scripts/` | commit `56fc2f7` (`0e8ba72^`, the state before the clean-up) |

`models/` and `scripts/` hold the old versions of the code that produced these results (e.g. the
three-stage training plan, `dobierz_prog()`). They are kept for reference only and may not run
against the current code. The final model's own results are in `wyniki/model_koncowy/`.
