# Experiments

The benchmark, the tools around it, and the logs the docs cite. Finished
one-off experiments are not kept as files: they ran against code that has
moved on, and most no longer start. Their verdicts stand in
[docs/MODEL.md](../docs/MODEL.md) and [docs/RESEARCH.md](../docs/RESEARCH.md);
a script or log named there and not found here is in the git history:

```bash
old=$(git rev-list -1 --before=2026-12-22 HEAD)
git show $old:experiments/exp_blend.py      # or $old:docs/MODEL.md, the long version
```

| file | what it is |
|---|---|
| `bench.py` | the gate for every ranking change (below) |
| `exp_dump.py`, `exp_objective.py` | a tab's candidates per training query with features and outcomes, and a sandbox that refits order variants on them in minutes instead of hours |
| `exp_speed.py`, `exp_build.py` | two code trees compared bit for bit: rankers, calibration and population fits; every account's lists on the simulation copy. For changes that must not change a result |
| `sim_api.py`, `ui_sim.py` | the end-to-end simulation (`make sim-up`, `make sim-ui`) |
| `usage_2026-12-20.sql`, `.txt` | how the app is used, and the queries |
| `results_*.txt` | logs cited in the docs or in a comment |

A new one-off script goes in while its question is open. When it is answered,
the verdict goes into the docs, a cited log stays, and the script goes.

## The benchmark: `make bench`

`bench.py` runs on the server against a frozen snapshot (public lists,
catalogue, the reference profile - `make bench-snapshot`, kept under
`bench/data/`, never in git) and the production code: `fit_user`,
`HybridScorer`, `rank.score_candidates`, `rank.rerank`. 300 held-out users
each at 25 / 150 / 400 list entries and with their whole lists (`--whole
300`), and the reference profile's 8 splits. The groups share their users
(about 390 different ones in all): a figure over all groups needs errors
clustered by user. One cutoff for everyone, 182 days
before the snapshot: nothing fitted knows what came later.

Each run is paired by user with `bench/baseline.json`. What decides:

- **Safe Bets is judged by what is liked**: `lauc` and `lndcg` (are liked
  titles ordered before the ones rated low or dropped) and `bad10`.
- **Discover is judged by what it finds**: `disc_ips50` (recall weighted
  against popularity), `disc_hit10`, and `disc_r50old` for the older titles.
- `rho` of the shown score, and Hidden Gems' recall and top 10.
- These are one family under Holm's correction at 0.05.
- **Guards**: Safe Bets' `hit10`, `r50`, `r50old` may give up at most 10 %, the
  shown tabs together (`any2_r50`) at most 3 %.

Everything else is described, not judged. The docstring of `bench.py` explains
every metric. `--arm NAME:setting=value` runs several variants on the same
people: settings of the lists, of the order key, and of the user's own model
(fitted again for that arm). The learned orders stay the configured ones, so a
gain from a key or model setting still needs `--retrain`, which gives every arm
its own and also measures how they are trained. `--freeze` keeps all runs on
the same live tables; `--compare NEW BASE` reads two saved runs again. A
population model is refitted only when its code changes, a learned order when
its code or settings do (model and all orders: 18 minutes on six cores).

Two limits to keep in mind when reading a result:

- **From 2026-10-10 to 2026-12-05 the learned orders in the benchmark read the
  live catalogue** instead of the snapshot's (`results_liked_2026-12-05.txt`).
  The leak grows with the days since the snapshot: a verdict on a learned order
  from November is open until it is run again.
- **The same held-out users decided almost every setting.** Before a close
  call, run its arms with `--unread`: held-out users the baseline never read.
  With many arms choose on `--part 1/2` and confirm the choice on `--part 2/2`.
  With `--whole 5000` it takes all who qualify (about 800; three minutes per
  100 with seven arms). In the snapshot of 2026-12-22 the tuning of that day
  has read them all: the next question needs a new snapshot.
