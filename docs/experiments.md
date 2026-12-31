# Experiments

`BIRD` stands for `~/venvs/birdevolve/agent/bin/bird`. The scripts only show their plan and the highest
possible cost until you add `--submit`. Submitting again continues unfinished runs and leaves finished and
queued ones alone.

## Comparing the options

```bash
bash slurm/ablation.sh
HOURS=1 bash slurm/ablation.sh --prefix pilot --submit -- --limit 50
SEEDS="1 2 3" bash slurm/ablation.sh --submit
bash slurm/ablation.sh --score
```

This runs both agents with each learning mode, with and without schema selection: 12 jobs per seed. `--extra`
adds runs with one memory for all databases, and runs without BIRD's hints. A single memory means one question
at a time, so those take much longer.

`--score` ranks the setups and estimates what each option contributes, using only runs that are otherwise the
same. It refuses to mix runs that differ in something else, such as the model. The tables are saved as
`runs/ablation.md` and `runs/ablation.csv`.

`--limit 50` uses the same 50 questions everywhere. One question is then worth 2 points, so a pilot tells you
whether everything works and how long it takes, but not which setup is best.

## Which failures go away

```bash
$BIRD matrix --base runs/abl-hermes-off-full-s* --new runs/abl-hermes-execution-full-s*
```

The result is a web page, `runs/matrix.html`, with the change of each failure type per database. A change
counts only if it holds across databases (sign-flip test over databases, Holm correction over failure types).
The page also shows accuracy over time, what each failure turned into, how well the queries find the right
tables and columns, and how many mistakes the agent could have noticed itself.

Use three seeds. We simulated the 11 Mini-Dev databases to see how sensitive the test is:

| simulated change in one failure type | seeds | detected |
| --- | ---: | ---: |
| halved | 3 | 87% |
| halved | 1 | 49% |
| down by a quarter | 3 | 29% |

About 5% of simulated experiments reported a change that was not there.

The failure types are assigned by rules, so it is worth checking them by hand. `label-sample` writes a
spreadsheet of wrong answers without the assigned type. Fill in the `label` column and pass the file on:

```bash
$BIRD label-sample runs/abl-hermes-off-full-s1
$BIRD matrix --base ... --new ... --labels runs/labels.csv
```

## Learning on some databases, testing on others

```bash
bash slurm/download_data.sh train
bash slurm/checkpoints.sh
SEEDS="1 2 3" bash slurm/checkpoints.sh --submit
bash slurm/checkpoints.sh --score
```

The agent learns from 500 training questions. Its memory is copied after 0, 100, 250 and 500 of them, and each
copy is tested on Mini-Dev without further learning. The 69 training databases and the 11 test databases have
none in common. The copy at 0 has the same prompts and tools with an empty memory, which makes it the baseline.

Questions come from `train-filtered`, BIRD's own selection of 6,601 training questions whose gold queries were
checked. Learning runs one question at a time. If it reaches the time limit, Slurm cancels the tests that wait
for it; submit again to continue.

`runs/ckpt-hermes.html` shows accuracy against the number of questions learned from, with one test for a trend
across databases. In simulations with three seeds, that test detected a gain of about 5 points in 84% of cases
and reported a trend without any gain in 6%.
