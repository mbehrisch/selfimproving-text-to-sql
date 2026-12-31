# Self-improving text-to-SQL on BIRD

Runs the [BIRD](https://bird-bench.github.io/) text-to-SQL benchmark on Snellius with an agent that
learns while it works. When a query fails, the agent reflects on the failure and stores a lesson,
which it uses for the following questions.

Two agents share the same prompts, database access and scoring:

- `hermes`: [Hermes Agent](https://github.com/NousResearch/hermes-agent) solves each question through
  database tools and keeps what it learns in its own memory and skills.
- `builtin`: a small generate, execute, repair loop with a playbook of lessons. It is
  faster and serves as the comparison for Hermes.

The model runs inside the job with vLLM, so no API key is needed.

## Run it on Snellius

On a login node, from the root of this repository:

```bash
bash slurm/setup.sh            # two Python environments under ~/venvs/birdevolve
bash slurm/download_data.sh    # BIRD dev, Mini-Dev and the model
bash slurm/doctor.sh           # checks modules, partition, environments, data
sbatch --time=01:00:00 slurm/run.sbatch --name smoke --limit 5
```

Then the comparison this repository is for:

```bash
sbatch slurm/run.sbatch --name hermes-off  --agent hermes --learn off
sbatch slurm/run.sbatch --name hermes-exec --agent hermes --learn execution
sbatch slurm/run.sbatch --name hermes-gold --agent hermes --learn gold
```

Submitting the same line again resumes a run that hit its time limit. To look at results:

```bash
BIRD=~/venvs/birdevolve/agent/bin/bird
$BIRD report runs/hermes-exec
$BIRD compare runs/hermes-off runs/hermes-exec    # paired, with McNemar's test
$BIRD run --help
```

Settings such as the model, storage location or module names go in `slurm/local.env`; the variables
are listed in `slurm/env.sh`. Slurm options can be given to `sbatch`, for example `--account`.

## What the agent may learn from

| `--learn` | The agent sees | Use |
| --- | --- | --- |
| `off` | nothing | baseline |
| `execution` | its own SQL errors and empty results | learning without labels |
| `gold` | also the reference query, after its answer is stored | upper bound, or training |

With `gold`, every question is still answered before its reference query is shown. The score is
therefore a valid online-learning result, but it is **not comparable with the BIRD leaderboard**.
Related questions about the same database can profit from each other. For a comparable number, learn on
the training questions and test the frozen memory, as in [Checkpoints](#checkpoints-does-experience-carry-over).

`--memory-scope db` (the default) keeps one memory per database and solves databases in parallel.
`global` keeps one memory for everything and runs one question at a time.

Hermes gets database tools and no shell or file access, so it cannot read the gold queries from disk.

Sampling is random by default, because the model's authors advise against greedy decoding. Repeat runs
and vary `--seed` (question order) before drawing conclusions from small differences.

## Failure categories

Lessons are filed by the kind of mistake they prevent: `schema`, `join`, `value_filter`, `aggregation`,
`calculation`, `output`, `interpretation`, `syntax`, `timeout` and `no_answer`. The definitions are in
`src/birdevolve/failures.py`; edit them there to change the taxonomy everywhere.

- `builtin` keeps at most 6 lessons per category, so one frequent mistake cannot crowd out the others.
  After a failed attempt, the lessons for that kind of failure are repeated in the repair prompt.
- `hermes` is told to mark memory entries with the category and to keep one skill per category, such as
  `sql-value-filter`. Hermes manages its own notes, so this is a convention and not enforced.

Rules suggest a category and the model may choose another when it writes the lesson. In `execution` mode
the suggestion uses only the agent's own errors and empty results. Every wrong answer is also labelled by
comparing it with the gold query. These labels are approximate, are the same rules for every run, and are
not shown to the agent except with `--learn gold`.

As a check, the rules were run on predictions that BIRD published for the 2025 Mini-Dev. Of the wrong
answers, 104 of 288 (GPT-4 Turbo) and 85 of 298 (Llama 3 70B) raised an error, timed out or returned
nothing. The rest ran normally with a wrong result, which `--learn execution` cannot notice. The rules
left 25 and 22 answers as `unclear`.

```bash
$BIRD lessons runs/hermes-exec                    # what was learned, by category
$BIRD compare runs/hermes-off runs/hermes-exec    # also shows failures by category
```

## Schema selection

With `--schema select`, an extra model call first picks the tables and columns a question needs. The SQL
step then sees those with their meaning and example values, and all other columns by name only, so a wrong
choice hides nothing. Lessons filed under `schema` are given to this step. After an unknown table or
column, `builtin` gets the full schema back; `hermes` can look up any table with its tools.

```bash
sbatch slurm/run.sbatch --name hermes-select --agent hermes --learn execution --schema select
$BIRD compare runs/hermes-exec runs/hermes-select
```

The report splits accuracy by whether the selection contained every column the gold query reads. The agent
is told what was left out only with `--learn gold`. The default is `--schema full`, because the benefit
has not been measured with a real model.

## Ablation: all options against each other

```bash
bash slurm/ablation.sh                                         # show the plan and maximum cost
HOURS=1 bash slurm/ablation.sh --prefix pilot --submit -- --limit 50   # cheap pilot
SEEDS="1 2 3" bash slurm/ablation.sh --submit                  # full grid, three runs per setup
bash slurm/ablation.sh --score                                 # ranking and effect of each option
```

The grid is agent (2) x learning (3) x schema (2), so 12 jobs per seed. `--extra` adds global memory and
no evidence for both agents; global memory answers one question at a time and takes much longer. Repeating
the `--submit` command resumes unfinished runs and skips finished or queued ones.

The score has two parts, also written to `runs/ablation.md` and `runs/ablation.csv`. The ranking lists
every setup with its accuracy, spread and cost. The effects compare only runs that differ in a single option, with
an interval from resampling questions. Runs with other differences, such as the model, are refused.

`--limit` uses the same random sample of questions for every setup and seed. Small pilots mainly show that
everything works: with 50 questions, one question is worth 2 points.

## Failure matrix: does it learn, and where?

```bash
$BIRD matrix --base runs/abl-hermes-off-full-s* --new runs/abl-hermes-execution-full-s*
```

This compares runs without and with learning on the same questions and writes `runs/matrix.html`, one page
to open or share. It shows:

- **Failure mode by database**: the change in failures per 100 questions. A mode is called reliably improved only
  if it falls across databases (sign-flip test over databases, Holm-corrected for the number of modes).
- **Learning curve**: accuracy of both arms by the share of questions a memory has seen. Both arms answer the
  same questions, so difficulty cancels out in the gap.
- **Fixed or replaced**: what each failure turned into.
- **Retrieval**: precision, recall and F1 of tables and columns, for the schema selection and the final query.
- **Noticing**: how many wrong answers show an error or empty result, which is all that `execution` can use.

In a simulation of the 11 Mini-Dev databases, false claims appeared in about 5% of experiments. A failure mode
that was halved was found in 87% of cases with three seeds and in 49% with one. A drop of a quarter was found in
only 29% with three seeds, so "not shown" does not mean "no effect". The training split has more databases and
gives stronger evidence.

The failure labels come from rules, so check them before relying on them. Export a sample, fill in the `label`
column by hand, and add precision, recall and a confusion matrix of the rules to the page:

```bash
$BIRD label-sample runs/abl-hermes-off-full-s1
$BIRD matrix --base ... --new ... --labels runs/labels.csv
```

Runs made before this feature lack the data for the curve and retrieval parts.

## Checkpoints: does experience carry over?

```bash
bash slurm/download_data.sh train                     # once: training questions and databases
bash slurm/checkpoints.sh                             # show the plan and maximum cost
SEEDS="1 2 3" bash slurm/checkpoints.sh --submit      # repeat to resume
bash slurm/checkpoints.sh --score                     # learning curve in runs/ckpt-hermes.html
```

The agent learns on 500 training questions and keeps a copy of its memory after 0, 100, 250 and 500. Each
copy is then frozen and tested on the same Mini-Dev questions. The 69 training databases and the 11 test
databases do not overlap, and no test answer is ever shown to the agent, so a rising curve means that
experience carries over to unseen databases. Checkpoint 0 is the fair baseline: same prompts and tools, empty
memory.

- Learning uses `train-filtered`, BIRD's own selection of 6,601 training questions with checked gold queries.
- Learning is one question at a time, because it builds one memory. Testing runs databases in parallel.
- Tests wait for their learning run. If that hits its time limit, Slurm cancels them; submit again to resume.
- The claim rests on one trend test across databases. In a simulation with three seeds it raised a false alarm
  in 6% of cases and found a gain of about 5 points in 84%.

`bird matrix --base runs/ckpt-hermes-test0-s* --new runs/ckpt-hermes-test500-s*` shows which failures changed.

## Data and scoring

- `--split minidev` (default): 500 questions, October 2026 release, pinned by revision and checksum.
  Scores are not comparable with results on the 2024 or 2025 Mini-Dev.
- `--split train-filtered` and `train`: questions to learn from, see above.
- `--split dev`: 1,534 questions, the June 2024 archive. Gold queries 518 and 701 took more than 45
  seconds in our check, so they count as wrong under BIRD's 30 second limit.
- Execution accuracy follows the official script: the set of predicted rows must equal the set of gold
  rows, with one 30 second limit for both queries. Runs also write `predict_<split>.json` in the format
  of the official evaluation scripts.

A question on which the agent or server fails is tried again when the run is resumed, in up to three jobs.
After that it counts as wrong.

Each run directory holds `config.json`, `report.txt` and one folder per memory under `shards/`.
There, `results.jsonl` has every attempt, `learning.jsonl` every change to the memory, and
`playbook.json` or `home/memories` and `home/skills` what was learned.

If the model server fails, the run stops after five failures in a row. Affected questions are marked,
not learned from, and tried again on resume.

## What was checked, and what was not

Tested without a GPU: scoring on the real databases (all 500 Mini-Dev gold queries pass), the download
script, and the complete job script with both agents, including kill and resume, against a stand-in for
the model server.

Not tested: anything on Snellius itself, and vLLM with the real model. SURF's documentation refuses
automated access, so the partition, core counts, module names and the 14-day cleanup of
`/scratch-shared` come from
[another project's Snellius notes](https://github.com/Zare2001/ProjectWorldWide/blob/HEAD/sites/snellius.sh),
which were read off the machine. `slurm/doctor.sh` checks the ones that matter. Compare the rest with the
[SURF user guide](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/74227835/User+guide).

- One H100 is a quarter node and is billed at 192 SBU per hour according to those notes, so the default
  12 hour job costs up to 2,304 SBU.
- vLLM 0.36 is built for CUDA 13. If `bird-<job>.vllm.log` reports that the driver is too old, set an
  older `VLLM_VERSION` that supports the model.
- The default model, `Qwen/Qwen3.8-27B-FP8`, has 31 GB of weights and is meant for an H100. It leaves too
  little room for a 64k context on a 40 GB A100.

## Relation to CROW-SQL

[CROW-SQL](https://github.com/GameModes/CROW-SQL) gives its agent the last five failed queries for the
current database. This project takes over that idea and extends it: failures become general lessons that
persist, can be edited or removed, and can be carried to another run. The schema
selection step follows its "senior agent". No CROW-SQL code is used.

## Development

```bash
pip install -e '.[hermes,dev]' && pytest
```
