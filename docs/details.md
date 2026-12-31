# Details

## One question, step by step

1. With `--schema select`, the model first picks the tables and columns it needs. Those are then shown with
   their meaning and example values, and all others by name. The default, `--schema full`, shows everything.
2. The model writes a query, with its notes in view, and runs it on a read-only copy. After an error or an
   empty result it can try again.
3. The answer is scored and stored.
4. If something went wrong, the model gets the attempts and the feedback, and adds, rewrites or removes notes.

The answer is stored before step 4, so it cannot be changed afterwards. Hermes has database tools and no
shell or file access, which keeps the gold queries out of reach.

`--memory-scope db` keeps separate notes per database and works on several databases at once. `global` keeps
one set of notes and handles one question at a time.

## Failure types

Notes are filed under `schema`, `join`, `value_filter`, `aggregation`, `calculation`, `output`,
`interpretation`, `syntax`, `timeout` or `no_answer`. They are defined in `src/birdevolve/failures.py`.
`builtin` keeps up to 6 notes per type and repeats the matching ones after a failed attempt. `hermes` is asked
to use the same types, but manages its own notes.

Wrong answers are also labelled by rules that compare them with the gold query. The agent sees this label only
with `--learn gold`. On predictions that BIRD published for the 2025 Mini-Dev, the rules could not place 25 of
288 wrong answers by GPT-4 Turbo and 22 of 298 by Llama 3 70B. An error, a timeout or an empty result occurred
in 104 and 85 of them.

## Data and scoring

| `--split` | questions | |
| --- | ---: | --- |
| `minidev` | 500 | default; October 2026 release, not comparable with the 2024 and 2025 versions |
| `dev` | 1,534 | June 2024 archive |
| `train-filtered` | 6,601 | training questions with checked gold queries |
| `train` | 9,428 | all training questions |

An answer is correct if its set of rows equals that of the gold query, with 30 seconds for both queries
together, as in BIRD's own script. Gold queries 518 and 701 of `dev` took more than 45 seconds in our check and
therefore always count as wrong. Each run also writes `predict_<split>.json` for BIRD's evaluation scripts.

If the model server fails, the run stops after five failures in a row. The affected questions are tried again
when the run continues, in up to three jobs, and then count as wrong.

The model samples its answers, because its authors advise against always taking the most likely word. Two runs
of the same setup will differ.

## What has been tested

The scoring was checked on the real databases, where all 500 Mini-Dev gold queries pass. The download script
and the job script ran from start to finish with both agents, including stopping and continuing, with a
stand-in for the model server.

Nothing has run on Snellius or with the real model. SURF's documentation does not allow automated access, so
the partition, core counts, module names and the 14-day limit on `/scratch-shared` come from
[notes of another project](https://github.com/Zare2001/ProjectWorldWide/blob/HEAD/sites/snellius.sh) that uses
the machine. Compare them with the
[SURF user guide](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/74227835/User+guide).

According to those notes an H100 costs 192 SBU per hour, or 2,304 SBU for a 12-hour job. vLLM 0.36 needs a
driver for CUDA 13; if `bird-<job>.vllm.log` says the driver is too old, set an older `VLLM_VERSION`. The
default model, `Qwen/Qwen3.8-27B-FP8`, has 31 GB of weights. A 40 GB A100 has too little memory left for the
64k context that Hermes needs.

## Development

```bash
pip install -e '.[hermes,dev]' && pytest
```
