# Self-improving text-to-SQL on BIRD

An agent that answers the [BIRD](https://bird-bench.github.io/) text-to-SQL benchmark and learns from its
own mistakes while it does so. After a failed query it works out what went wrong and writes itself a note.
Later questions are answered with those notes at hand. The language model itself is not trained.

There are two agents to compare. `hermes` uses [Hermes Agent](https://github.com/NousResearch/hermes-agent)
with its own memory and skills. `builtin` is a short loop of writing, running and repairing a query, with a
list of lessons. Both run on Snellius against a model served by vLLM inside the job.

There are no results yet. The code has been tested against a stand-in for the model, not on Snellius.

## Getting started

On a Snellius login node:

```bash
bash slurm/setup.sh
bash slurm/download_data.sh
bash slurm/doctor.sh
sbatch --time=01:00:00 slurm/run.sbatch --name smoke --limit 5
```

`doctor.sh` checks the modules, partition, environments and data. To change the model, the storage location
or module names, create `slurm/local.env`; `slurm/env.sh` lists the variables. By default data goes to
`/scratch-shared`, where old files are deleted.

A full run, with and without learning:

```bash
sbatch slurm/run.sbatch --name off  --agent hermes --learn off
sbatch slurm/run.sbatch --name exec --agent hermes --learn execution

BIRD=~/venvs/birdevolve/agent/bin/bird
$BIRD report runs/exec
$BIRD compare runs/off runs/exec
$BIRD lessons runs/exec          # the notes it wrote
```

If a job reaches its time limit, submit the same line again and it continues.

## Learning modes

| `--learn` | what the agent gets to see |
| --- | --- |
| `off` | nothing |
| `execution` | its own SQL errors and empty results |
| `gold` | also the gold query, once its answer has been stored |

Many wrong queries run without an error, and `execution` cannot notice those. Scores with `gold` cannot be
compared with the BIRD leaderboard, unless the agent learned on the training questions and was tested with
its memory frozen.

## More

- [Experiments](docs/experiments.md): comparing all options, which failures go away, and whether learning
  carries over to new databases
- [Details](docs/details.md): failure types, schema selection, data, scoring, and what has been tested

Some ideas come from [CROW-SQL](https://github.com/GameModes/CROW-SQL): it shows its agent recent failed
queries and has a "senior agent" that selects tables first. None of its code is used here.
