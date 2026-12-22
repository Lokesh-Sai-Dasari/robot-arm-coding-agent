# Results

Every number here is copied from `out/metrics.json` and `out/metrics_oracle.json` of the run described below.

## The run

| | |
|---|---|
| Command | `bash efabric_run.sh` (reference solutions first, then the three methods) |
| Date | 2026-12-22 (UTC) |
| Hardware | One NVIDIA RTX A5000 (24 GB), 24 CPU cores, 48 GB RAM (UW–Madison CS EFabric cluster) |
| Model | `Qwen/Qwen2.5-Coder-7B-Instruct`, served with vLLM, temperature 0 |
| Size | 9 tasks x 20 random layouts = 180 episodes per method |

## Success rate

| Method | Episodes solved | Success rate | Rounds per episode | Tokens per episode |
|---|---|---|---|---|
| Hand-written reference solutions | 180 of 180 | 100.0% | 1 | 0 |
| One shot | 52 of 180 | 28.9% | 1 | 603 |
| Agent (sees the result, may continue or say DONE) | 55 of 180 | 30.6% | 2 | 1,423 |
| Agent, must fix (a DONE right after an error is refused) | 70 of 180 | 38.9% | 2.93 | 2,554 |

The reference solutions pass on every layout, so each failure below is the model's and not an unsolvable task.

## What the feedback loop did and did not do

Letting the model look at the result of its program barely helped: 28.9% to 30.6%. The reason shows up in the
counts the run keeps:

| | One shot | Agent | Agent, must fix |
|---|---|---|---|
| Episodes where a program stopped with an error | 85 | 86 | 84 |
| ...in which the model then replied DONE | n/a | 86 | 84 |
| ...that still ended in success | 0 | 0 | 15 |

In the plain agent the model's program stopped with an error in 86 episodes, and in all 86 the model's next reply
was DONE. It was shown the error message and the unchanged table and still declared the job finished. None of
those episodes succeeded.

The must-fix method changes one thing: a DONE that comes straight after an error is refused, and the model is told
the task is not finished and has to write a fix. With that, 15 of the 84 errored episodes ended in success and the
overall rate rose from 30.6% to 38.9%. The cost is more model calls: 2.93 rounds and 2,554 tokens per episode
instead of 2 rounds and 1,423 tokens.

## By task (solved out of 20 layouts)

| Task | One shot | Agent | Agent, must fix |
|---|---|---|---|
| Put red on blue | 20 | 20 | 20 |
| Stack everything into a tower | 3 | 2 | 11 |
| Everything into the green zone | 7 | 8 | 9 |
| Each block into its own color's zone | 16 | 18 | 19 |
| Red-green-blue row, 10 cm apart | 0 | 0 | 0 |
| Farthest block into the red zone | 4 | 4 | 4 |
| Swap two blocks | 0 | 0 | 0 |
| Take a tower apart | 0 | 0 | 4 |
| Tower in a set order inside a zone | 2 | 3 | 3 |

Most of the must-fix gain is on the tower task (2 to 11) and on taking a tower apart (0 to 4). The row and swap
tasks stay at zero for every method: they need a plan (exact spacing, or a free spot to park a block), and being
made to retry does not supply one.

## Caveats

- One model, one run. An earlier run of the first two methods on the same layouts (2026-12-11, same model and
  hardware) gave 31.1% for one shot and 31.7% for the agent, so results move by a few episodes between runs even
  at temperature 0, because the server batches requests together. The 8-point must-fix gain is larger than that
  spread, but it is a single run.
- 20 layouts per task is a small sample for any single task.
- The must-fix rule only triggers on a program that raised an error. A program that runs cleanly but leaves the
  blocks in the wrong place is not caught by it.
