# Robot Arm Coding Agent

Tell a robot arm what to do in plain English ("swap the red and blue blocks") and let a language model write the
Python program that does it. This project measures how often that works on a simulated Franka Panda arm, and how
much it helps to let the model **watch what its program did and keep going**: see an error or the new layout of
the table, then write more code.

## The setup

- **Robot and physics.** MuJoCo with the Franka Emika Panda model from MuJoCo Menagerie (downloaded at run time,
  Apache-2.0). The arm moves along paths from an inverse-kinematics solver that keeps the gripper pointing down
  and respects the arm's real joint limits and reach. Blocks are 5 cm cubes with real contact physics, so a block
  set down off-center falls off the tower.
- **What the model may call.** `objects()`, `position(name)`, `zone(name)`, `pick(name)`, `place(x, y)`,
  `place_on(name)`. A pick fails if another block is on top; a place fails outside the table. The generated code
  runs in a sandbox with no imports and a cap on loop length.
- **Nine tasks**, each on random layouts: put red on blue; stack everything; everything into the green zone; each
  block into its own color's zone; a red-green-blue row 10 cm apart; move the farthest block into the red zone
  without touching the others; swap two blocks (needs a free spot to park one); take a tower apart; build a tower in
  a set order inside a zone.
- **Success** is checked on the final physical state of the scene, not on the code.
- **Hand-written reference solutions** for every task pass on every layout, so a failure is the model's failure
  and not an unfair task.

## Three methods

| Method | What the model gets |
|---|---|
| One shot | The scene and the instruction; it writes one program, which runs once |
| Agent | The same, then after each program runs it sees any error and the new scene, and may write up to 3 more programs or reply DONE |
| Agent, must fix | The agent, except that a DONE sent straight after a program that stopped with an error is refused: the model is told the task is not finished and has to write a fix |

The run also counts how often the model says DONE right after its own program failed, and how often an episode
with an error still ends in success.

## Run it

```bash
pip install -r requirements.txt
pytest -q                                          # 12 tests: physics, rules, sandbox, task checks, feedback loop
python run_eval.py --oracle --seeds 10             # reference solutions on 90 layouts
ollama pull qwen2.5:1.5b && python run_eval.py --smoke
bash efabric_run.sh                                # full run: vLLM + Qwen2.5-Coder-7B, 9 tasks x 20 layouts
```

## Results

See `RESULTS.md`.

Built with AI pair-programming (Claude Code); I reviewed and ran it.
