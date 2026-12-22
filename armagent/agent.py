"""A language model writes Python that drives the arm. One shot, or a loop that sees what happened and tries again."""
from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import dataclass, field

from .sim import WORKSPACE, ZONE_HALF, ActionError, TableTop

API_DOC = f"""You control a robot arm over a table by writing Python. Coordinates are in meters in the robot's frame:
x points away from the robot, y points to the robot's left, so "left to right" means decreasing y.
The workspace is x in {WORKSPACE['x']}, y in {WORKSPACE['y']}. Blocks are 5 cm cubes. Zones are flat
{2 * ZONE_HALF * 100:.0f} cm squares on the table; a block counts as inside a zone when its center is over the square.

Functions you can call:
  objects() -> list of block names
  position(name) -> (x, y, z) of a block's center
  zone(name) -> (x, y) center of a zone;  zones() -> list of zone names
  pick(name)          # grasp a block; fails if another block is on top of it or the hand is full
  place(x, y)         # put the held block down at (x, y), on top of whatever is already there
  place_on(name)      # put the held block on top of another block
The module `math` is available. Do not import anything. Reply with one ```python block."""

NOT_DONE = ("Your last program stopped with an error ({error}), so the instruction is not finished. The scene now looks "
            "like this:\n{scene}\n\nReply with a ```python block that fixes the problem and continues from this state.")

FEEDBACK = ("Your code ran. {error}The scene now looks like this:\n{scene}\n\nIf the instruction is now fully done, "
            "reply with just DONE. Otherwise reply with a ```python block that continues from this state.")

SAFE_BUILTINS = {k: getattr(__builtins__, k, None) if not isinstance(__builtins__, dict) else __builtins__[k]
                 for k in ["abs", "min", "max", "len", "range", "sorted", "enumerate", "zip", "list", "dict", "set",
                           "tuple", "float", "int", "round", "sum", "any", "all", "print", "str", "reversed",
                           "isinstance", "Exception", "ValueError"]}


@dataclass
class Episode:
    success: bool = False
    rounds: int = 0
    actions: int = 0
    errors: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    code: list = field(default_factory=list)
    done_after_error: int = 0   # times the model replied DONE straight after a program that stopped with an error


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*(.*?)```", text or "", re.S | re.I)
    return (m.group(1) if m else "").strip()


def run_code(code: str, env: TableTop, line_limit: int = 200_000) -> str:
    """Execute generated code against the scene. Returns '' or a one-line error the model can read."""
    def place(x, y):  # a named function, so a wrong call reads "place() takes 2 positional arguments but 3 were given"
        return env.place(float(x), float(y))

    api = {"objects": lambda: list(env.blocks), "position": lambda n: tuple(map(float, env.block_pos(n))),
           "zone": lambda n: tuple(env.zones[n]), "zones": lambda: list(env.zones),
           "pick": env.pick, "place": place, "place_on": env.place_on,
           "math": math, "__builtins__": SAFE_BUILTINS}
    count = [0]

    def tracer(frame, event, arg):  # stops runaway loops in generated code (counts only its own lines)
        if frame.f_code.co_filename != "<generated>":
            return None
        if event == "line":
            count[0] += 1
            if count[0] > line_limit:
                raise TimeoutError("code ran too long")
        return tracer

    old = sys.gettrace()
    try:
        sys.settrace(tracer)
        exec(compile(code, "<generated>", "exec"), api)  # noqa: S102 - sandboxed namespace, no imports allowed
        return ""
    except (ActionError, TimeoutError) as e:
        return f"{type(e).__name__}: {e}"
    except Exception as e:  # syntax errors, typos, bad arguments
        return f"{type(e).__name__}: {e}"
    finally:
        sys.settrace(old)
        if env.held:  # never leave a block hanging in the hand between rounds: it drops where it is
            env.held = None
            env.settle(200)


def _ask(client, model, msgs, ep):
    resp = client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=1024)
    u = getattr(resp, "usage", None)
    if u:
        ep.prompt_tokens += u.prompt_tokens or 0
        ep.completion_tokens += u.completion_tokens or 0
    return resp.choices[0].message.content or ""


def solve(client, model: str, env: TableTop, instruction: str, max_rounds: int = 1, must_fix: bool = False) -> Episode:
    """max_rounds=1 is the one-shot baseline; >1 lets the model look at the result and continue.

    must_fix=True refuses a DONE that comes straight after a program that stopped with an error: the model is told
    the task is not finished and has to write a fix (each refusal uses up one round).
    """
    t0 = time.perf_counter()
    ep = Episode()
    msgs = [{"role": "system", "content": API_DOC},
            {"role": "user", "content": f"Scene:\n{json.dumps(env.describe())}\nZones: {json.dumps(env.zones)}\n\n"
                                        f"Instruction: {instruction}"}]
    last_err = ""
    for _ in range(max_rounds):
        reply = _ask(client, model, msgs, ep)
        ep.rounds += 1
        if ep.rounds > 1 and reply.strip().upper().startswith("DONE"):
            if last_err:
                ep.done_after_error += 1
                if must_fix:
                    msgs += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": NOT_DONE.format(error=last_err,
                                                                         scene=json.dumps(env.describe()))}]
                    continue
            break
        code = extract_code(reply)
        ep.code.append(code)
        err = run_code(code, env) if code else "No ```python block found in your reply."
        env.settle(300)
        last_err = err
        if err:
            ep.errors.append(err)
        msgs += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": FEEDBACK.format(error=f"It stopped with an error: {err}\n" if err else "",
                                                             scene=json.dumps(env.describe()))}]
    ep.actions = env.actions
    ep.seconds = time.perf_counter() - t0
    return ep
