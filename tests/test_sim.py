import pytest

from armagent.agent import extract_code, run_code
from armagent.oracle import SOLUTIONS
from armagent.sim import ActionError, TableTop
from armagent.tasks import layout, make_tasks


@pytest.fixture()
def env():
    return TableTop({"red_block": (0.45, 0.15, 0.025), "blue_block": (0.55, -0.1, 0.025),
                     "green_block": (0.4, -0.2, 0.025)},
                    {"red_zone": (0.6, 0.25), "green_zone": (0.35, 0.05), "blue_zone": (0.62, -0.25)})


def test_stack_and_describe(env):
    env.pick("red_block"); env.place_on("blue_block"); env.settle(300)
    d = {e["name"]: e for e in env.describe()}
    assert d["red_block"]["on_top_of"] == "blue_block"


def test_cannot_pick_buried_block(env):
    env.pick("red_block"); env.place_on("blue_block")
    with pytest.raises(ActionError, match="on top of it"):
        env.pick("blue_block")


def test_workspace_and_hand_rules(env):
    with pytest.raises(ActionError, match="not holding"):
        env.place(0.5, 0.0)
    env.pick("green_block")
    with pytest.raises(ActionError, match="outside the workspace"):
        env.place(0.95, 0.0)


def test_generated_code_is_sandboxed(env):
    assert "ImportError" in run_code("import os", env) or "__import__" in run_code("import os", env)
    assert "too long" in run_code("while True:\n    pass", env, line_limit=1000)
    assert run_code("pick('red_block'); place_on('green_block')", env) == ""


def test_extract_code():
    assert extract_code("x\n```python\npick('a')\n```") == "pick('a')"
    assert extract_code("no code") == ""


@pytest.mark.parametrize("task", ["tower", "swap", "unstack", "row"])
def test_oracle_solves_task(task):
    blocks, zones = layout(1003, tower_start=task == "unstack")
    t = next(x for x in make_tasks(zones) if x.name == task)
    env = TableTop(blocks, zones)
    start = {b["name"]: (b["x"], b["y"], b["z"]) for b in env.describe()}
    assert run_code(SOLUTIONS[task], env) == ""
    env.settle(300)
    assert t.check(start, env.describe())


def test_checks_reject_untouched_scene():
    blocks, zones = layout(1001)
    env = TableTop(blocks, zones)
    start = {b["name"]: (b["x"], b["y"], b["z"]) for b in env.describe()}
    fails = [t.name for t in make_tasks(zones) if not t.check(start, env.describe())]
    assert {"red_on_blue", "tower", "swap", "ordered_tower"} <= set(fails)
