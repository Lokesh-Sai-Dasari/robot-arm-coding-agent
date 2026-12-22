"""The feedback loop, driven by a scripted stand-in for the language model (no network needed)."""
from armagent.agent import solve
from armagent.sim import TableTop, fetch_model
from armagent.tasks import layout, make_tasks

BAD = "```python\nplace(0.5, 0.0, 0.05)\n```"          # wrong: place() takes x, y only
GOOD = "```python\npick('red_block')\nplace_on('blue_block')\n```"


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = self.completions = self

    def create(self, model, messages, **kwargs):
        reply = self.replies.pop(0)
        message = type("M", (), {"content": reply})()
        return type("R", (), {"usage": None, "choices": [type("C", (), {"message": message})()]})()


def run(must_fix):
    fetch_model()
    blocks, zones = layout(1000)
    env = TableTop(blocks, zones)
    task = next(t for t in make_tasks(zones) if t.name == "red_on_blue")
    start = {b["name"]: (b["x"], b["y"], b["z"]) for b in env.describe()}
    ep = solve(FakeClient([BAD, "DONE", GOOD, "DONE"]), "fake", env, task.instruction, max_rounds=4, must_fix=must_fix)
    return ep, bool(task.check(start, env.describe()))


def test_done_after_error_ends_the_plain_agent():
    ep, ok = run(must_fix=False)
    assert ep.rounds == 2 and ep.done_after_error == 1 and not ok
    assert "place() takes 2 positional arguments" in ep.errors[0]


def test_must_fix_refuses_done_after_error():
    ep, ok = run(must_fix=True)
    assert ep.rounds == 4 and ep.done_after_error == 1 and ok
