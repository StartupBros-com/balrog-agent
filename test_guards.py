"""The checks that decide whether a run counts and when spending stops. Run: python -m pytest -q test_guards.py"""
import http.client
import io
import json
import multiprocessing
import ssl
import sys
import types
import urllib.error

import pytest

import check_run
from hov_agent import llm
from hov_agent.games import nethack, textworld


@pytest.fixture
def run(tmp_path):
    """A complete made-up run, the shape BALROG leaves behind: (folder, event file)."""
    root, total, seed = tmp_path / "results", [], 0
    for env, n in check_run.PER_TASK.items():
        for t in range(check_run.TASKS[env]):
            (root / env / f"t{t}").mkdir(parents=True)
            for i in range(n):
                seed += 1
                write(root / env / f"t{t}" / f"t{t}_run_{i:02d}", task=f"t{t}", seed=seed)
    (root / "summary.json").write_text(json.dumps({"average_progress": 50.0}))
    (root / "eval.log").write_text("")
    events = tmp_path / "events.log"
    lines = [{"event": "start", "run": 7, "model": "grok-4.6", "thinking": "low"}] * 16 + [{"event": "answer", "tin": 9, "tout": 9}] * 255
    lines += [{"event": "episode", "game": "babyai", "plain": 0}, {"event": "episode", "game": "crafter", "plain": 170}]
    events.write_text("".join(json.dumps(e) + "\n" for e in lines))
    return root, events


def write(stem, model="grok-4.6", agent="custom", tokens=9, **more):
    e = {"progression": 0.5, "input_tokens": 9, "output_tokens": tokens, "client": {"model_id": model}, "agent": {"type": agent}, **more}
    stem.with_suffix(".json").write_text(json.dumps(e))
    stem.with_suffix(".csv").write_text("Step,Action\n0,north\n")


def check(run, monkeypatch, capsys, events=True):
    monkeypatch.setattr("sys.argv", ["check_run.py", str(run[0])] + (["--events", str(run[1])] if events else []))
    return check_run.main(), capsys.readouterr().out


def add(run, *events):
    with open(run[1], "a") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)


def test_a_complete_run_passes(run, monkeypatch, capsys):
    code, out = check(run, monkeypatch, capsys)
    assert code == 0 and out.rstrip().endswith("OK"), out


FIRST = "nle/t0/t0_run_00"
BROKEN = {
    "missing episode": (lambda r: (r[0] / (FIRST + ".json")).unlink(), "4 episodes, expected 5"),
    "same seed twice": (lambda r: write(r[0] / FIRST, task="t0", seed=2), "was played 2 times"),
    "stock agent": (lambda r: write(r[0] / FIRST, task="t0", seed=1, agent="naive"), "not our agent"),
    "other model": (lambda r: write(r[0] / FIRST, task="t0", seed=1, model="other"), "more than one model"),
    "never asked the model": (lambda r: write(r[0] / FIRST, task="t0", seed=1, tokens=0), "no model call"),
    "header only": (lambda r: (r[0] / (FIRST + ".csv")).write_text("Step,Action\n"), "empty trajectory"),
    "resumed": (lambda r: add(r, {"event": "start", "run": 8, "model": "grok-4.6", "thinking": "low"}), "resumed"),
    "two reasoning levels": (lambda r: add(r, {"event": "start", "run": 7, "model": "grok-4.6", "thinking": "high"}), "one reasoning level"),
    "refused calls": (lambda r: add(r, *[{"event": "refused"}] * 4), "4 of 259 model calls were refused"),
    "event file of another run": (lambda r: r[1].write_text(r[1].read_text().splitlines()[0] + "\n"), "not the whole record"),
    "stock agent where the commit says tools": (lambda r: add(r, {"event": "episode", "game": "babyai", "plain": 170}), "not as this commit says: babyai"),
    "tools where the commit says stock agent": (lambda r: add(r, {"event": "episode", "game": "crafter", "plain": 0}), "not as this commit says: crafter"),
    "outage": (lambda r: add(r, {"event": "failed"}), "1 episodes failed"),
}


@pytest.mark.parametrize("case", BROKEN)
def test_a_broken_run_does_not_pass(case, run, monkeypatch, capsys):
    damage, says = BROKEN[case]
    damage(run)
    code, out = check(run, monkeypatch, capsys)
    assert code == 1 and says in out and "NOT A RESULT" in out, out


def test_no_event_file_is_not_a_pass(run, monkeypatch, capsys):
    assert check(run, monkeypatch, capsys, events=False)[0] == 1


def test_a_script_run_passes_only_without_model_calls(run, monkeypatch, capsys):
    for p in run[0].rglob("*_run_*.json"):
        e = json.loads(p.read_text())
        p.write_text(json.dumps({**e, "input_tokens": 0, "output_tokens": 0, "client": {"model_id": "none"}}))
    events = [{"event": "start", "run": 7, "model": "none", "thinking": None}, {"event": "episode", "game": "crafter", "plain": 0}]
    run[1].write_text("".join(json.dumps(e) + "\n" for e in events))
    assert check(run, monkeypatch, capsys)[0] == 0
    write(run[0] / FIRST, task="t0", seed=1, model="none", tokens=5)
    code, out = check(run, monkeypatch, capsys)
    assert code == 1 and "a model call in" in out


@pytest.fixture
def meter(tmp_path, monkeypatch):
    path = tmp_path / "spend.json"
    monkeypatch.setenv("HOV_SPEND_FILE", str(path))
    monkeypatch.setenv("HOV_SPEND_CAP", "0.10")
    monkeypatch.setenv("HOV_PATIENCE", "1")
    for name in ("OPENAI", "XAI"):
        monkeypatch.setenv(name + "_BASE_URL", "https://example.invalid/v1/\r")
        monkeypatch.setenv(name + "_API_KEY", "secret\r")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return path


def answer(*_, **__):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 1000, "total_tokens": 6000}}).encode())


def _add(n):
    for _ in range(n):
        llm.spend(0.001, "grok-4.6")


def test_the_meter_counts_every_worker(meter):
    workers = [multiprocessing.Process(target=_add, args=(50,)) for _ in range(8)]
    [w.start() for w in workers]
    [w.join() for w in workers]
    assert json.loads(meter.read_text())["calls"] == 400 and llm.spend() == pytest.approx(0.4)


def test_the_cap_stops_calls(meter, monkeypatch):
    monkeypatch.setattr(llm.urllib.request, "urlopen", answer)
    model = llm.make_model("grok-4.6")
    with pytest.raises(llm.SpendCapReached):
        for _ in range(9):
            model.ask("hello")
    assert 0.10 <= json.loads(meter.read_text())["usd"] < 0.14


def test_a_damaged_meter_stops_calls(meter):
    meter.write_text('{"usd": 0.0')
    with pytest.raises(llm.SpendCapReached):
        llm.make_model("grok-4.6").ask("hello")


@pytest.mark.parametrize("error, counted", [(TimeoutError(), True), (http.client.IncompleteRead(b""), True), (ssl.SSLError("cut"), True), (urllib.error.URLError("no route"), False)])
def test_only_a_call_that_went_out_counts_as_lost(meter, monkeypatch, error, counted):
    def fail(*_, **__):
        raise error

    monkeypatch.setenv("HOV_PATIENCE", "0")
    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    with pytest.raises(llm.ModelUnavailable):
        llm.make_model("grok-4.6").ask("hello")
    assert (llm.spend() > 0) == counted


@pytest.mark.parametrize("body", [b'{"choices": ["?"]}', b'{"choices": "\xff"}'])
def test_an_answer_of_the_wrong_shape_is_an_outage(meter, monkeypatch, body):
    monkeypatch.setenv("HOV_PATIENCE", "0")
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(body))
    with pytest.raises(llm.ModelUnavailable):
        llm.make_model("grok-4.6").ask("hello")


@pytest.mark.parametrize("model, path", [("grok-4.6", "chat/completions"), ("gpt-6-astra", "responses")])
def test_a_key_with_a_line_ending_is_cleaned(meter, model, path):
    url, headers, _ = llm.make_model(model).request("hello")
    assert headers["authorization"] == "Bearer secret" and url == "https://example.invalid/v1/" + path


@pytest.mark.parametrize("model, url", [("grok-4.6", "https://api.x.ai/v1/chat/completions"), ("gpt-6-astra", "https://api.openai.com/v1/responses")])
def test_the_vendor_is_called_unless_another_address_is_set(meter, monkeypatch, model, url):
    monkeypatch.delenv("OPENAI_BASE_URL"), monkeypatch.delenv("XAI_BASE_URL")
    assert llm.make_model(model).request("hello")[0] == url


@pytest.mark.parametrize("model", ["grok-4.6", "gpt-6-astra", "gemini-3.8-flash"])
def test_a_missing_key_is_named(meter, monkeypatch, model):
    for name in ("OPENAI_API_KEY", "XAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(llm.ModelUnavailable, match="_API_KEY is not set"):
        llm.make_model(model).ask("hello")


def test_a_key_that_cannot_be_sent_is_not_shown(meter, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret\u201d")
    with pytest.raises(llm.ModelUnavailable) as e:
        llm.make_model("gpt-6-astra").ask("hello")
    assert "OPENAI_API_KEY holds a character" in str(e.value) and "secret" not in str(e.value) and llm.spend() == 0


def refuse(monkeypatch, code, body):
    """Every call comes back with this error, and waiting for a better one fails the test."""
    def urlopen(*_, **__):
        raise urllib.error.HTTPError("", code, "", {}, io.BytesIO(body))

    monkeypatch.setenv("HOV_PATIENCE", "9999")
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("it waited"))
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)


def test_an_account_without_credit_is_not_waited_out(meter, monkeypatch):
    refuse(monkeypatch, 429, b'{"error": {"type": "insufficient_quota"}}')
    with pytest.raises(llm.ModelUnavailable, match="insufficient_quota"):
        llm.make_model("gpt-6-astra").ask("hello")


@pytest.mark.parametrize("spent, body", [(0, b"unsupported value: reasoning.effort"), (0.01, b"Incorrect API key provided"), (0.01, b"API_KEY_INVALID")])
def test_a_wrong_key_or_setting_ends_the_run(meter, monkeypatch, spent, body):
    llm.spend(spent, "grok-4.6") if spent else llm.spend(0.01, "grok-4.6", lost=True)  # a call that timed out is no answer
    refuse(monkeypatch, 400, body)
    with pytest.raises(llm.ModelUnavailable, match=body.decode()):
        llm.make_model("grok-4.6").ask("hello")


def test_one_refused_prompt_costs_a_plan_and_not_the_episode(meter, monkeypatch):
    llm.spend(0.01, "grok-4.6")
    refuse(monkeypatch, 400, b"content policy")
    assert llm.make_model("grok-4.6").ask("hello").refused


def openai(monkeypatch, **changes):
    """What `ask` gives when the Responses API sends this answer."""
    r = {"status": "completed", "model": "gpt-6-astra", "output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": "{}"}]}],
         "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400}, "output_tokens": 200}, **changes}
    monkeypatch.setenv("HOV_PATIENCE", "0")
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(json.dumps(r).encode()))
    return llm.make_model("gpt-6-astra", "high").ask("hello")


@pytest.mark.parametrize("name", ["gpt-6-astra", "gpt-6-astra-2026-09-01"])
def test_an_openai_answer_is_read_and_priced(meter, monkeypatch, name):
    reply = openai(monkeypatch, model=name)
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("{}", 1000, 200)
    assert reply.usd == pytest.approx((600 * 10 + 400 * 1 + 200 * 50) / 1e6)


@pytest.mark.parametrize("changes", [{"status": "failed", "error": {"code": "x"}}, {"model": "gpt-6-luna"}, {"model": "gpt-6-astra-law"}])
def test_a_failed_answer_or_another_model_is_not_an_answer(meter, monkeypatch, changes):
    with pytest.raises(llm.ModelUnavailable):
        openai(monkeypatch, **changes)


@pytest.mark.parametrize("opening, second", [("Welcome.\n\n-= Attic =-\nThere is an exit to the north.", "explore"), ("Find the coin.", "look")])
def test_textworld_tools_have_a_room_before_they_start(opening, second):
    game = textworld.TextWorld("")
    seen, last = [opening, "You are carrying nothing."], None
    for text in seen:
        game.steps += 1
        game.observe(text, "", last)
        last = game.reflex()
    assert last == (None if second == "explore" else "look")
    if last:
        game.steps += 1
        game.observe("-= Attic =-\nThere is an exit to the north.", "", last)
    assert next(game.start("explore", {})) == "go north"


def test_a_key_name_is_not_spelled_out_where_text_is_typed():
    game = nethack.NetHack("")
    game.message = "What do you want to write in the dust here?"
    assert game._expand(["Elbereth", "more"]) == [*"Elbereth", "more", "more"]
    assert game._expand([*"Elbereth", "more"]) == [*"Elbereth", "more"]


def test_the_stock_agent_sends_balrogs_messages_and_nothing_else(monkeypatch):
    said = [("user", "rules"), ("assistant", "Noop"), ("user", "Current Observation:")]
    for name in ("OPENAI_API_KEY", "XAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "secret")
    sent = llm.make_model("gpt-6-astra").request(said)[2]
    assert "instructions" not in sent and [(m["role"], m["content"][0]["text"]) for m in sent["input"]] == said
    assert [m["content"][0]["type"] for m in sent["input"]] == ["input_text", "output_text", "input_text"]
    sent = llm.make_model("grok-4.6").request(said)[2]
    assert "response_format" not in sent and [(m["role"], m["content"]) for m in sent["messages"]] == said
    sent = llm.make_model("gemini-3.8-flash").request(said)[2]
    assert "responseMimeType" not in sent["generationConfig"] and [m["role"] for m in sent["contents"]] == ["user", "model", "user"]


@pytest.mark.parametrize("model, where", [("gpt-6-astra", ("instructions",)), ("grok-4.6", ("response_format",)), ("gemini-3.8-flash", ("generationConfig", "responseMimeType"))])
def test_our_own_prompt_asks_every_model_for_json(monkeypatch, model, where):
    for name in ("OPENAI_API_KEY", "XAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "secret")
    sent = llm.make_model(model).request("our prompt")[2]
    for key in where:
        sent = sent[key]
    assert "json" in str(sent).lower()


@pytest.fixture
def agent(monkeypatch):
    """Our agent playing Crafter, with stand-ins for BALROG's classes and for the model: say(steps) -> who chose each action."""
    def module(name, **what):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**what))

    class Naive:
        def __init__(self, client_factory, prompt_builder):
            pass

        def act(self, obs, prev_action):
            return types.SimpleNamespace(completion="stock")

    class Base:
        def __init__(self, client_factory, prompt_builder):
            self.client, self.prompt_builder = client_factory(), prompt_builder

    module("balrog"), module("balrog.agents")
    module("balrog.agents.base", BaseAgent=Base)
    module("balrog.agents.naive", NaiveAgent=Naive)
    module("balrog.client", LLMResponse=lambda model, action, *_: types.SimpleNamespace(completion=action))
    monkeypatch.delitem(sys.modules, "hov_agent.agent", raising=False)
    for name in ("HOV_AUTOPILOT", "HOV_PLAIN", "HOV_TRACE_DIR"):
        monkeypatch.delenv(name, raising=False)
    from hov_agent.agent import HovAgent

    a = HovAgent(lambda: types.SimpleNamespace(model_id="gpt-6-astra"), types.SimpleNamespace(reset=lambda: None, system_prompt=""))
    monkeypatch.setattr(a, "_next_action", lambda: "tools")
    game = types.SimpleNamespace(name="crafter", steps=0, seen=0, in_a_fight=lambda: False, fallback=lambda: "bug")
    game.observe = lambda *_: setattr(game, "seen", game.seen + 1)
    monkeypatch.setattr(sys.modules["hov_agent.agent"], "make_game", lambda _: game)
    a.say = lambda steps: [a.act({"text": {"long_term_context": ""}}).completion for _ in range(steps)]
    return a, game


def test_our_tools_take_crafter_over_at_step_170(agent):
    a, game = agent
    assert a.say(200) == ["stock"] * 169 + ["tools"] * 31 and game.seen == 200 and a.bugs == 0


def test_the_takeover_waits_for_a_fight_but_not_for_ever(agent):
    a, game = agent
    game.in_a_fight = lambda: True
    assert a.say(200) == ["stock"] * 189 + ["tools"] * 11


@pytest.mark.parametrize("setting, who", [("", "tools"), ("crafter:3", "tools"), ("crafter", "stock"), ("nethack", "tools")])
def test_practice_can_choose_who_plays(agent, monkeypatch, setting, who):
    monkeypatch.setenv("HOV_PLAIN", setting)
    assert agent[0].say(5)[-1] == who


def test_a_smoke_run_passes_only_as_a_smoke_run(run, monkeypatch, capsys):
    for p in run[0].rglob("*_run_*.*"):
        if "_run_00." not in p.name:
            p.unlink()
    n = len(list(run[0].rglob("*_run_00.json")))
    lines = [e for e in map(json.loads, run[1].read_text().splitlines()) if e["event"] != "answer"] + [{"event": "answer", "tin": 9, "tout": 9}] * n
    run[1].write_text("".join(json.dumps(e) + "\n" for e in lines))
    assert check(run, monkeypatch, capsys)[0] == 1
    monkeypatch.setattr("sys.argv", ["check_run.py", str(run[0]), "--events", str(run[1]), "--smoke"])
    assert check_run.main() == 0 and "not a result" in capsys.readouterr().out
