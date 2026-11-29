from forgeai.config import load_config
from forgeai.llm import LLM, Completion, DailyLimitExceeded


class DailyCappedBackend:
    """First model in the pool is at its daily cap; the fallback answers."""

    name = "groq"

    def __init__(self):
        self.calls = []

    def complete(self, system, messages, model, max_tokens, effort):
        self.calls.append((model, effort))
        if model == "openai/gpt-oss-20b":
            e = DailyLimitExceeded("TPD")
            e.retry_after = 99999
            raise e
        return Completion('{"ok": true}', 10, 5)


def test_daily_limit_falls_back_and_is_recorded():
    cfg = load_config(overrides={"cache": False})
    be = DailyCappedBackend()
    llm = LLM(cfg, backend=be)
    assert llm.complete("s", "p", stage="agent.test", role="agent") == '{"ok": true}'
    assert [m for m, _ in be.calls] == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    # the exhausted model is skipped on later calls instead of being hit again
    llm.complete("s", "p2", stage="agent.test", role="agent")
    assert [m for m, _ in be.calls].count("openai/gpt-oss-20b") == 1
    by_model = llm.ledger.summary()["by_model"]
    assert by_model["openai/gpt-oss-120b"]["fallback_calls"] == 2


def test_judge_fallback_uses_valid_effort():
    llm = LLM(load_config(), backend=DailyCappedBackend())
    pool = llm.models_for("judge")
    assert [m for m, _ in pool] == ["cerebras:qwen-3.8-27b", "qwen/qwen3.8-27b"]
    assert all("qwen" in m for m, _ in pool)  # judge never falls back to the agent's model family


class AllCappedBackend(DailyCappedBackend):
    def complete(self, system, messages, model, max_tokens, effort):
        self.calls.append((model, effort))
        e = DailyLimitExceeded("TPD")
        e.retry_after = 60  # would normally be waited out (< daily_limit_max_wait)
        raise e


def test_chat_fails_fast_instead_of_waiting_for_quota():
    import time

    from forgeai.llm import LLMError

    llm = LLM(load_config(overrides={"cache": False}), backend=AllCappedBackend())
    t0 = time.time()
    try:
        llm.complete("s", "p", stage="chat", role="agent")
        raise AssertionError("expected LLMError")
    except LLMError as e:
        assert "quota" in str(e)
    assert time.time() - t0 < 5


def test_each_web_build_gets_its_own_budget_clock():
    """The web UI keeps one client for hours; a new build must not inherit its age or token count
    (found while rehearsing the live demo: 'time budget exhausted (15641s > 7200s)' on the first call)."""
    llm = LLM(load_config(overrides={"cache": False}), backend=DailyCappedBackend())
    import pytest

    from forgeai.llm import BudgetExceeded

    llm.ledger.started -= 10 * 3600  # the server has been up for ten hours
    llm.complete("s", "p", stage="chat", role="agent", enforce_budget=False)  # chat traffic meanwhile
    with pytest.raises(BudgetExceeded):  # the bug: a build on the shared client fails at once
        llm.complete("s", "p", stage="agent.test", role="agent")
    run = llm.fresh_run()
    assert run.ledger.elapsed < 5 and run.ledger.total_tokens == 0
    run.ledger.check()  # does not raise
    assert run._exhausted is llm._exhausted and run._exhausted  # quota knowledge is shared
    run.complete("s", "p3", stage="agent.test", role="agent")
    assert [m for m, _ in run.backend.calls].count("openai/gpt-oss-20b") == 1  # capped model still skipped
