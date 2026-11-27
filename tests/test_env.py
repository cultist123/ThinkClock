"""测试：超时会执行默认动作；同种子同动作结果一致；解析。

python -m pytest tests
"""
from src.agents.parse import parse_action, parse_budget, force_suffix
from src.envs.clocks import TokenClock
from src.envs.freeway import Freeway
from src.envs.realtime_env import RealtimeEnv
from src.envs.snake import Snake


def test_timeout_plays_default():
    env = RealtimeEnv("freeway", TokenClock(10.0), step_ms=1000)
    env.reset(0)
    info = env.step("S", n_tokens=250, n_calls=1, wall_ms=0)  # 2500 ms -> 错过 2 回合
    assert info["missed"] == 2
    assert env.executed == ["U", "U", "S"]


def test_no_timeout():
    env = RealtimeEnv("snake", TokenClock(10.0), step_ms=1000)
    env.reset(0)
    info = env.step("U", n_tokens=50, n_calls=1, wall_ms=0)
    assert info["missed"] == 0 and env.executed == ["U"]


def test_deterministic():
    for G, seed in [(Freeway, 3), (Snake, 1003)]:
        a, b = G(seed), G(seed)
        for act in "UUSDUULRUU":
            if a.terminal:
                break
            a.step(act)
            b.step(act)
        assert a.state() == b.state() and a.score() == b.score()


def test_prompt_has_time():
    env = RealtimeEnv("snake", TokenClock(12.0), step_ms=4000)
    p = env.reset(0)
    assert "4000 ms" in p and "12 ms" in p and "<budget>" in p


def test_parse():
    assert parse_budget("<budget>300</budget>") == 256
    assert parse_budget("garbage") == 0
    assert parse_action("<think>x</think><action> u</action>", "UDS") == "U"
    assert parse_action("<action>Q</action>", "UDS") == ""
    assert force_suffix("<budget>256</budget><think>abc") == "</think><action>"
