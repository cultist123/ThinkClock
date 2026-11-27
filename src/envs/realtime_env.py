"""实时环境包装：reset() / step(action, n_tokens, n_calls, wall_ms)。

每回合 step_ms 毫秒。回答花了 latency 毫秒，就错过 latency // step_ms 个回合，
错过的回合执行默认动作，然后才执行模型的动作。
"""
from .freeway import Freeway, DEFAULT_ACTION as FREEWAY_DEFAULT
from .snake import Snake, DEFAULT_ACTION as SNAKE_DEFAULT
from .prompts import build_prompt


class RealtimeEnv:
    def __init__(self, game, clock, step_ms=4000):
        self.name = game
        self.clock = clock
        self.step_ms = step_ms
        self.default = FREEWAY_DEFAULT if game == "freeway" else SNAKE_DEFAULT

    def reset(self, seed):
        self.game = Freeway(seed) if self.name == "freeway" else Snake(1000 + seed)
        self.clock.new_episode()
        self.executed = []  # 每个回合实际执行的动作，用来回放
        return self.prompt()

    def prompt(self):
        return build_prompt(self.name, self.game.state(), self.step_ms,
                            self.clock.ms_per_token(), self.default)

    def done(self):
        return self.game.terminal

    def step(self, action, n_tokens, n_calls, wall_ms):
        latency = self.clock.latency(n_tokens, n_calls, wall_ms)
        missed = int(latency // self.step_ms)
        for _ in range(missed):
            if self.game.terminal:
                break
            self.game.step(self.default)
            self.executed.append(self.default)
        if not self.game.terminal:
            self.game.step(action)
            self.executed.append(action)
        return {"latency_ms": latency, "missed": missed}

    def score(self):
        return self.game.score()
