"""Snake 游戏逻辑。

拷自 RealtimeGym（https://github.com/SALT-NLP/RealtimeGym，MIT，见 LICENSE_RealtimeGym），
去掉了渲染和日志，游戏规则没改（只把「边遍历边删食物」改成遍历副本）。

8x8 棋盘（边框是墙），食物 10 回合后消失，每 3 回合刷一个。
分数 = 吃到的食物数 - 死亡（-1）。最多 100 回合。
seed // 1000 = 内部障碍物个数。
"""
import numpy as np

ACTIONS = "LRUD"
DEFAULT_ACTION = "S"  # 不是合法方向，环境会沿原方向继续走


class Snake:
    def __init__(self, seed):
        self.seed = seed
        self.reset()

    def reset(self):
        self.B = 8
        self.random = np.random.RandomState(self.seed % 1000)
        self.coords = [(x, y) for x in range(1, self.B - 1) for y in range(1, self.B - 1)]
        self.snake = [(self.B // 2 - 1, self.B // 2 - 1)]  # 尾在前，头在最后
        self.obstacle = []
        n = self.seed // 1000
        while len(self.obstacle) < n:
            x, y = self.random.randint(1, self.B - 1), self.random.randint(1, self.B - 1)
            if (x, y) not in self.snake and (x, y) not in self.obstacle:
                self.coords.remove((x, y))
                self.obstacle.append((x, y))
        self.coords.remove(self.snake[0])
        self.random.shuffle(self.coords)
        self.random.shuffle(self.coords)
        self.food = []
        self.food_attr = [[0] * self.B for _ in range(self.B)]  # (剩余寿命, 价值)
        self.dir = "L"
        self.game_turn = 0
        self.reward = 0
        self.terminal = False
        self.idx = 0
        for _ in range(3):
            self.spawn_food()

    def spawn_food(self):
        x, y = self.coords[self.idx]
        self.idx = (self.idx + 1) % len(self.coords)
        self.food.append((x, y))
        self.food_attr[x][y] = (10, 1)

    def step(self, a):
        self.game_turn += 1
        reverse = {"L": "R", "R": "L", "U": "D", "D": "U"}
        if a in reverse and reverse[a] != self.dir:  # 不能直接掉头；非法动作沿原方向
            self.dir = a
        hx, hy = self.snake[-1]
        dx, dy = {"L": (-1, 0), "R": (1, 0), "U": (0, 1), "D": (0, -1)}[self.dir]
        head = (hx + dx, hy + dy)
        x, y = head
        # 死亡：撞身体 / 障碍 / 墙；或吃到正好在尾巴上的食物（头和新长出的尾巴相撞）
        if (head in self.snake[1:] or head in self.obstacle
                or x in (0, self.B - 1) or y in (0, self.B - 1)
                or (head == self.snake[0] and head in self.food and self.food_attr[x][y][1] > 0)):
            self.reward -= 1
            self.terminal = True
            return
        self.snake.append(head)
        if head in self.food:
            self.reward += self.food_attr[x][y][1]
            self.food.remove(head)
            self.food_attr[x][y] = 0
        else:
            self.snake.pop(0)
        for fx, fy in list(self.food):
            life, value = self.food_attr[fx][fy]
            self.food_attr[fx][fy] = (life - 1, value)
            if life <= 1:
                self.food.remove((fx, fy))
                self.food_attr[fx][fy] = 0
        if self.game_turn % 3 == 1:
            self.spawn_food()
        self.terminal = self.game_turn >= 100

    def score(self):
        return float(self.reward)

    def state(self):
        foods = [(x, y) + tuple(self.food_attr[x][y]) for x, y in self.food]
        return {"dir": self.dir, "obstacles": self.obstacle, "foods": foods,
                "snake": self.snake[::-1], "size": self.B, "turn": self.game_turn}

    def grid(self):
        rows = []
        for i in range(self.B):
            y = self.B - 1 - i
            row = ""
            for x in range(self.B):
                c = "."
                if x in (0, self.B - 1) or y in (0, self.B - 1) or (x, y) in self.obstacle:
                    c = "#"
                if (x, y) in self.food:
                    c = "+"
                if (x, y) in self.snake:
                    c = "H" if (x, y) == self.snake[-1] else "o"
                row += c + " "
            rows.append(row)
        return "\n".join(rows)
