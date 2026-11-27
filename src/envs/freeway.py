"""Freeway 游戏逻辑。

拷自 RealtimeGym（https://github.com/SALT-NLP/RealtimeGym，MIT，见 LICENSE_RealtimeGym），
去掉了渲染和日志，游戏规则没改。

玩家从 y=0 出发，要走到 y=9，中间 8 条车道有车。撞车回到起点。
分数 = 100 - 用掉的回合数，100 回合没到终点得 0。
"""
import numpy as np

ACTIONS = "UDS"
DEFAULT_ACTION = "U"


class Freeway:
    def __init__(self, seed):
        self.seed = seed
        self.random = np.random.RandomState(seed)
        self.reset()

    def reset(self):
        self.chosen_freeways = self.random.choice(range(0, 8), 8, replace=False)
        self.chosen = [i in self.chosen_freeways for i in range(8)]
        self._randomize_cars()
        self.pos = 9  # 内部坐标：9 是起点，0 是终点
        self.reward = 100
        self.game_turn = 0
        self.terminal = False

    def _randomize_cars(self):
        directions = np.sign(self.random.rand(8) - 0.5).astype(int)
        self.cars = []  # car: [x, y, timer, speed, length]
        batch = self.random.randint(0, 2, 8)
        cur_cars = []
        for i in range(8):
            if batch[i] == 1 and i != 0:  # 和上一条车道用一样的车
                for j in range(len(cur_cars)):
                    cur_cars[j][1] = i + 1
                self.cars.extend([list(c) for c in cur_cars])
                continue
            cur_cars = []
            rnd = self.random.randint(0, 3)
            pos = 0 if directions[i] == 1 else 8
            if rnd == 0:  # 长车、快
                speed = self.random.randint(2, 5)
                cur_cars = [[pos, i + 1, 0, 1.0 / speed * directions[i], speed]]
            elif rnd == 1:  # 车队
                num = self.random.randint(2, 4)
                speed = self.random.randint(1, 4)
                for j in range(num):
                    cur_cars.append([pos, i + 1, abs(speed) - 1, speed, 1])
                    pos += 9 // num if directions[i] == 1 else -(9 // num)
                    pos = (pos + 9) % 9
            else:  # 单辆车
                speed = self.random.randint(1, 5)
                cur_cars = [[pos, i + 1, abs(speed) - 1, speed, 1]]
            self.cars.extend([list(c) for c in cur_cars])
        for i in range(len(self.cars)):
            if not self.chosen[self.cars[i][1] - 1]:
                self.cars[i] = [None, self.cars[i][1], None, None, None]

    def step(self, a):
        hit = False
        self.reward -= 1
        self.game_turn += 1
        if a == "U":
            self.pos = max(0, self.pos - 1)
        elif a == "D":
            self.pos = min(9, self.pos + 1)

        if self.pos == 0:  # 到终点
            self.terminal = True
            return

        for car in self.cars:
            if car[3] is None:
                continue
            dir = -1 if car[3] > 0 else 1
            if car[0] < 0:
                car[0] = 8
            elif car[0] > 8:
                car[0] = 0
            else:
                if abs(car[3]) >= 1:
                    car[2] -= 1
                    if car[2] == -1:
                        car[2] += abs(car[3])
                        car[0] += 1 if car[3] > 0 else -1
                else:
                    car[0] += int(1 / car[3])
            for offset in range(car[4]):  # 撞车检测：玩家固定在 x=4
                if car[0] + offset * dir == 4 and self.pos == car[1]:
                    self.pos = 9
                    hit = True
        self.terminal = self.game_turn >= 100
        if not self.terminal and hit:  # 撞车：车道重置，分数和回合数保留
            R, G = self.reward, self.game_turn
            self.random = np.random.RandomState(self.seed)
            self.reset()
            self.reward, self.game_turn = R, G

    def score(self):
        """归一化到 [0, 1]：没到终点得 0。"""
        return self.reward / 100 if self.pos == 0 else 0.0

    def state(self):
        car_states = []
        for car in self.cars:
            if car[3] is None:
                car_states.append((9 - car[1], None, None, None, None))
                continue
            dir = "left" if car[3] < 0 else "right"
            speed = int(12 / abs(car[3]))
            pos = 12 * (car[0] - 4)
            if abs(car[3]) >= 1:
                if dir == "left":
                    pos -= (abs(car[3]) - car[2] - 1) * speed
                else:
                    pos += (abs(car[3]) - car[2] - 1) * speed
            car_states.append((9 - car[1], pos, dir, speed, car[4] * 12 - 1))
        car_states.sort(key=lambda x: x[0])
        return {"player": 9 - self.pos, "cars": car_states, "turn": self.game_turn}

    def grid(self):
        """字符画，给 GIF 用。"""
        rows = []
        for i in range(10):
            row = ""
            for j in range(9):
                c = "."
                for car in self.cars:
                    if car[3] is not None and car[1] == i and car[0] == j:
                        c = ">" if car[3] > 0 else "<"
                if j == 4 and self.pos == i:
                    c = "P"
                row += c + " "
            rows.append(row)
        return "\n".join(rows)
