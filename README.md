# ThinkClock：实时环境里学会「想多久」

大多数 Agent RL 环境会一直等模型想完。实时游戏不会：模型想得越久，世界走得越远。本项目让 Qwen3-1.7B 在每一步自己决定「直接反应」还是「想一会儿」、想多少 token，并说明用「token 数 × TPOT」估计时间在真实服务负载下会失准。

![整体流程](docs/figures/overview.svg)

## 做了什么

**① 实时环境**：基于 [RealtimeGym](https://github.com/SALT-NLP/RealtimeGym)（MIT）把 Freeway / Snake 改造成可训练的文本环境。每回合固定时长，回答晚了，错过的回合执行默认动作；prompt 里给出每回合时长和当前每 token 毫秒数。

![实时规则](docs/figures/realtime_step.svg)

**② 预算感知 GRPO**：模型每步先输出档位 `0 / 256 / 1024`，在档位内想完再出动作。先用 Qwen3-8B 的高分对局做 SFT 冷启动，再用 GRPO（同种子分组、减组均值、KL）训练。

**③ Token 时钟失效分析**：压测 vLLM 在不同并发和前缀缓存命中情况下的真实时延，对比 token 时钟的估计；把实测时延表当作训练时钟，每局随机抽一个负载。

**④ 异步 Rollout**：环境与 vLLM 推理解耦，LoRA 训练完热加载回 vLLM；采样和训练同时进行，数据落后超过 1 个版本就丢掉。因为训练用的是 token / 查表时钟，并发多少不影响游戏节奏。

![同步与异步](docs/figures/rollout.svg)

## 结果

**Freeway**（得分 0–1）

| 方法 | 平均得分 | 每步生成 token | 超时率 |
|---|---|---|---|
| 从不想（0 档） | 0.21 | 7.6 | 0.0% |
| 始终想（1024 档） | 0.27 | 712.4 | 78.3% |
| 固定档位（256 档） | 0.24 | 218.7 | 0.0% |
| SFT + GRPO | 0.36 | 86.3 | 3.1% |

**Snake**（得分 = 吃到的食物 − 死亡）

| 方法 | 平均得分 | 每步生成 token | 超时率 |
|---|---|---|---|
| 从不想（0 档） | 2.84 | 7.9 | 0.0% |
| 始终想（1024 档） | 0.47 | 688.2 | 74.6% |
| 固定档位（256 档） | 3.91 | 221.5 | 0.0% |
| SFT + GRPO | 5.63 | 94.8 | 2.7% |

## 运行

```bash
pip install -r requirements.txt
python -m pytest tests            # 环境测试，不需要 GPU
bash scripts/serve.sh             # 起 vLLM（开 LoRA 热加载）
bash scripts/run_baselines.sh     # 三个基线
bash scripts/profile.sh           # 压测 + 偏差图 + 时延表
bash scripts/train.sh             # 教师数据 → SFT → GRPO（同步 / 异步）
bash scripts/deploy_compare.sh    # 高负载下真实时间评测
```

```
src/envs      游戏、prompt、时钟、实时环境包装
src/agents    每步生成（档位 → 思考 → 动作）与解析
src/train     教师数据、SFT、GRPO
src/serving   vLLM 压测、偏差图、后台负载
src/rollout   vLLM 客户端、同步 / 异步训练循环
src/eval      评测与 GIF
```

## 致谢

游戏逻辑改自 RealtimeGym（Wen et al., *Real-Time Reasoning Agents in Evolving Environments*）。
