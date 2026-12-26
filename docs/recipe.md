# 复现与权重说明

[训练日记](diary.md) · [模型与校验清单](https://github.com/leavesvv-source/Road-To-RL/releases/tag/v3d-40m)

## 运行

训练环境为 Linux x86-64、CPython 3.14、NumPy 2.4.2、PyTorch 2.10.0、Jackdaw 1.3.0、GCC 15。需要 AVX2、C++20 和足够的共享内存。主训练用 2 张 A100 80 GB，16 核 CPU。下列命令从仓库根目录执行。私有仓库下载需先用有权限的 GitHub CLI 账号登录。

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash tools/build.sh
bash tools/weights.sh
bash tools/eval.sh weights/v3d-40m-avg.pt results/smoke 2 cpu
WORKERS=3 ENVS=20 bash tools/eval.sh weights/v3d-40m-avg.pt results/gate2 5000 cuda:0
```

每次使用新的结果目录。查看其中的 `summary.json` 和 `games.json`。小样本只检查可运行性。发行前在训练机的隔离副本里重新编译，三个模型各用 CPU 验证两局。CPU 回归可运行 `bash stage3/runenv.sh python -m stage8_v24.test_v24_train`。GCC 15 编译 score_lift.cpp 时可能提示 A/B 数组未初始化，代码在使用前按有效块数填充。分发的模型检查特征源码指纹，更改代码或换行后可能拒绝加载。仅加载校验通过且可信的 PyTorch 文件。

| 文件 | 用途 | S8GATE2 |
|---|---|---:|
| v3-bc.pt | 宽模型行为克隆，保留策略和特征元数据 | 77.26% |
| v3d-40m-single.pt | 单一策略和价值网络，可初始化下一轮训练 | 84.16% |
| v3d-40m-avg.pt | 推荐评测，50 份策略参数算术平均 | 84.46% |

## 训练

```bash
# 可选。自备有权使用的示范文件，会生成大量训练分片
bash tools/imitate.sh data/tapes-zenith-3.jsonl.gz results/imitation
# 从已发布的平均策略和单点 Critic 新开一轮双卡训练
RUN=results/finetune STEPS=10000000 bash tools/train.sh
# 训练完成后平均当前窗口内 0.2M 至 10M 的策略
python -m stage8_v24.average --run results/finetune --first 1 --last 10000000 --out results/avg-10m.pt
```

模仿脚本用 `--arch 256 5` 初始化新策略，禁用对起点模型的 KL 锚定。传入的单点文件仅为训练输出附带 Critic 权重和配置。原始实验附带的是当时已有的旧版 Critic。若想从模仿基线开始，可在训练命令前加 `ACTOR=weights/v3-bc.pt`，同时指定合适的 `CRITIC`。默认微调配方使用 40M 单点的 Critic，不能从头逐位重现历史训练。历史各阶段入口在对应的 stage 目录，一些早期实验依赖当时的本地数据和检查点。

`RUN` 已有训练存档时启动器会自动恢复。切换起点或做对照时请换新目录。发行包不含优化器、随机数流、环境快照、原始录像或封存评测数据。严格 FP32 下并行 GPU 的微小数值差异也可能改变后续采样。

## 如何看成绩

蓝色牌组 `b_blue`，金注 `stake=8`。过第 8 底注 Boss 后，需进入 `round_eval`、底注至少为 9 且胜利标记为真。`game_over` 记负。策略依据公开局面选择合法动作。启用贪心与 `polish` 排序，逐局重放核对终态。各组用同一批 S8GATE2 开局，比较时按开局配对。开发集已反复使用，不能据此断言超过 Arena 榜首。84.46% 的单组 Wilson 95% 区间为 83.43% 至 85.44%，没有包含训练随机性的影响。

[评测表](../benchmarks/gate2.csv) 中带 `+polish` 的行启用排序。[训练表](../benchmarks/updates.csv) 中 `shop_steps` 是各轮单独累计的商店进度，`total_decisions` 还含战斗等决策。表中空白表示该版本没有记录这一字段。`roll_s` 和 `upd_s` 单位为秒，`dec_sps` 是每秒决策数。下一版保留旧标签，新增权重、校验清单和同口径结果。

## 来源和许可

- [Jackdaw 1.3.0](https://github.com/TylerFlar/jackdaw-balatro/releases/tag/v1.3.0) 提供模拟、合法动作和回放。感谢 TylerFlar 和贡献者。
- [Jackdaw Arena 存档](https://github.com/TylerFlar/jackdaw-arena-archive) 与 [Zenith-3 对局来源](https://github.com/TylerFlar/jackdaw-arena-archive/releases/tag/data)。我们用公开对局学习动作。没有使用 Zenith-3 的模型参数，仓库也不打包录像。
- [PPO](https://arxiv.org/abs/1707.06347) 和[模型权重平均](https://arxiv.org/abs/1803.05407) 是训练方法的背景资料。本项目用固定商店步数窗口平均。
- [AlphaDefect](https://arxiv.org/abs/2611.31076)、[SpireNet](https://arxiv.org/abs/2612.14299) 和 [Failure-Driven Restarts](https://arxiv.org/abs/2611.12088) 启发了分阶段估值、完整开局复核和失败重试实验。另参阅 [Balatro Solver](https://github.com/JayJiangEcon/balatro-solver) 的选择性搜索思路。
- [MIT](../LICENSE) 适用于本项目自有代码和自训权重。第三方作品、游戏、标识、示范录像和依赖各自保留原有权利。项目与 LocalThunk、Playstack、Jackdaw Arena 和 Zenith-3 无隶属关系。
