# 复现与权重说明

[训练日记](diary.md) · [模型与视频下载](https://github.com/leavesvv-source/Road-To-RL/releases/tag/v3d-100m)

## 运行

训练环境为 Linux x86-64、CPython 3.14、NumPy 2.4.2、PyTorch 2.10.0、Jackdaw 1.3.0、GCC 15。需要 AVX2、C++20 和足够的共享内存。主训练用 2 张 A100 80 GB，16 核 CPU。下列命令从仓库根目录执行（仓库已公开，直接下载即可）：

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash tools/build.sh
bash tools/weights.sh
bash tools/eval.sh weights/v3d-100m-avg.pt results/smoke 2 cpu
WORKERS=3 ENVS=20 bash tools/eval.sh weights/v3d-100m-avg.pt results/gate2 5000 cuda:0
```

每次使用新的结果目录，查看其中的 `summary.json` 和 `games.json`。小样本只检查可运行性。GCC 15 编译 `score_lift.cpp` 时可能提示 A/B 数组未初始化，代码在使用前按有效块数填充。分发的模型会校验特征源码指纹，改代码或换行后可能拒绝加载。仅加载校验通过且可信的 PyTorch 文件。

| 文件 | 类型 | S8GATE2 | 用途 |
|---|---|---:|---|
| `v3d-100m-avg.pt` | 平均权重 | 85.96%（4,298 / 5,000） | 90.2M 至 100M 的 50 份策略参数平均 |
| `v3d-100m-single.pt` | 单独权重 | 86.52%（4,326 / 5,000） | 第 100M 步单个策略和 Critic，可接着训练 |

这次单独权重在那 5,000 局上分数更高（高 0.56 个百分点，仍在统计误差范围内），不过一路练下来平均权重通常成绩更稳、更好，两个权重都放在 [v3d-100m](https://github.com/leavesvv-source/Road-To-RL/releases/tag/v3d-100m) 里了。早期的 `v3-bc.pt` 和 `v3d-40m-*.pt` 已从 Releases 移除，历史指标仍保留在 [gate2.csv](../benchmarks/gate2.csv) 中。

## 训练

```bash
# 可选。自备有权使用的示范文件，会生成大量训练分片
bash tools/imitate.sh data/tapes-zenith-3.jsonl.gz results/imitation
# 从已发布的平均策略和单独权重 Critic 新开一轮双卡训练
RUN=results/finetune STEPS=10000000 bash tools/train.sh
# 训练完成后平均当前窗口内 0.2M 至 10M 的策略
python -m stage8_v24.average --run results/finetune --first 1 --last 10000000 --out results/avg-10m.pt
```

模仿脚本用 `--arch 256 5` 初始化新策略，禁用对起点模型的 KL 锚定；传入的 `v3d-100m-single.pt` 在这里仅用来附带 Critic 权重和配置。默认微调配方使用 100M 单独权重的 Critic，不包含优化器、随机数流、环境快照或原始录像，所以不能从头逐位复现历史训练。

`RUN` 已有训练存档时启动器会自动恢复，切换起点或做对照时请换新目录。严格 FP32 下并行 GPU 的微小数值差异也可能改变后续采样。

## 怎么看成绩

蓝色牌组 `b_blue`，金注 `stake=8`。过第 8 底注 Boss 后，需进入 `round_eval`、底注至少为 9 且胜利标记为真；`game_over` 记负。策略只看公开局面，启用贪心与 `polish` 排序，逐局回放核对终态。各组用同一批 S8GATE2 开局（5,000 局），按开局配对对比。

- `v3d-100m-single.pt`（86.52%）单组 Wilson 95% 区间：`85.55%` 至 `87.44%`
- `v3d-100m-avg.pt`（85.96%）单组 Wilson 95% 区间：`84.97%` 至 `86.90%`

由于 S8GATE2 在调参过程中反复使用，这些区间不包含训练随机性和开发集选择偏差。另外我们在 Arena 关停（2026-12-13）前存档上查到 `blue-8` 历史第一是 Zenith-3（500 个保密种子，84.20%，95% 区间 `80.74%`–`87.13%`），但两边种子不同、样本量和区间也有重叠，所以不能说成同场稳赢。

[评测表](../benchmarks/gate2.csv) 中带 `+polish` 的行启用排序。[训练表](../benchmarks/updates.csv) 中 `shop_steps` 是各轮单独累计的商店进度，`total_decisions` 还含战斗等决策。`roll_s` 和 `upd_s` 单位为秒，`dec_sps` 是每秒决策数。

## 来源和许可

- [Jackdaw 1.3.0](https://github.com/TylerFlar/jackdaw-balatro/releases/tag/v1.3.0) 提供模拟、合法动作和回放。感谢 TylerFlar 和贡献者。
- [Jackdaw Arena 存档](https://github.com/TylerFlar/jackdaw-arena-archive) 与 [Zenith-3 对局来源](https://github.com/TylerFlar/jackdaw-arena-archive/releases/tag/data)。我们用公开对局学习动作，没有使用 Zenith-3 的模型参数，仓库也不打包录像。
- [PPO](https://arxiv.org/abs/1707.06347) 和[模型权重平均](https://arxiv.org/abs/1803.05407) 是训练方法的背景资料。本项目用固定商店步数窗口平均。
- [AlphaDefect](https://arxiv.org/abs/2611.31076)、[SpireNet](https://arxiv.org/abs/2612.14299) 和 [Failure-Driven Restarts](https://arxiv.org/abs/2611.12088) 启发了分阶段估值、完整开局复核和失败重试实验。另参阅 [Balatro Solver](https://github.com/JayJiangEcon/balatro-solver) 的选择性搜索思路。
- [MIT](../LICENSE) 适用于本项目自有代码和自训权重。第三方作品、游戏、标识、示范录像和依赖各自保留原有权利。项目与 LocalThunk、Playstack、Jackdaw Arena 和 Zenith-3 无隶属关系。
