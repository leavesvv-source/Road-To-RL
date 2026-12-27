# Road To RL · 小丑牌蓝色牌组强化学习训练日记

![小丑牌与等高线](docs/cover.jpg)

## 游戏内助手 · Advisor 0.4.2

[**Windows x64 下载**](https://github.com/leavesvv-source/Road-To-RL/releases/download/advisor-v0.4.2/RoadAdvisor-Windows-x64-0.4.2.zip) · [**Mac Apple 芯片下载**](https://github.com/leavesvv-source/Road-To-RL/releases/download/advisor-v0.4.2/RoadAdvisor-Mac-arm64-0.4.2.zip) · [安装指南与源码](advisor/) · [发布说明](https://github.com/leavesvv-source/Road-To-RL/releases/tag/advisor-v0.4.2)

在 Steam 版《小丑牌》里查看模型推荐的下一步和预估通关率。两个离线包均内置 100M 单权重和平均权重，默认使用单权重。退出游戏，解压后先运行 Check，再运行 Start。F9 单步，F10 托管，Esc 停止。

0.4.2 支持在标记、轮盘、房子、鱼和琥珀橡果等 Boss 下继续给出建议，并修复了 Windows 启动器在 Steam 接续前过早关闭助手的问题。Windows 进程接续已用 Wine 模拟验证，仍待正版 Steam 真机复验。

## 蓝色牌组金注 · 100M 模型

在 Jackdaw 1.3.0 上玩《小丑牌》蓝色牌组金注。从模仿学习起步，一路用 PPO 练到 V3d **100M 商店步**（算上出牌弃牌等总决策超过 2.1 亿次，V3d 这一轮打了 66.9 万局全新种子）。

当前模型 **[v3d-100m](https://github.com/leavesvv-source/Road-To-RL/releases/tag/v3d-100m)** 放了两个权重和 48 秒宣传片（[Opus 版](https://github.com/leavesvv-source/Road-To-RL/releases/download/v3d-100m/Road-To-RL-Opus.mp4)）。在 5,000 局固定开发开局（S8GATE2）上：

| 文件 | 类型 | 通关 | 说明 |
|---|---|---:|---|
| `v3d-100m-avg.pt` | **平均权重** | 4,298 / 5,000（**85.96%**） | 90.2M–100M 共 50 份权重平均 |
| `v3d-100m-single.pt` | **单独权重** | 4,326 / 5,000（**86.52%**） | 第 100M 步单个权重，含 Critic，可接着练 |

> 这次**单独权重**在那 5,000 局上分数更高（高 0.56 个百分点，还在误差范围内），不过一路练下来**平均权重**通常成绩更稳、更好，两个都放这儿了。

[**读训练日记**](docs/diary.md) · [模型与视频下载](https://github.com/leavesvv-source/Road-To-RL/releases/tag/v3d-100m) · [评测记录](benchmarks/gate2.csv) · [训练曲线数据](benchmarks/updates.csv)

![V3d 单独权重与 10M 平均权重胜率](docs/curve.svg)

## 下载与评测

Linux x86-64、Python 3.14、g++ 与已激活的虚拟环境下运行：

```bash
python -m pip install -r requirements.txt
bash tools/build.sh
bash tools/weights.sh
bash tools/eval.sh weights/v3d-100m-avg.pt results/smoke 2 cpu
```

也可以直接去 [v3d-100m Release 页面](https://github.com/leavesvv-source/Road-To-RL/releases/tag/v3d-100m) 手动下载 `.pt` 文件和视频，或者用 `gh` 下载并校验：

```bash
mkdir -p weights
gh release download v3d-100m --repo leavesvv-source/Road-To-RL --dir weights --pattern '*.pt'
(cd weights && sha256sum -c ../benchmarks/SHA256SUMS)
```

## 说明

- 代码和自训权重按 [MIT](LICENSE) 授权。模拟器来自 [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro)，示范录像来自 [Jackdaw Arena 存档里的 Zenith-3 公开对局](https://github.com/TylerFlar/jackdaw-arena-archive/releases/tag/data)。仓库不分发游戏资产、录像或对方的模型。
- [训练日记](docs/diary.md) 记录了从 1,000 局赢 1 局到 100M 的过程。
- [复现说明和来源](docs/recipe.md) 包含训练命令、评测口径和参考资料。
- [历史训练指标](benchmarks/updates.csv) 收录六条主训练轨迹的 6,281 次更新。V3d 截止第 1,728 轮，100,030,440 个商店步，212,336,640 次总决策，668,808 局。之前的 40M / BC 旧权重已按需要从 Releases 移除。
