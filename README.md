# Road To RL · 小丑牌蓝色牌组强化学习训练日记

![小丑牌与等高线](docs/cover.jpg)

在 Jackdaw 1.3.0 上玩《小丑牌》蓝色牌组金注。从模仿学习出发，用 PPO 学习整局决策。当前发布版本 **V3d 40M 平均权重** 在 5,000 个固定开发开局上通关 **4,223 局（84.46%）**，未使用封存测试集。

[模型下载](https://github.com/leavesvv-source/Road-To-RL/releases/tag/v3d-40m) · [评测记录](benchmarks/gate2.csv) · [训练曲线数据](benchmarks/updates.csv)

![V3d 单模型与区间平均胜率](docs/curve.svg)

Linux x86-64、Python 3.14、g++ 与已激活的虚拟环境下运行

```bash
python -m pip install -r requirements.txt
bash tools/build.sh
mkdir -p weights
gh release download v3d-40m --repo leavesvv-source/Road-To-RL --dir weights --pattern '*.pt'
(cd weights && sha256sum -c ../benchmarks/SHA256SUMS)
bash tools/eval.sh weights/v3d-40m-avg.pt results/smoke 2 cpu
```

代码和自训权重按 [MIT](LICENSE) 授权。模拟器来自 [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro)，示范来自 [Jackdaw Arena 的 Zenith-3 公开对局](https://github.com/TylerFlar/jackdaw-arena-archive/releases/tag/data)。仓库不分发第三方录像、游戏资产或对方的模型。
