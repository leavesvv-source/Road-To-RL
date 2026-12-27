# 0.4.2 界面与协议（开发文档，不随包发布）

本文描述 0.4.2 的界面和进程通信。

## 数据流

`public.lua` + `main.lua`（Lovely 拼接）→ `road-advisor.json` → `bridge.py` → 本机进程 `policy.py` → `road-advice.txt` → 游戏内面板。

通信文件都在游戏存档目录 `%APPDATA%\Balatro` 或 `~/Library/Application Support/Balatro`。面板偏好在 `road-hud.txt`，不含托管状态。权重选择在 `road-model.txt`。

## 快照 `road-advisor.json`

- 单行 JSON 以 LF 结尾，桥接程序也接受末尾 CRLF，约每 1.5 秒重写一次。不能可靠导出时写空行，使旧建议作废。
- 顶层 `deck` 和 `state`，`state.version = 2`。`state.phase` 为 `selecting_hand`、`shop`、`blind_select`、`round_eval`、`pack_opening`。
- 字段清单以 `schema.py` 为准，`test_bridge.py` 会核对 Lua 与 Python 两份清单。清单外的字段会使整个快照被拒发。
- `deck` 是牌组构成，按文本排序以去掉牌库顺序。`remaining` 沿用游戏牌库界面的规则，翻面后离开的牌仍算未出现。
- 石牌只给花色，不给点数。Ancient Joker、Castle、The Idol、Mail-In Rebate 点名的牌只在该小丑牌可见时导出。
- 牌背朝上的手牌和小丑牌只导出 `face_down=true`、`forced` 和 `sellable`，不传牌面、花色、点数或小丑牌身份。
- 牌正在出售、溶解或翻转，以及游戏加锁时不导出。

## 推理进程

`start.py` 启动 `bridge.py` 和游戏，`bridge.py` 启动 `policy.py ENGINE MODELS`。三者都由包内 Python 运行。

- `start.py` 握着 `bridge.py` 的标准输入，自己结束时 `bridge.py` 随之结束。`policy.py` 同理。
- 每个问题一行：`{"model":"single|average","table":快照}`。每个回答一行 JSON，带 `model`。
- 首行是 `{"ready":"road-advisor/0.4","models":[...]}`。`policy.py` 用审计钩子拒绝一切网络连接。
- 两套策略权重和一个胜率网络同时在内存里，切换不需要重新加载。每个模型文件按 `manifest.json` 核对 SHA-256，`engine/` 的 11 个文件按权重里的指纹核对。
- 环境变量在 `bridge.environment()`，与评测一致：哈希种子 17，单线程，用户自己的 PYTHON*、DYLD_* 不会传入。

## 权重选择 `road-model.txt`

内容是 `single` 或 `average` 加换行。没有文件等于 `single`。游戏里的 F7、面板按钮和 `Switch-Model-*` 都写它，插件与 `bridge.py` 各自读取。

切换时插件立即清除建议和待执行动作，并关闭托管。建议里的 `model=` 与当前选择不同则视为过期。同一局面已执行过动作时，换权重也不会再执行一次。

## 建议 `road-advice.txt`

```
第 1 行  快照原文，逐字节相同
第 2 行  Action ids jokers
第 3 行  预估通关率，0 到 1 的小数或 NA
其后     可选 key=value：curve= 八个小数，hand= 手牌新顺序，basis= none|raw|sim|outside，model= single|average
```

LF 换行，末尾有换行，不接受 CR。`ids` 从 1 开始，无则 `0`。`jokers` 是小丑牌新顺序，无则为空但保留前面的空格。文件超过 5 秒没有更新视为断线。0.2 的两行格式仍可读取，此时通关率显示 `--`。未知的 key 会忽略。

| Action | 阶段 | ids | 按下的游戏按钮 |
| --- | --- | --- | --- |
| PlayHand, Discard | selecting_hand | 手牌 1–5 张，出牌按计分顺序 | 出牌、弃牌 |
| BuyCard, BuyVoucher, OpenBooster | shop | 商品位置 | 商品自己的购买、兑换、打开 |
| BuyAndUse | shop | 商品位置 | 买来就用 |
| RerollShop, NextRound | shop | 0 | 刷新、下一回合 |
| SelectBlind, SkipBlind, RerollBoss | blind_select | 0 | 选择、跳过、重掷 Boss |
| CashOut | round_eval | 0 | 提现 |
| PickPackCard, SkipPack | pack_opening | 牌的位置，再接目标手牌 | 使用或选择、跳过 |
| UseConsumable | 任意 | 消耗牌位置，再接目标手牌 | 使用 |
| SellJoker, SellConsumable | 任意 | 牌的位置 | 出售 |
| Skip | 任意 | 0 | 不操作，托管停止 |

`Skip` 表示没有可用建议。

## 执行规则

1. 开始和按下前各重新生成一次快照，与建议逐字节比较。
2. 需要改变牌序时，先排序并结束这一步，等新快照的新建议。连续排序两次后仍要排序则停下请人处理。排序直接改变 `cards` 的先后，再调用游戏自己的 `set_ranks` 和 `align_cards`。这是唯一不经过按钮的操作。
3. 选牌后要求选中集合与建议完全一致，Boss 强制选中的牌也计入。
4. 先调用游戏的可用性检查，按钮不可用、不可见或被遮挡时不按。
5. 每个快照最多执行一次。8 秒后局面没有变化则停止，不重试。

## 停止与等待

立即停止：暂停、菜单、切换权重、拖牌、挑战局、底注 8 以后、对局结束、断线、格式错误、`Skip`、钱或空位不够、永恒牌、任何 Lua 异常。

发牌、计分、开店、开包和翻面动画期间等待局面稳定。稳定的牌背可以按位置选中、出牌、弃牌和排序，小丑牌按游戏规则出售。

新开局：对局对象更换或回合数变小。底注单独变小不算，因为 Hieroglyph 优惠券会让底注减 1。

## 胜率显示

- 大字是 `win`，变化时 0.4 秒滚动，并短暂显示与上一步的差。
- 高于 99% 显示 `>99%`，低于 1% 显示 `<1%`。未赢的局不显示为必胜。
- 路面高度来自 `curve`。路下数字是通过该底注的概率。
- 计算期间保留上一个数字，变灰并标“更新中”。断线或出错时显示 `--`。建议不会保留。
- `basis` 决定小字：`sim` 仅模拟校准，`raw` 未校准，`outside` 训练外牌组。

## 开发工具

| 文件 | 用途 |
| --- | --- |
| `test_*.py`, `test_hud.lua` | 本地测试，不需要模型。Lua 部分需要 luajit 或 lupa |
| `parity.py`, `cases/` | 把离线推理与原始程序的记录逐条比较。`full` 是整局，`few` 随包用于自检 |
| `record_answers.py`, `pack_cases.py` | 在原始项目上录制这些记录 |
| `check_loop.py`, `emulate.py` | 模拟闭环 |
| `check_phases.py` | 比较原生决策与快照还原后的决策 |
| `check_calibration.py`, `calibration.json` | 检验通关率，以及写进 README 的结论 |
| `preview_hud.py`, `preview_scene.lua` | 用真实绘制代码生成 PNG，桌面是占位图形 |
| `build/build_runtime.py`, `build/runtime.lock.json` | 下载、核对并精简便携 Python |
| `build/build_native.py` | 编译两个计分库 |
| `build/build_package.py`, `build/pe.py` | 组装、检查并打包，检查 Windows 依赖 |
| `build/extract_engine.py`, `build/fingerprint.json` | 从训练项目取出推理代码 |
