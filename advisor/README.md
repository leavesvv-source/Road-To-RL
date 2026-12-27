# Road to RL Advisor 0.4.2

在 Steam 版《小丑牌》里查看模型推荐的下一步和预估通关率。蓝色牌组金注是模型的训练环境。其他牌组或注级的建议仅供参考。助手在本机推理，不需要 GPU，托管默认关闭。

## 下载与安装

从 [0.4.2 发布页](https://github.com/leavesvv-source/Road-To-RL/releases/tag/advisor-v0.4.2) 下载下表中的完整包。完整包内置 Python、Lovely、100M 单权重和平均权重。GitHub 自动生成的 Source code 压缩包不含这些运行依赖。

| 平台 | 完整包 | 自检 | 启动 |
| --- | --- | --- | --- |
| Windows 10 / 11 x64 | [下载 ZIP](https://github.com/leavesvv-source/Road-To-RL/releases/download/advisor-v0.4.2/RoadAdvisor-Windows-x64-0.4.2.zip) | `Check-Windows.cmd` | `Start-Windows.cmd` |
| macOS 14+ Apple 芯片 | [下载 ZIP](https://github.com/leavesvv-source/Road-To-RL/releases/download/advisor-v0.4.2/RoadAdvisor-Mac-arm64-0.4.2.zip) | `Check-Mac.command` | `Start-Mac.command` |

1. 退出游戏，保持 Steam 登录。核对 [完整包 SHA-256](https://github.com/leavesvv-source/Road-To-RL/releases/download/advisor-v0.4.2/SHA256SUMS.txt)，把 ZIP 完整解压到新目录。Mac 包未经 Apple 公证。
2. 先双击自检文件，通过后双击同目录的启动文件。首次启动会安装插件，Windows 还会将 Lovely 加载器放入游戏目录。游戏期间保留启动窗口。
3. F7 切换权重，F8 显隐面板，F9 执行一步，F10 切换托管，Esc 停止托管。Mac 的功能键有时要配合 Fn 使用。

面板在标记、轮盘、房子、鱼和琥珀橡果等 Boss 下仍会推荐操作。牌背朝上的手牌按位置提示，翻面动画结束后再执行。策略只使用公开信息，不读取种子、未公开牌面或未来牌序。预估通关率会随局面改变，不能保证某一局的结果。

## 故障排查

- 如果提示“发现改动过的文件”，先确认打开的是 0.4.2 目录中的启动器。请保留自己修改过的文件。
- Windows 启动时，首个游戏进程提前退出后，启动器会等待 Steam 接续，最长两分钟。若仍断线，请保留控制台中的进程状态和推理错误，并检查 `%APPDATA%\Balatro\road-advisor.json` 是否更新。
- Windows 的进程接续在 Wine 下使用替身进程验证，尚未在 Windows 正版 Steam 中复验。Mac 包通过了本机离线自检。卸载和自定义游戏目录的说明见完整包内 README。

## 源码与测试

[Lua 插件](RoadAdvisor/) 导出公开局面、绘制面板并执行操作。[启动器](start.py) 管理游戏与助手进程，[桥接程序](bridge.py) 校验快照、转发请求，[推理程序](policy.py) 还原玩家视图并生成建议。详见[界面和协议](HUD.md)。

在仓库根目录运行单元测试。Lua 测试需要 LuaJIT 或 Python 的 lupa 包。安装器测试如缺少 `loader/winmm.dll` 或历史版本样本会跳过相应条目。

```bash
uv run --no-project --with lupa python -m unittest discover -s advisor -v
```

完整对照集包含 1,360 个模拟局面，涵盖上述五种 Boss。每端各跑两套权重共 2,720 次，动作、位置和排序均与原程序一致。使用已解压的完整包复测时，在仓库根目录将下方的路径改成实际目录。

```bash
P=/path/to/RoadAdvisor-Mac-arm64-0.4.2
"$P/runtime/bin/python3.14" -I -B -X utf8 "$P/app/parity.py" advisor/cases/full.jsonl.gz
```

```powershell
$P = 'D:\RoadAdvisor-Windows-x64-0.4.2'
& "$P\runtime\python.exe" -I -B -X utf8 "$P\app\parity.py" advisor\cases\full.jsonl.gz
```

[打包工具](build/) 使用 [README 模板](README.package.md) 和锁定的运行时依赖。组装时需要仓库根目录下的 `engine/`、`models/`、`loader/`，可从同平台完整包中取出。模型目录含两个策略、通关率网络与 manifest。二进制文件随 Release 提供。项目自有代码和权重采用 [MIT](../LICENSE) 许可，第三方组件的来源和许可见完整包内的 licenses 目录。
