# TEAM · 听懂指令，识别方块，连续分拣

给出一条指令，比如“动物放到 A 区，水果放到 B 区，剩下的放到 C 区”，程序可以处理桌面上的一批方块，也可以逐个识别人手递来的方块。遇到遮挡时，可以先暂存上层方块，重新观察后再决定下一步。

**目前能运行图像识别、视频分析、指令解析和抓放模拟。** 机械臂、吸泵都没有接通。所有抓放结果均为模拟或回放记录，识别到递交动作无法证明吸盘已吸牢。

## 刚加入小组，先跑这两个例子

需要 Python 3.10–3.13 和 [uv](https://docs.astral.sh/uv/)。在仓库根目录打开 PowerShell。以下示例使用仓库内的场景数据，无需照片、摄像头、模型密钥或机械臂。

```powershell
uv sync --locked

# 例 1　人手递来四次，其中有一次拿回去了
uv run --locked python -m team handover --demo --calibration docs\sim_layers.json

# 例 2　开局看不到苹果，先移走汉堡，再检查下面的图案
uv run --locked python -m team sequence docs\hidden.json --calibration docs\sim_layers.json --prompt "先把被汉堡压住的苹果放到 A 区，再把汉堡放到 B 区，剩下的放到 C 区"
```

| 看什么 | 预期结果 | 完整报告 |
| --- | --- | --- |
| 手递回放 | 苹果进 B，鞋被收回，哈士奇进 A，再次递入的鞋进 C。模拟分拣 3 次，取消 1 次 | `out/demo.handover.json` |
| 遮挡分拣 | 汉堡先进入暂存位，苹果进 A，汉堡进 B，哈士奇进 C。共 4 次搬运 | `out/hidden.sequence.json` |

终端显示摘要。用 `--out` 在子命令前另选输出目录，避免覆盖同名报告。例如 `uv run --locked python -m team --out out\trial handover --demo`。

## 我们做到了哪一步

| 能力 | 入口 | 已实现的流程 | 当前边界 |
| --- | --- | --- | --- |
| 看图找物 | [inspect](docs/recognition.md) | 检测方块、画框、匹配图案或方位、标出目标中心 | 桌面检测参数针对课程机位 |
| 理解指令 | [plan](docs/control.md) | 拆分多条指令、匹配类别、处理“剩下的”、检查重复分配 | 多义目标、未知目标和遮挡会触发复核 |
| 坐标标定 | [calibrate](docs/sequence.md) | 按固定相机的不同顶面高度分别拟合像素到毫米的映射，检查误差和禁区 | 仓库只提供合成标定数据 |
| 分层与连续执行 | [sequence](docs/sequence.md) | 上层暂存、重新观察、跨帧找回目标、途中改指令、模拟故障 | 模拟场景或有测量标注的照片回放 |
| 人递给机器 | [handover](docs/handover.md) | 检测手掌与方块、判断递交和撤回、按同一条指令连续分拣 | 单 RGB 视觉判断与固定接收位模拟，尚未实机验证 |
| 动作反馈 | [verify](docs/control.md) | 比较前后帧，检查原位置、邻块和目标区 | 仅凭原位置变空无法确认投放成功 |
| 性能与接口 | [evaluate、api-check](docs/recognition.md) | 统计课程照片的计数结果，检查可选模型接口 | 计数准确率与实际抓取成功率分别评估 |

## 流程一 · 桌面上的方块

```mermaid
flowchart LR
    A[照片和指令] --> B[检测与目标匹配]
    B --> C{有遮挡吗}
    C -->|有层高证据| D[暂存上层方块]
    D --> E[重新观察与匹配]
    E --> C
    C -->|证据不足| F[暂停复核]
    C -->|无遮挡| G[模拟抓取与投放]
    G --> H{反馈是否通过}
    H -->|否| F
    H -->|还有任务| E
    H -->|全部完成| I[结束]
```

**单帧规划**适合查看当前图片能做什么。把课程照片放在仓库旁的 `TEAM/image/` 下，仓库目录为 `TEAM/team-robotics/`。也可在子命令前用 `--data` 指定图片目录。

```powershell
uv run --locked python -m team inspect ..\image\038_two.jpg --backend local --prompt "把绿色方块上的苹果放到 B 区"
uv run --locked python -m team plan ..\image\049_four.jpg --prompt "动物放到 A 区，水果放到 B 区，剩下的放到 C 区" --simulate
uv run --locked python -m team evaluate
```

第一条会在 `out/038_two.annotated.jpg` 标出目标。第二条使用单帧模拟分拣，遇到疑似堆叠会暂停。第三条在原有 56 张课程照片中对 51 张非堆叠图计数，另外 5 张堆叠图单独记录。

**连续执行**每次只规划一步。照片里的 3 号方块在下一帧可能已经变成 4 号，因此用 `track` 记录物体身份，用 `frame_id` 记录当前帧编号。下面的三层场景可以在动作间改指令。

```powershell
uv run --locked python -m team calibrate docs\sim_layers.json --layers
uv run --locked python -m team sequence docs\three_levels.json --calibration docs\sim_layers.json --prompt "把第一层的苹果放到 A 区，剩下的放到 C 区" --interactive
```

按回车继续，输入完整新指令替换剩余任务，输入 `q` 暂停。已确认入区的物体不会重复分配。更多例子见[两张照片回放、暂存位和失败处理](docs/sequence.md)。

## 流程二 · 直接用手递方块

一次输入分拣规则，每次只递一个方块。模拟中的吸盘提前停在固定接收位。摄像头观察人把方块递过来，程序不会生成追着手移动或向手下压的轨迹。

| 阶段 | 程序观察什么 | 结果 |
| --- | --- | --- |
| 准备 | 接收区清空并取得背景 | 等待手和方块共同出现 |
| 递入 | 手掌靠近方块，前景轮廓相接，顶面清晰稳定约 0.5 秒 | 记录 `offer_ready` 和模拟吸附 |
| 撤手 | 看见手移开，原位置仍是同一个方块，周围持续清空约 0.4 秒 | 记录视觉交接，再模拟分拣 |
| 收回或换物 | 方块也消失、物体被调换、手再次伸回或画面中断 | 取消本次，清空接收区再试 |
| 下一件 | 上一件已移走，接收区连续空置至少 0.3 秒 | 重新等待，避免同一件被重复计数 |

手递也支持中途改指令。运行 `uv run --locked python -m team handover --demo --interactive`，苹果进 B 区后输入“接下来全部放到 D 区”。后续成功接收的哈士奇和鞋会改送 D 区。按回车沿用当前规则。

### 用自己的摄像头或录像试

```powershell
# 仅第一次需要，下载并校验约 3.9 MB 的 OpenCV 手掌模型
uv run --locked python -m team hand-model

# 不需要课程图库，先确认手和方块能被识别
uv run --locked python -m team handover --camera 0 --prompt "把所有方块放到 A 区"

# 已有本地录像时，替换路径。按图案分区需要上面的课程图库
uv run --locked python -m team handover --video .\handover.mp4 --prompt "动物放到 A 区，水果放到 B 区，剩下的放到 C 区"
```

固定相机，先让画面中央留空。手持方块两侧，将带图案的一面朝向相机，停稳。终端会报告递交意图。**请在有桌面承托的位置做视觉演练，切勿对着正在运行的机械臂操作或在空中松手。** 想测试撤回就把方块一起拿走。想演练完整流程就让方块留在桌面，手沿侧面移出画面，等模拟分拣完成再移走方块。

默认接收位在画面中央，预期边长为短边的五分之一。使用 `--zone 320 240 96` 可指定中心和边长，单位为像素。按 Ctrl+C 结束。没有直播窗口，不保存原始视频。详见[如何调试接收位、看懂取消原因和验证结果](docs/handover.md)。

## 哪些环节会用 Astra

OpenCV 和本地图库负责常规识别，程序负责坐标、时序、目标区选择和异常处理。Astra 可辅助理解开放词汇、复核遮挡关系及分析失败原因。

| 命令 | 默认联网行为 |
| --- | --- |
| `inspect` | 默认 `auto`，复杂指令可能发送局部图。只在本地运行请加 `--backend local` |
| `plan`、`verify`、`handover` | 默认 `local`。手递的 `--backend auto` 仅在视觉交接后按需发送顶面裁图和分类条件，默认预算 1 次 |
| `sequence`、`calibrate`、`evaluate` | 不调用模型。`sequence --advice` 可读已有规划报告 |
| `hand-model`、`api-check` | 前者下载公开权重。后者默认查询模型列表，加 `--config-only` 仅检查本地设置，加 `--vision` 可能计费 |

[模型配置、照片识别和评测说明](docs/recognition.md)列出了环境变量、缓存、示例和 API 自检方法。密钥仅放在本机 `.env`。使用第三方服务前需确认图片可以外发。

## 从哪里读代码

| 关心的部分 | 代码 |
| --- | --- |
| 命令入口和报告生成 | [`__main__.py`](team/__main__.py) |
| 检测、分类、指令解析 | [vision.py](team/vision.py) · [grounding.py](team/grounding.py) · [planning.py](team/planning.py) |
| 多层定位、跨帧匹配、任务循环 | [layers.py](team/layers.py) · [observations.py](team/observations.py) · [sequence.py](team/sequence.py) |
| 手掌检测、手持方块定位、递交状态 | [palm.py](team/palm.py) · [handvision.py](team/handvision.py) · [handover.py](team/handover.py) |
| 轨迹模拟、投放确认 | [simulation.py](team/simulation.py) · [feedback.py](team/feedback.py) |
| 模型调用和本地校验 | [advisor.py](team/advisor.py) · [gateway.py](team/gateway.py) |

## 开发检查

```powershell
uv run --locked python -m pytest -q
uv run --locked ruff check team tests
uv run --locked ruff format --check team tests
```

测试用模拟 HTTP 响应，无需真实密钥。缺少课程照片或本地手掌权重时，相关可选测试会跳过。实机接入前仍需确认机械臂与吸泵型号，实测相机标定、吸附反馈和安全防护。
