# 人手递交方块

目标是在一台固定 RGB 相机下判断“有人正把一个方块递过来”，给出分区建议，并模拟固定位置接收后的搬运。人握住方块侧面，顶面朝向镜头。程序没有对应实机的运动接口，所有结果都带 `dry_run=true`、`motion_enabled=false` 和 `physical_transfer_verified=false`。

## 选择输入方式

| 输入 | 用途 | 所需文件 |
| --- | --- | --- |
| `--demo` | 复现四次递入、一次收回 | 仓库内置的[时序标注](handover.json) |
| `--replay 路径` | 编写边界情况，检查状态切换和分类规则 | 自己的时序 JSON |
| `--video 路径` | 对本机录像逐帧做视觉分析 | 手掌权重、本地录像 |
| `--camera 0` | 用已有摄像头看终端反馈 | 手掌权重、可用相机 |

前三种都不会打开摄像头。仅后两种做像素识别。默认取前 900 帧，可用 `--max-frames` 调整。录像按媒体时间戳计时，实时输入按单调时钟计时。仅写入 JSON，不保存摄像头画面和音频。

```powershell
uv run --locked python -m team handover --demo
uv run --locked python -m team --out out\replay handover --replay docs\handover.json --prompt "把所有方块放到 D 区"
```

自定义回放使用 `interval_ms` 指定每帧的时长，每段 `segments` 包含 `phase`、持续帧数 `frames`，还可写 `label`、中心像素 `center` 和边长 `side`。支持 `empty` 空置、`held` 手持、`retreat` 手移开、`alone` 方块仍在原位、`blocked` 观察不清。第一段要留出足够的空置时间。

加 `--interactive` 可在每次模拟分拣后更新规则。例如输入“接下来全部放到 D 区”，已经投放的物体保留原分区。新规则在报告的 `trace` 中以 `rules_changed` 记录。按回车继续，输入 `q` 提前结束。实时模式询问期间不要递入下一件，等控制台再次显示“等待手持方块进入接收位”。

## 准备本地视觉模型

```powershell
uv run --locked python -m team hand-model
uv run --locked python -m team handover --camera 0 --prompt "把所有方块放到 A 区"
```

使用 [OpenCV Zoo 的 MediaPipe Palm Detection](https://huggingface.co/opencv/palm_detection_mediapipe) 和已有的 OpenCV DNN，检测手掌框。无需另装 MediaPipe、GPU 或深度相机。首次运行 `hand-model` 会从 OpenCV 的 GitHub 模型库或 Hugging Face 镜像下载公开模型。再次运行时复用校验通过的本地文件。

网络受限时可将[官方模型](https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx)保存在仓库的 `.cache/palm_detection_mediapipe_2023feb.onnx` 再执行 `hand-model`。程序按[官方权重记录](https://huggingface.co/opencv/palm_detection_mediapipe/blob/main/palm_detection_mediapipe_2023feb.onnx)检查 3,905,734 字节、SHA-256 和 DNN 加载。权重不入 Git。

## 只用已有相机做演练

1. 固定镜头，使用背景简单、光照稳定的桌面。保持接收区为空，等终端显示“等待手持方块进入接收位”。启动时用前 5 帧合格背景建立参考。
2. 从侧面拿着单个方块递向画面中心。顶面尽量正对相机，露出边界和图案。等终端提示已识别递交意图。只验证“手持递入”时可以停在此处。
3. 需要测试完整过程时，在原处用桌面承托方块，手沿侧面离开画面，方块保持可见。程序需要看到撤手过程。想测试取消时，将手和方块一起拿走。**没有真实吸力，请勿在空中放手。**
4. 模拟投放后移走方块，等接收区清空提示再递下一件。可按 Ctrl+C 结束。查看 `out/camera-0.handover.json`，用 `trace` 核对每个事件。

接收位默认在画面中央，预期方块顶面边长是画面短边的五分之一。`--zone CX CY SIDE` 单位为原始画面像素，分析区域是以该点为中心、边长为 `4 × SIDE` 的正方形，须完全落在画面内。640 × 480 的示例可用 `--zone 320 240 96`。只对顶面接近正方形的单块设计，抓握、反光、背景和相机曝光都会影响结果。

```powershell
uv run --locked python -m team handover --video .\handover.mp4 --zone 320 240 96 --prompt "动物放到 A 区，水果放到 B 区，剩下的放到 C 区" --calibration docs\sim_layers.json
```

## 一次交接怎么判断

| 阶段 | 观察条件 | 状态变化 |
| --- | --- | --- |
| 接收区空闲 | 连续空置至少 300 ms | 允许下一次递入 |
| 手持 | 单掌与近似正方形相邻，掌框和方块边缘之间有连通前景 | 同一方块保持至少 500 ms 才给出 `offer_ready` |
| 模拟接收 | 末端保持在预设接收位 | 记录 `simulate_suction`，不产生向手靠近的轨迹 |
| 撤手 | 单掌离开方块，随后掌框消失，方块周围恢复为背景 | 相同顶面保持 400 ms 后记录 `visual_transfer` |
| 模拟搬运 | 目的区明确 | 生成抬升、移到分区、释放、撤离等模拟事件，等待清空 |

比较同一个方块时同时检查标签、中心偏移、边长变化和顶面缩略图差异。前后帧间隔大于 300 ms、单次递交超过 6 秒、物体被替换、失去手掌且未见撤手过程，都会终止本次尝试。这些阈值用于课程实验，绝非人员防护参数。

`--calibration` 只为模拟路径提供坐标。示例表的 `receive_mm` 是假定的固定接收位，分区位置取自 `bins_mm`。手里的方块高度未知，不能直接套用桌面平面映射。不给配置时只生成动作顺序。

## 识别与 API 预算

- 本地类别匹配复用 `..\image` 中的空桌及单块样本。单个物体按规则依次匹配，多条同时命中会取消。没有图库时用“把所有方块放到 A 区”可以验证流程。默认不会把未知图案直接分给“剩下的”。
- 仅录像和摄像头可以显式加入 `--backend auto`。当图案或条件超出本地词表时，先等撤手和外观核对结束，再发送最后一帧的顶面内侧裁图和分类条件。裁图可能包含遮挡它的手指或背景，使用前确认可向网关外发。分类编号由本地映射到 A–D 区。
- 默认 `--budget 1`，每次运行最多咨询一次，缓存命中也占用一次预算。每次交接最多咨询一次。接口模式 `auto` 在这里固定使用 Responses，避免自动换接口产生额外请求。仅支持 Chat Completions 的网关可加 `--api-mode chat`。参见[本地模型配置](recognition.md)。
- 视觉只能提供候选证据。识别手掌、看到手离开和发出吸泵指令都无法验证吸力或人员安全。无需开启机械臂即可完成上述演练。实机接入要另行评估防护与吸附反馈，参见[厂家安全手册](https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/2-BasicSettings/3.UserNotice/3-UserInstructions.html)。

## 怎么看失败原因

`phase_counts` 统计每类观测的帧数，`blocked_frames` 统计画面不合格的原因，`cancellations` 是终端摘要里的取消原因。报告中 `simulated_bins` 存本次接收的编号，可以在 `actions` 里找到对应物体和轨迹。

| 现象或代码 | 优先检查 |
| --- | --- |
| `clear_station`、`no_clear_face` | 清空背景后重新开始，调整接收位、边长或顶面朝向 |
| `palm_over_face`、`multiple_hands_or_cubes` | 保留一只手和一个方块，尽量不要遮住顶面 |
| `withdrawn`、`too_brief` | 人和方块一起离开，或递交停留过短 |
| `hand_lost_without_retreat`、`station_obstructed` | 撤手过程未拍到，或接收位周围仍有明显前景 |
| `cube_changed`、`hand_returned` | 原方块位置、外观或标签变化，或手再次接触 |
| `needs_semantics`、`model_budget` | 查看有无图库、指令是否可本地解析、是否已用完咨询次数 |
| `awaiting_observation` | 录像或帧数上限到了，仍有未完成的交接，不计入模拟分拣 |

## 验证范围

[自动化测试](../tests/test_handover.py)覆盖时序、异常、预算、模型校验和视频解码。视频测试使用合成方块和预设手掌框，可单独检查视觉分割、交接逻辑和落盘结果。权重存在时还会实际加载手掌网络。课程图库是静态桌面场景，尚缺真人连续递交录像，不能据此报告真人交接成功率。
