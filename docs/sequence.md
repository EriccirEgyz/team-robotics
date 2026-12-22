# 固定相机分层标定与连续执行

在仓库根目录用 PowerShell 运行。`sequence` 支持虚拟场景和带测量标注的照片回放，全程在本地运行。模拟使用构造的毫米坐标，照片回放也只验证决策流程。所有报告都带 `dry_run` 标记。

## 看一次完整执行

```powershell
$task = "先把被汉堡压住的苹果放到 A 区，再把汉堡放到 B 区，剩下的放到 C 区"
uv run --locked python -m team --out out\sequence sequence docs\hidden.json --calibration docs\sim_layers.json --prompt $task
```

[完全遮挡场景](hidden.json) 把被盖住的方块放在模拟器的 `beneath` 字段中。规划器初次只能看到汉堡和哈士奇。它知道汉堡下面有支撑物，直到下一次观察才知道支撑物的图案和位置。

| 步骤 | 根据当前观察选择的动作 | 继续执行所需的证据 |
| --- | --- | --- |
| 1 | 将第 2 层的汉堡移到空闲暂存位 | 在暂存位找到汉堡，原处下一层新露出的物体与“苹果”匹配 |
| 2 | 取最新画面中的苹果，放到 A 区 | 苹果离开工作区，投放得到确认 |
| 3 | 按暂存位的新位置和第 1 层高度取汉堡，放到 B 区 | 汉堡进入 B 区 |
| 4 | 把剩下的哈士奇放到 C 区 | 哈士奇进入 C 区，待办清空 |

如果下面露出的是猫，程序在第一步后以 `revealed_target_mismatch` 暂停，所有分区仍为空。只说“把苹果放到 A 区”时，若完全看不到苹果，程序也不会随意移开其他物体。当前支持把“被汉堡压住的苹果”或“汉堡下面的苹果”作为第一项探索任务，要求明确指定唯一的遮挡物、已核实其层高和下方遮挡情况，且目标是可本地识别的单个类别。

### 试试三层、改指令和故障

```powershell
uv run --locked python -m team --out out\sequence sequence docs\three_levels.json --calibration docs\sim_layers.json --prompt "把第一层的苹果放到 A 区，剩下的放到 C 区"
uv run --locked python -m team --out out\sequence\change sequence docs\hidden.json --calibration docs\sim_layers.json --prompt $task --change-after 1 --change "把苹果放到 D 区，剩下的放到 B 区"
uv run --locked python -m team --out out\sequence\miss sequence docs\hidden.json --calibration docs\sim_layers.json --prompt $task --fault miss --fault-at 2
```

- 三层示例先将鞋和汉堡依次放到两个不同的暂存位，再将苹果送到 A，汉堡和鞋送到 C。暂存位不足时暂停。只要求取下层目标时，移开的方块会留在暂存位。
- 第二条命令在暂存汉堡后改派。苹果进 D 区，汉堡和哈士奇进 B 区。也可以用 `--interactive`，每次核对完成且桌面还有物体时，按回车继续、输入完整指令替换余下的任务，或输入 `q` 暂停。已确认入区的物体不再参与匹配。
- 第三条命令在取苹果时模拟吸取失败，只有第一步得到确认。还可用 `shift`、`misplace`、`timeout` 测试位置变化、投错区和超时。程序不会自动重试。`--max-steps` 默认 32，暂存也计入步数。

## 如何确定层高和抓取点

```powershell
uv run --locked python -m team --out out\sequence calibrate docs\sim_layers.json --layers
uv run --locked python -m team --out out\sequence sequence docs\stack.json --calibration docs\sim_layers.json --prompt $task
```

[模拟标定表](sim_layers.json) 以第 1 层为基准，`upper_planes` 依次列出更高的抓取平面。每层单独用 OpenCV 拟合像素到基座平面坐标的单应矩阵。每层至少要有 4 个分散的 `points` 和 1 个独立的 `check_points`，每个点按 `[u, v, X, Y]` 记录。换相机、移动支架或改变图像裁切后需要重新测量。示例的 35、70、105 mm 和微小拟合误差都来自合成数据。

1. 给出已测的 `level`，从 1 开始计数。也可像 [stack.json](stack.json) 中的汉堡一样，沿顶面周界顺序给出四个真实角点 `face_px`。程序在每个候选平面上核对边长、对角线和中心。没有已测层号时，只有唯一一层符合给定容差才采用。检测框和像素纵坐标均不能直接决定层高。
2. 根据该层映射算出 X、Y，使用层表中的 `pickup_z_mm`。超出标定点凸包、中心落入禁区、层号和顶面矛盾均会停止。分区放置点用 `bins_mm` 记录。暂存位 `buffers_px` 是第 1 层的中心像素。
3. 决策时按等边长、桌面坐标轴对齐的方块估计上下覆盖，优先移开最高层遮挡物。每步只生成一次抓放的位姿和吸泵事件。重新观察后，按类别、层号和毫米距离重新匹配，允许的中心变化为边长的五分之一。新增物体只能来自刚移开方块覆盖的下层。匹配“所有食物”等复数条件后，才会把新露出的其他物体归入“剩下的”。

`trace` 的 `xyz_mm` 和 `rxyz_deg` 是笛卡尔位置和固定姿态，旋转角用度表示。这些值没有经过具体机械臂的逆运动学、关节限位、碰撞、工具偏移和吸取可靠性验证。分区按容器记账，未模拟箱内堆积高度。机械臂型号待确认，当前未调用 myCobot SDK，也没有串口、实时相机或手递物体流程。

## 用课程照片检验重新定位

```powershell
$photoTask = "把被鞋子挡住一部分的哈士奇放到 D 区"
uv run --locked python -m team --out out\sequence sequence docs\photo_sequence.json --calibration docs\sim_layers.json --prompt $photoTask
```

需要仓库旁的 `..\image` 课程照片、空桌参考图和单方块图库。[回放配置](photo_sequence.json) 选用了两张独立拍摄的照片。第 052 张的 1 号标签、2 号的顶面中心、各物体层号和暂存位都是演示假设。其余标签通过本地图库匹配。两张照片仅用来检查重新编号和跟踪，无法证明机械臂实际移动了鞋。

| 画面 | 3 号 | 4 号 | 程序的判断 |
| --- | --- | --- | --- |
| 052 | 哈士奇 | 无 | 先将 2 号鞋暂存 |
| 051 | 汉堡 | 哈士奇 | 目标仍是哈士奇，下一步应选本帧 4 号 |

没有第三张照片，结果停在 `awaiting_observation`。D 区为空，`next_action` 只记录候选动作。回放自己的照片时，每帧的 `measurements` 要逐一对应当前检测编号。可用 `label` 补充人工复核的标签，用 `top_px` 指明合并框中经核实的顶面中心。只有独立确认下方有完全不可见的支撑块时才标记 `hidden_support`。从工作区移入分区还需在动作前一帧的 `bin_rois` 中提供目的区矩形，如 `{"D":[1300,300,1580,600]}`。程序会检查原物体消失、邻块稳定和分区内出现新的纹理匹配。仅原处变空时返回 `source_empty_only`。

### 复用 Astra 的建议

如果之前已用 [plan 生成结构化报告](control.md#按需启用-astra)，可以在照片回放命令后追加 `--advice out\control\astra\052_stacked.plan.json`。这一步不调用 API，也不读取密钥。建议只对首帧有效，程序会核对文件名、候选框、编号、指令、目的区及上下关系。只有相同来源的照片才应配对使用。开放词汇可以参考模型选出的编号。与本地选择或实测层高冲突时暂停。报告内的动作、坐标和剩余分组会被忽略。

## 读报告

终端显示简要结果和报告路径。同名场景会更新同名文件，可用 `--out` 区分实验。详细 JSON 中，`observations` 记录各次已接受的观测，`frame_id` 是本帧检测编号，`track` 是跨帧身份，`bins` 保存已确认入区的身份编号。`verified_count` 包括暂存。脚本集成时请读取 `status`、`reason` 和 `pending`，正常完成分析时退出码为 0，过程可能处于暂停或等待观察状态。
