# 分拣、标定与反馈

本文介绍单帧规划和独立的前后帧检查。需要移开遮挡物、重新观察并连续分拣时，参见[分层标定与连续执行](sequence.md)。

在仓库根目录运行以下 PowerShell 命令。`plan` 与 `verify` 默认在本地运行。所有输出都标记 `dry_run: true`。程序没有串口驱动，不会移动实机或操作吸泵。以下模拟只检查编号、分区、部分几何约束和任务流程。它无法验证真机可达性、碰撞、吸力或机械精度。

## 先用一张照片跑完四次分拣

```powershell
uv run --locked python -m team --out out\local plan ..\image\049_four.jpg --prompt "把所有动物放到 A 区，水果放到 B 区，剩下的放到 C 区" --simulate
```

程序从左到右给当前帧的候选编号。第 049 张中，4 号哈士奇到 A，1 号苹果到 B，2 号鞋和 3 号汉堡到 C。`out/local/049_four.plan.json` 的 `steps` 给出顺序，`simulation.trace` 逐项记录模拟动作。终端只显示摘要。重复运行同一张图会更新同名文件，可用不同的 `--out` 比较实验。

- 每个条件都要带明确的 A、B、C 或 D 区，支持逗号、分号、换行和“然后”等分隔，最多 12 条。“剩下的”只能作为最后一组。先解析目的区，再做识别，模型没有修改目的区的字段。
- “所有”“全部”允许一组选择多个目标。“动物”“水果”按类别选取。“苹果”命中两块时需要确认。多个条件选中同一编号时返回 `conflict` 并撤下整批动作。
- “把离鞋子最近的食物放到 C 区”按中心像素距离计算，6 像素以内的近似并列会要求澄清。像素距离可能与桌面实际距离不同。
- 仅 `status=ready` 有可模拟的 `steps`。`ambiguous` 表示需要澄清，`not_found` 表示未找到，`needs_model` 表示当前本地词表或样本不足，`needs_observation` 表示要复核遮挡或重新采集。

## 标定与故障模拟

[模拟表格](sim_calibration.json) 中的所有位置、禁区和高度都是构造数据。不要用于实机。

```powershell
uv run --locked python -m team calibrate docs\sim_calibration.json
uv run --locked python -m team --out out\miss plan ..\image\049_four.jpg --prompt "把所有动物放到 A 区，水果放到 B 区，剩下的放到 C 区" --simulate --calibration docs\sim_calibration.json --fault miss --fault-at 2
```

第一个命令用 OpenCV 拟合平面映射并输出 `calibration.json`。第二个命令直接读取同一份**输入表格**，模拟第二次吸取失败。第一块已经进入 A 区，第二块仍在原处，第三和第四步不会执行。`--fault` 可取 `miss`、`shift`、`timeout`、`misplace`。`--fault-at` 从 1 开始。故障发生后检查 `simulation.status` 和轨迹的最后一项。未提供表格时只模拟动作顺序，不生成毫米位置。

| 输入字段 | 含义 |
| --- | --- |
| `image_size` | 原图宽、高，必须与固定相机一致 |
| `points` | 至少 4 组分散在同一抓取平面上的 `[u, v, X, Y]`。前两列是图像像素，后两列是吸盘中心对应的基座坐标，单位 mm |
| `check_points` | 另测至少 1 组独立检查点，位于拟合点凸包内。建议用多个点覆盖工作区 |
| `max_error_mm` | 允许的最大平面误差，拟合点或检查点超标均拒绝使用 |
| `forbidden_px` | 禁抓矩形列表。按原图左上、右下坐标填写，右边和下边不包含在内。只检查目标中心 |
| `pickup_z_mm`、`travel_z_mm` | 固定抓取高度以及搬运高度，需考虑工具偏移。搬运高度必须高于抓取和放置高度 |
| `bins_mm` | 每个已知目的区的模拟放置点 `[X,Y,Z]`。同一区域在模拟中按容器记账，不模拟堆积高度 |

`calibrate` 报告拟合点和检查点的最大误差。合成点得到的微小误差只说明数值实现与示例一致。实机需另测顶面高度、工具中心、禁区和分区位置。相机或底座移动、图像裁切改变或多层堆叠时，需要重新确认标定适用性。

## 遮挡复核和两帧检查

```powershell
uv run --locked python -m team plan ..\image\052_stacked.jpg --prompt "把被鞋子挡住一部分的哈士奇放到 D 区" --stacked --simulate
uv run --locked python -m team verify ..\image\016_single_shoe.jpg ..\image\017_single_shoe.jpg --target-id 1
```

已知堆叠时显式加 `--stacked`。程序还会留意遮挡描述以及当前课程相机下边长超过 265 像素的候选框。小框内也可能存在多层物体，这些启发式规则不能排除堆叠。模型可给出 `above` 中的上下关系和 `uncertain_ids`。程序检查非法编号、自环、重复关系和循环依赖。`review_order` 是需要先复核的上层候选。确认遮挡物并处理后应重新拍摄、重新识别，旧编号可能已经变化。没有高度证据时，禁止从该建议自动生成抓取动作。

`verify` 的编号只取自第一帧。程序在固定机位下用中心距离匹配其他方块，检查外观变化，再检查原位置及剩余候选。016 与 017 是两张独立课程照片，仅用于模拟位置变化。预期为 `displaced_or_replaced`，任务暂停并建议重新定位。

如有同一机位拍到的真实分拣前后帧，可用 `--bin-roi X1 Y1 X2 Y2` 指定目的区的实际像素范围。只有其他物体稳定、目标从工作区消失且指定区域出现新的清晰纹理匹配，才返回视觉结果 `verified`。未给目的区时，原位置变空最多得到 `source_empty_only`。模板匹配对物体旋转、低纹理和光照变化敏感，需要复核。重复帧、邻块被碰动和目的区证据不足都会暂停。`auto_retry` 始终为假。

## 按需启用 Astra

**下列命令在缓存未命中时会发送局部图片并可能计费。** 配置见[项目说明](../README.md)。建议使用 HTTPS 网关。

```powershell
uv run --locked python -m team --out out\trial plan ..\image\049_four.jpg --prompt "把所有能当宠物的动物放到 A 区，能从树上采摘的食物放到 B 区，剩下的放到 C 区" --backend auto --api-mode responses --simulate --calibration docs\sim_calibration.json
uv run --locked python -m team --out out\trial plan ..\image\052_stacked.jpg --prompt "把被鞋子挡住一部分的哈士奇放到 D 区" --stacked --backend auto --api-mode responses --simulate
uv run --locked python -m team --out out\trial verify ..\image\016_single_shoe.jpg ..\image\017_single_shoe.jpg --target-id 1 --backend auto --api-mode responses
```

- `local` 不读模型配置、不联网。`auto` 保留可在本地确定的分组，把其余语义条件与候选局部图、编号、检测框、中心坐标合成一次请求。需要判断堆叠时整组复核。`openai` 强制由模型做候选匹配，空场不请求。“剩下的”始终在本地计算。
- `verify --backend auto` 只针对原处仍有物体、物体移位或场景异常进行咨询。发送原目标前后局部图、观测结果和必要时的移位候选图。`openai` 也可询问缺少投放证据的情况。已验证或重复帧不会请求。`advisory` 只是推测，不会覆盖本地暂停结果或触发重试。
- `.cache/tasks/` 只保存结构化回答，命中后仍校验。使用 `--refresh` 可跳过读取并再次推理。报告中 `route` 区分本地、网关和缓存，`api.requests` 记录请求数。终端正常完成分析时退出码为 0，即使结果是暂停。集成时还要读取 `status` 和 `simulation.status`。
