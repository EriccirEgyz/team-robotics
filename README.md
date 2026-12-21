# TEAM · 桌面方块识别与指令选取

从课程相机照片中检测方块，返回编号、检测框和中心像素，按提示选取目标。当前版本只生成标注图和分拣预览，没有串口、吸泵或机械臂控制代码。

## 本地运行

需要 Python 3.10–3.13 和 uv。将课程照片保留在仓库旁边的 `image` 目录中，例如 `TEAM/image/` 与 `TEAM/team-robotics/`。仓库不包含课程资料。在仓库根目录打开 PowerShell。

```powershell
uv sync --locked
uv run --locked python -m team evaluate
uv run --locked python -m team inspect ..\image\038_two.jpg --prompt "绿色方块上的苹果" --bin B
```

已有环境时可以直接运行 `.\.venv\Scripts\python.exe -m team evaluate`。若使用其他数据目录，将 `--data 路径` 放在子命令之前。单图路径相对于当前工作目录解析。

| 操作 | 结果 |
| --- | --- |
| `evaluate` | 在 `out/counts.json` 保存逐图检测结果及计数统计 |
| `inspect` | 在 `out/` 保存同名 JSON 和 `*.annotated.jpg`，绿色框标出选中的物体 |
| `inspect 图片 --backend geometry` | 只计算位置，不读取单块样本库 |

重复运行同名图片会更新报告。用 `--out 目录` 在子命令前指定不同的输出目录，便于比较不同方法。

## 查询目标

- **离线查询** 默认使用 `local`。以 `*_single_*.jpg` 的文件名为类别，按顶面中心的 RGB、HSV 和纹理直方图进行近邻匹配。分类时排除查询图片自身。支持样本标签、苹果、绿色方块上的苹果、红色方块上的苹果、汉堡、食物、哈士奇、鞋、猫等固定名称，完整词表见 `team/grounding.py`。相似度不足时返回 `unknown`。新图案和大幅光照变化可能导致误判。
- **开放词汇查询** 仅在指定 `--backend openai` 时启用。需要单独设置环境变量 `OPENAI_API_KEY`。此模式会将提示、候选编号、中心像素和候选局部图发给 API，可能产生费用。只在允许使用该服务和发送图片时运行。默认模型为 `gpt-6.1-terra`，可用 `--model` 更换。参考 [OpenAI 视觉输入](https://developers.openai.com/api/docs/guides/images-vision)与[结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs)。
- **选择规则** 在 038 中查询“苹果”应得到 `ambiguous` 和两个编号，查询“绿色方块上的苹果”应选中左侧的 1 号。只在唯一匹配且指定 `--bin A/B/C/D` 时生成 `preview`。模型返回无效或重复编号会触发错误。

```powershell
# 可选的联网示例，会发送候选图片
uv run --locked python -m team inspect ..\image\049_four.jpg --backend openai --model gpt-6.3-astra --prompt "选出图案是犬类的方块" --bin D
```

## 视觉与评测约定

1. `team/vision.py` 中的 `Board` 针对 1920×1080 课程相机设置工作区和角标位置。更换机位需重新测量。
2. 利用 `*_empty.jpg` 的中位数背景和两个角标做平移、旋转及尺度对齐。仅剩一个角标时只校正平移。两个均不可见时返回错误。
3. 通过背景差分、形态学处理和距离变换分离相邻物体。编号按中心从左到右排列，换帧后可能改变。坐标以原图左上角为原点，框使用左闭右开的 `[x1,y1,x2,y2]`。中心仍是二维估计值。
4. `evaluate` 从文件名的第二段读取期望数量（empty、single、two、three、four）。评估空场时会把当前图从参考集剔除。堆叠样本只记录预测，遮挡和高度需要单独验证。

在现有 56 张课程照片上，51 张非堆叠图的预测数量全部符合文件名，另 5 张堆叠图未计分。参数在这批图上开发过。这项结果只反映样本内计数，检测框 IoU、中心误差、未知类别、API 实测及抓取成功率仍待验证。

## 开发检查

```powershell
uv run --locked python -m pytest -q
uv run --locked ruff check team tests
uv run --locked ruff format --check team tests
```

测试使用模拟 HTTP 响应验证 OpenAI SDK 的请求及解析，不需要密钥。两项实拍回归测试在没有原始课程照片时会跳过。
