# TEAM · 桌面方块识别与连续分拣

给出一张工作区照片和目标描述，程序返回候选编号、检测框、中心像素以及分拣预览。`inspect` 默认使用 `auto`，先在本地完成几何定位和明确的已知类别匹配，再将复杂语义或缺乏把握的识别交给 `gpt-6.3-astra`。新命令 `plan` 和 `verify` 默认使用 `local`。项目可模拟分拣流程，未接通机械臂和吸泵。

## 运行第一条指令

需要 Python 3.10–3.13 和 uv。课程照片放在仓库旁边的 `image` 文件夹，目录结构为 `TEAM/image/` 与 `TEAM/team-robotics/`。在仓库根目录打开 PowerShell。

```powershell
uv sync --locked
uv run --locked python -m team inspect ..\image\038_two.jpg --backend local --prompt "把绿色方块上的苹果放到 B 区"
uv run --locked python -m team evaluate
```

第一条识别命令应选中左侧的 1 号，在 `out/038_two.annotated.jpg` 绿色标框显示，`out/038_two.json` 中的 `preview` 记录目的地 B。改成“苹果”会返回两个候选和 `ambiguous`，此时没有单块分拣预览。

`evaluate` 只在本地评估数量，报告为 `out/counts.json`。同名报告会被更新。用 `--data` 和 `--out` 在子命令前分别指定课程照片目录和输出目录。使用已有环境时也可以直接运行 `.\.venv\Scripts\python.exe -m team` 并加上对应子命令。

## 多步分拣与执行检查

在仓库根目录运行下面的命令即可在第 049 张照片上模拟四次搬运，报告保存在 `out/049_four.plan.json`。

```powershell
uv run --locked python -m team plan ..\image\049_four.jpg --prompt "把所有动物放到 A 区，水果放到 B 区，剩下的放到 C 区" --simulate
```

`plan --backend auto` 可以将多条需要模型判断的指令合并为一次推理。`plan --stacked` 会暂停抓取并检查遮挡关系。`calibrate` 拟合定高平面，`verify` 比较动作前后的照片。详见[分拣、标定与反馈说明](docs/control.md)。

## 试一次完全遮挡下的连续分拣

下面的模拟使用固定相机和分层标定，无需课程照片或 API 密钥。

```powershell
uv run --locked python -m team --out out\sequence sequence docs\hidden.json --calibration docs\sim_layers.json --prompt "先把被汉堡压住的苹果放到 A 区，再把汉堡放到 B 区，剩下的放到 C 区"
```

第一帧里只能看到汉堡和哈士奇。程序暂存汉堡，重新观察，确认露出的是苹果后再分拣。成功时有 4 次搬运，3 个物体入区。打开 `out/sequence/hidden.sequence.json` 可对照每次观察和动作。加 `--interactive` 可在两步之间改指令或暂停。

[分层标定与连续执行说明](docs/sequence.md) 还提供三层场景、故障注入、课程照片回放和复用已有 Astra 建议的方法。示例参数仅供模拟，未接入实机。

## 配置模型

已有 `.env` 时直接编辑。第一次克隆仓库时先运行下面的命令。

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

仅在仓库根目录的 `.env` 或当前进程中配置凭据。请勿把密钥写入源码、命令行参数或可提交的 `.env.example`。使用第三方网关前，确认允许向该服务发送候选图片。

| 配置项 | 约定 |
| --- | --- |
| `OPENAI_BASE_URL` | 使用服务商提供的 HTTPS API 地址，例如 `https://api.openai.com/v1`。只提供域名或主机和端口时会补上 `/v1`。带自定义路径前缀时请写完整版本路径。 |
| `OPENAI_API_KEY` | 填写该服务商签发的有效密钥。已泄露的密钥应先撤销。 |
| `OPENAI_MODEL` | 默认 `gpt-6.3-astra`。网关如使用别名，以模型列表和实测为准。 |
| `TEAM_API_MODE` | `auto`、`responses` 或 `chat`。已知只支持 Chat Completions 的网关建议直接设为 `chat`。 |
| `TEAM_API_FORMAT` | 默认 `json_schema`。仅支持 JSON 模式的网关用 `json_object`，不接受格式参数时用 `prompt`。三者均在本地严格校验。 |
| `TEAM_API_TIMEOUT` | SDK 超时秒数，默认 40。 |
| `TEAM_ALLOW_HTTP` | 默认 `false`，允许本机回环地址。其他 HTTP 地址会被拦截。设为 `true` 会关闭这项保护，凭据和图片可能明文传输，建议使用 HTTPS。 |

命令行的 `--model`、`--api-mode`、`--api-format` 优先于环境变量，环境变量优先于 `.env`。切换服务商时请把地址和密钥放在同一配置来源，避免将其他项目的密钥发往新地址。

### 分步自检

```powershell
uv run --locked python -m team api-check --config-only
uv run --locked python -m team api-check
uv run --locked python -m team api-check --vision
```

1. `--config-only` 仅读本机设置并报告配置问题，不发请求、不输出密钥。
2. 普通自检读取 `GET /models`，返回模型列表与 `model_listed`。列出模型不代表它支持图片或结构化输出。
3. `--vision` 读取列表后用两张合成色块验证图片与返回格式，可能产生一次推理费用。正确选出蓝色方块时 `vision_ok` 为真。可对照请求中的 `model` 和网关响应中的 `api.reported_model` 检查是否有别名映射。若列表端点返回 404、405 或 501，仍会尝试视觉测试。检查失败会返回非零退出码。

接口模式为 `auto` 时先尝试 `/responses`。只有出现路径不受支持一类的错误时，才改试一次同一网关的 `/chat/completions`。没有 SDK 自动重试。鉴权失败、限流、超时、模型不存在、拒答或不合法的输出均会停止。若网关明确不支持 JSON Schema，可先用 `api-check --vision --api-mode chat --api-format json_object` 验证兼容性，再将成功的组合写入 `.env`。

## inspect 如何控制调用量

```powershell
# 几何条件直接在本地计算
uv run --locked python -m team inspect ..\image\049_four.jpg --prompt "最左边的方块" --bin A

# 开放词汇会发送候选局部图和目标描述，可能产生费用
uv run --locked python -m team inspect ..\image\049_four.jpg --prompt "把印着犬类图案的方块放到 D 区"
```

| `--backend` | 行为 |
| --- | --- |
| `auto` | 默认。无提示、空工作区、明确编号或方位不调用模型。简单已知标签先用本地样本匹配，分类不确定、参考样本缺失或复杂语义才交给模型。 |
| `geometry` | 只返回几何候选，不接受提示。 |
| `local` | 使用本地样本与固定词表，始终不联网。 |
| `openai` | 跳过本地分类，使用模型或已校验的缓存结果。空工作区不会调用模型。 |

每条识别查询将所有候选的局部图、编号、中心像素和目标描述合并为一次请求。`plan` 会附带检测框，`verify` 仅发送必要局部图和观测信息。程序不发送整张原图、文件名或单块样本库。Astra 使用低推理强度，输出上限为 1024 tokens。普通识别不会先请求模型列表。

重复的目标描述、候选图像、几何信息及模型配置会命中 `.cache/selections/`。缓存只保存选择状态和编号，使用前会再次核验。加 `--refresh` 可跳过读取、重新推理。报告中的 `route` 标明本次处理路径，`api.requests` 记录推理端点请求次数（含失败后换接口的请求），`api.endpoint` 和 token 用量在可用时返回。

目的地可经 `--bin A/B/C/D` 指定，或使用“把…放到 B 区”和“Put … into bin B”等句式。仅有一个确定目标和一个明确目的地时生成预览。多目标查询可返回多个编号。未知编号、重复编号或目的地冲突会报错。

本地分类从 `*_single_*.jpg` 的文件名提取类别，排除查询图片本身，按中心的颜色和纹理直方图做近邻匹配。固定词表见 `team/grounding.py`。新图案、遮挡和光照变化仍可能导致误判。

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

测试使用模拟 HTTP 响应验证 OpenAI SDK 的请求及解析，不需要密钥。实拍回归测试在没有原始课程照片时会跳过。

开发参考包括 [模型说明](https://developers.openai.com/api/docs/models/gpt-6.3-astra)、[视觉输入](https://developers.openai.com/api/docs/guides/images-vision)和[结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs)。第三方网关的支持范围需要自行验证。
