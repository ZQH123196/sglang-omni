# FORK_CHANGES — my-deploy 自研改动总台账

> **现行唯一结论（2026-12-21，Item #73 无准入）**：Pro 6000 96GB TTS 默认 `C-2`（`examples/configs/moss_tts_local_96gb_dp2.yaml`：N=2、`mps: on` + `weight_share: on`、256/256、无自研 KV 准入，运行时等价纯上游 `d89c44619`）；无准入 Goodput **461.653 / 461.675 音频s/s**（全量/正常）、p95 **100.6s**、**0 跑飞**、**¥0.0103/万字**、VRAM **72,073 MiB（73.6%）**、启动 **45.2s**、KV token usage 峰 **0.71**；**`512/512` 禁上**（冒烟即 CUDA device-side assert，0/93 成功）。最新报告见 trans_app `docs/research/moss-tts-local-mps/pro6000-v2/results-noadmit-20261221.md`；旧含准入六组与历史实验仅作档案。

> 当前对齐上游基线：`main @ d89c44619`（2026-12-20 同步并核对；相对上一基线 `f014b0178` 上游前进 180 commits）。
> 本文件只放在仓库根目录，绝不放进上游 `docs/`。同步上游时按 `UPSTREAM_SYNC.md` 执行，并在完成后按本文 Section 3 清单复核。
> 历史准入专题档案见 [MOSS_TTS_ADMISSION_NOTES.md](MOSS_TTS_ADMISSION_NOTES.md)（历史/已取代；自研 KV 准入已于 2026-12-21 移除，仅作历史参考）。

## Section 1 模型能力对齐矩阵

行 = 生产 TTS 模型，列 = 部署层能力。每格必须写明「已支持 + 文件行号」或「刻意不启用 + 原因」，禁止留空。

| 能力 | moss_tts (v1.5 delay) | moss_tts_local (v1.5) | ming (Ming-3.0-tts-0.5B) | zonos (Zonos3-Mini) |
|---|---|---|---|---|
| KV 准入账本 | 已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复（`omni_scheduler.py` 与上游 `d89c44619` diff 为空） | 已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复（`moss_tts_local/request_builders.py` 已还原上游） | 不适用：已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复 | 不适用：已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复 |
| 超卖 AIMD | 已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复（已删 `speech_oversell.py` 与调度器接线） | 已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复 | 不适用：已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复 | 不适用：已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复 |
| max_running_requests 策略 | 已支持：已对齐 1024 / KV 池唯一闸门：prod `examples/configs/moss_tts_prod.yaml:14-19`（1024）；48G 档保留 8（`examples/configs/moss_tts_48gb.yaml:14`），32G/24G 沿用上游单进程配置 | 已支持：prod 已对齐 1024 / KV 池唯一闸门（`examples/configs/moss_tts_local_prod.yaml:6-19`）；96GB 默认冠军 C-2 为 256/256（`examples/configs/moss_tts_local_96gb_dp2.yaml:52`，Item #64/Item #68 六组实测峰值显存 70,185 MiB/71.7%、正常 Goodput 442.556 音频s/s、¥0.0106/万字（旧含准入历史）；Item #73 纯上游无准入严格固定变量实测 C-2 正常 Goodput 461.675 音频s/s（全量 461.653，较旧含准入 +4.0%/+4.3%）、峰值显存 72,073 MiB（73.6%）、p95 100.57s、0 跑飞、¥0.0103/万字、启动 45.2s、KV 0.71；C-2-512（512/512）冒烟即触发 CUDA device-side assert 不可用，256/256 为稳定安全甜点；C-2 vs C-3 严格同变量，vs A/B 及补测 A-256/B-256（单副本 256/256、preproc/voc 0.04/0.04、engine 0.60 / static 0.600、prefill 32768；正常 266.646/379.453）仍属跨档（残余 prefill 32768 vs 16384、engine 份额/static、KV 池、副本/MPS/ws 差异））；旧 `moss_tts_local_96gb_dp3.yaml`（N=3、1024/1024）已标 DEPRECATED 仅作参考；48G 档保留 8（`examples/configs/moss_tts_local_48gb.yaml:6-21`，与 moss_tts_48gb 一致，待云端复测） | 刻意不启用本地覆盖（沿用上游默认 32）：`sglang_omni/models/ming3_tts/config.py:73`；无本地 YAML 覆盖 | 刻意不启用本地覆盖（沿用上游默认 64）：`sglang_omni/models/zonos3/config.py:33,71`；无本地 YAML 覆盖 |
| cuda_graph_max_bs | 已支持：prod 显式 1024，与 max_running_requests 同值（`examples/configs/moss_tts_prod.yaml:15-18`）；48G/32G/24G 由上游默认跟随 max_running_requests（`sglang_omni/scheduling/generation_batch_policy.py:277-301,427-433`） | 已支持：prod 显式 1024（`moss_tts_local_prod.yaml:17-18`）；96GB 默认 dp2 显式 256，与 max_running_requests 同值（`moss_tts_local_96gb_dp2.yaml:52-53`）；旧 dp3 的 1024/1024 仅历史参考；源码校验要求 ≥ max_running_requests（`generation_batch_policy.py:427-433`），Item #64/Item #68 已测 256/256（C-2/C-3 严格同变量对照，C-2 冠军；A-256/B-256 单副本、prefill 32768，A-256 vs B-256 仅差 MPS）与 1024/1024（A/B，单副本、vocoder 0.180）；Item #73 无准入严格固定变量四组已测 256/256（C-2 461.653/461.675），512/512 冒烟触发 CUDA device-side assert 不可用；C-2 vs A/B 及 A-256/B-256 属跨档位（残余变量见 §1）；48G 默认 8 | 刻意不启用本地覆盖（沿用上游默认 32）：`sglang_omni/models/ming3_tts/config.py:74` | 刻意不启用本地覆盖（沿用上游默认 64）：`sglang_omni/models/zonos3/config.py:34,127` |
| default max_new_tokens | 已支持：7500：`sglang_omni/models/moss_tts/request_builders.py:50`；测试 `tests/unit_test/moss_tts/test_pipeline.py:1023` | 已支持：共用 7500：`sglang_omni/models/moss_tts_local/request_builders.py:26,202,414`；测试 `tests/unit_test/moss_tts_local/test_pipeline.py:1086` | 已支持（沿用上游）：DENSE_MAXIMUM_DECODE_STEPS=1000：`sglang_omni/models/ming3_tts/dense_prompt.py:39`；测试 `tests/unit_test/ming3_tts/test_ming3_dense_tts.py:150-160` | 已支持（沿用上游）：默认 2048：`sglang_omni/models/zonos3/config.py:67-72` |
| 31 语言白名单 | 已支持：`additional_speech_languages` 按模型卡补齐 22 种（含 Filipino，总 31 种）位于 `sglang_omni/models/moss_tts/config.py:172-202`；准入/语速估算已随 Item #69 移除，不再有本地检测/语速表 | 已支持：`additional_speech_languages` 补齐含 Filipino（`sglang_omni/models/moss_tts_local/config.py:93-118`）；HTTP 校验口径与 moss_tts 一致 | 不适用：Ming3 无 MOSS 语言白名单/校验，沿用上游 `Ming3TTSPipelineConfig`（`sglang_omni/models/ming3_tts/config.py:98`） | 不适用：Zonos3 无 MOSS 语言白名单/校验，沿用上游 `Zonos3PipelineConfig`（`sglang_omni/models/zonos3/config.py:100`） |
| 本地 Tokenizer 覆盖 | 已支持：`MOSS_TTS_AUDIO_TOKENIZER` 注入默认 codec（`sglang_omni/models/moss_tts/audio_tokenizer.py:57-60`），解析优先级见 `sglang_omni/models/moss_tts/stages.py:134-141`；`DEFAULT_MOSS_TTS_LOCAL_AUDIO_TOKENIZER` 保持静态 fallback，不读 env，local 的 env 覆盖在 `moss_tts_local/stages.py:234-265` | 已支持：YAML `audio_tokenizer_name_or_path`（`sglang_omni/models/moss_tts_local/config.py:136-150,220-223`）优先于 env `MOSS_TTS_LOCAL_AUDIO_TOKENIZER`（`moss_tts_local/stages.py:235-265`），再回退 processor config / 静态默认 | 刻意不启用：Ming3 自包含模型目录，无外部 tokenizer 覆盖字段；启动路径见 `start_tts.sh:182` | 刻意不启用：Zonos3 自包含模型目录，无 MOSS tokenizer 覆盖字段；启动路径见 `start_tts.sh:183` |
| 显存分档 YAML | 已支持：`moss_tts_prod.yaml`（80G+，`start_tts.sh:213-222`）、`moss_tts_48gb.yaml`（46G+）；32G/24G 用上游 YAML | 已支持：`moss_tts_local_96gb_dp2.yaml`（>=90000 MiB，`start_tts.sh:224-228`，N=2/256/256 冠军默认）、`moss_tts_local_prod.yaml`（>=80000 或未知回退）、`moss_tts_local_48gb.yaml`（>=46000）；旧 `moss_tts_local_96gb_dp3.yaml` 保留仅历史参考；其余回退上游 `moss_tts_local_non_streaming.yaml` | 刻意不启用：无本地 YAML，`start_tts.sh:235-237` 对 ming 返回内置默认；上游参数见 `ming3_tts/config.py:73-74` | 刻意不启用：无本地 YAML，`start_tts.sh:235-237` 对 zonos 返回内置默认；上游参数见 `zonos3/config.py:33-34,67-72` |
| vocoder stream_slots | 已支持：默认 32（`sglang_omni/models/moss_tts/stages.py:276`，`sglang_omni/models/moss_tts/streaming_vocoder.py:116`） | 刻意不启用对齐 32（保留 16）：`moss_tts_local/stages.py:392`、`moss_tts_local/streaming_vocoder.py:67`。无硬性 CUDA 限制，但 `CodecStreamSession` 状态池按 `2 × stream_slots` 行线性占显存（`sglang_omni/models/moss_tts/codec_session.py:31-42`）；生产配置全为非流式且 `vocoder_cuda_graph=false`，96GB vocoder 预算仅 0.04×96=3.84 GiB（实测约 2.9 GiB），未复测流式显存前不盲目对齐 32 | 刻意不启用：不适用，Ming 使用独立音频 vocoder（`sglang_omni/models/ming3_tts/streaming_vocoder.py:10,19`），无 MOSS `CodecStreamSession` 槽位 | 刻意不启用：不适用，Zonos3 使用独立流式 vocoder（`sglang_omni/models/zonos3/stages.py:144-181`，`stream_slots` 默认跟随 max_running_requests） |
| start_tts.sh 同步与端口 | 已支持：`TTS_MODELS` 默认 `moss_local`（`start_tts.sh:99`），moss_tts 同步模型 + `MOSS-Audio-Tokenizer`，端口从 `TTS_PORT_BASE` 顺序分配（`start_tts.sh:134,178-185,254-255,274-285,480-487,539-542`）；测试 `tests/test_start_tts_config_select.sh`、`tests/test_start_tts_model_sync.sh` | 已支持：同上，moss_local 同步模型 + `MOSS-Audio-Tokenizer-v2` 并 export `MOSS_TTS_LOCAL_AUDIO_TOKENIZER`（`start_tts.sh:181,224-233,254-255,274-285,484-487`）；pm2 进程名 `sglang-omni-moss-local`（`start_tts.sh:172`） | 已支持：`ming` 目录同步（`start_tts.sh:182,272-278`），pm2 进程名 `sglang-omni-ming`（`:173`），端口顺序分配（`:542`） | 已支持：`zonos` 目录同步（`start_tts.sh:183,272-278`），pm2 进程名 `sglang-omni-zonos`（`:174`），端口顺序分配（`:542`） |
| 单测 | 已支持：`tests/unit_test/moss_tts/test_pipeline.py`、`test_speech_languages.py`（31 语言白名单契约） | 已支持：`tests/unit_test/moss_tts_local/test_pipeline.py`（含 prod/dp3=1024 与 dp2=256 行数校验）、同目录 local 既有测试、shell 测试 `tests/test_start_tts_config_select.sh` / `tests/test_start_tts_model_sync.sh` | 已支持：`tests/unit_test/ming3_tts/test_ming3_dense_tts.py`（含 1000 step 上限测试） | 已支持（沿用上游）：`tests/unit_test/zonos3/`（无本地改动） |

> **96GB 默认配置实测锚点（2026-12-21，Item #64 + Item #68；历史含准入口径）**：生产逐段 `max_new_tokens` 520–1502、旧自研 KV 准入+AIMD 在线；六组全部 0 失败/0 0s 音频/0 retract/`verify-report FAIL_COUNT=0`。冠军为 C-2（N=2、mps on + weight_share、256/256）：启动 1m06s、Goodput 全量 443.913 / 正常 442.556 音频s/s、p50/p95/p99 76.1/104.0/112.9s、峰值显存 70,185 MiB（71.7%）、¥0.0106/万字。**变量口径**：C-2 vs C-3（N=3、256/256；正常 398.502、显存 84,079 MiB/85.9%）为严格同变量干净对照；Item #68 A-256/B-256（单副本 256/256、preproc/voc 0.04/0.04、engine 0.60 / static 0.600、prefill 32768；正常 266.646 / 379.453）中 A-256 vs B-256 仅差 MPS off/auto，但二者 vs C-2/C-3 仍残留 prefill 32768 vs 16384、engine 份额/static、KV 池与副本/MPS/ws 差异，**不能视为固定变量下纯 MPS/权重共享增益**；A/B 为单副本 colocated 1024/1024（vocoder 0.180、peak_running 603/621），与 C-2/C-3 跨档。**自研准入已于 2026-12-21 依 Item #69 双 PASS 移除，源码回归纯上游 `d89c44619` retract 恢复；以上为历史含准入基线；无准入实测见下段。** 完整证据见 trans_app `docs/research/moss-tts-local-mps/pro6000-v2/results-20261221.md`、`retract-probe-local/results-20261221.md` 与本地证据目录。

> **无准入实测锚点（2026-12-21，Item #73，纯上游 `d89c44619`）**：严格固定变量 `256/256`、preproc/vocoder 0.04、`max_prefill_tokens=16384`、`enable_metrics=true`；A-256/B-256/C-2/C-3 Goodput 全量/正常 = 360.726/297.390、405.252/400.182、461.653/461.675、442.856/438.320，四组均 0 失败/0 0s/0 retract。C-2 仍冠军，较旧含准入 +4.0%/+4.3%，p95 100.57s、0 跑飞、峰值显存 72,073 MiB（73.6%）、启动 45.2s、KV 0.71、¥0.0103/万字；**C-2-512（512/512）冒烟即触发 CUDA device-side assert（indexSelectSmallIndex），不可用；256/256 为当前稳定安全甜点**。完整结果见 trans_app `docs/research/moss-tts-local-mps/pro6000-v2/results-noadmit-20261221.md`。

## 上游同步记录（2026-12-20，f014b0178 → d89c44619）

- 上游 180 commits；合并无文本冲突。上游未修复 `pyproject.toml` 中 flashinfer 0.7.4 与 firered-tts3 的 `nvidia-cudnn-frontend` 冲突，也未约束 `humming-kernels[cu13]`，两条 `override-dependencies` 仍必需；已按新 pyproject 重生成 `uv.lock` 并把 `uv.lock` 的 356 包解析结果纳入提交。
- 上游相关变化：`7957639e3`/`eb90d3504` 增加 MOSS-TTS/local XPU 支持（XPU 默认 eager；不影响 NVIDIA 生产路径与 1024/CUDA Graph 配置）；`fc5577b44` 增加 Zonos3-Small/chat；`1af93ac14` 调整早期请求构建计数；`b8427189d`/`b95103aca`/`d0c492326` 收紧 lint 与文档注释风格。2026-12-21 依 Item #69 移除自研准入后，`speech_budget.py`/`speech_oversell.py` 与调度器准入钩子已不存在，原上游风格豁免项失效。
- 上游 `post_prefill` 的 `is_prefill_only` 早返回仍未改；0s 音频复测项保留。上游 `moss_tts_local/stages.py` 默认 `stream_slots=16` 仍未变，本地保持 16 的理由见 Section 1。
- 重放后检查：调度器与上游 `d89c44619` diff 为空；与上游差异仅保留部署/语言白名单/tokenizer/7500 默认等；`git diff --name-status main..my-deploy` 与本文件 Section 2 一致（27 个文件）。

## Section 2 相对上游全量改动台账

逐文件列出 `git diff --name-status main..my-deploy` 的全部文件与可移除条件。同步完成后差异文件名必须与本表 100% 一致。

| 文件 | 改动摘要 | 可移除条件 |
|---|---|---|
| `.gitignore` | 移除 `uv.lock` 忽略项，使部署锁定文件入库 | 与 `uv.lock` 一并移除（上游改为提交 lock 或部署不再用 `--frozen`） |
| `FORK_CHANGES.md` | 本统一台账（模型矩阵、差异台账、强制清单） | 部署层取消 fork 时随全部自有文档移除 |
| `MOSS_TTS_ADMISSION_NOTES.md` | 历史档案：原准入专题细则（账本、超卖、语言/标定、进程内接线与历史记录）；2026-12-21 已移除自研准入 | 确认无引用后可归档或移除 |
| `UPSTREAM_SYNC.md` | 唯一上游同步 SOP（含本台账核对步骤） | 部署层取消 fork 或改用他处流程手册 |
| `bench_model_io.sh` | 模型盘 O_DIRECT I/O 诊断脚本（运维排查用，无代码引用） | 不再需要模型盘诊断时删除 |
| `ecosystem.config.cjs` | pm2 托管配置，读取 `start_tts.sh` 导出的环境变量与固定端口 | 替换 pm2 启动方式时与 `start_tts.sh` 一并移除 |
| `examples/configs/moss_tts_48gb.yaml` | MOSS-TTS 48GB 显存档（gpu 0.60、max_running=8） | 上游提供等效 48GB 分档或该硬件档下线 |
| `examples/configs/moss_tts_local_48gb.yaml` | MOSS-TTS Local 48GB 非流式档（mps off、max_running=8） | 同上，需先完成 48GB 云端复测 |
| `examples/configs/moss_tts_local_96gb_dp2.yaml` | Pro 6000 96GB 默认生产配置：Item #64（旧含准入）与 Item #73（纯上游无准入 461.653/461.675 冠军）均确认 C-2（N=2、weight_share、mps on、256/256、KV 131072/副本）；512/512 在无准入触发 CUDA assert 不可用 | 上游提供等效多副本 YAML 或该硬件档/拓扑被新实测取代 |
| `examples/configs/moss_tts_local_96gb_dp3.yaml` | 旧 Pro 6000 96GB 布局历史参考（N=3、weight_share、mps on、1024/1024；已 DEPRECATED，不再默认选中） | 上游提供等效多副本 YAML 或该部署拓扑下线；当前默认见 dp2 |
| `examples/configs/moss_tts_local_prod.yaml` | MOSS-TTS Local 80G+ 非流式档（max_running/cuda_graph_max_bs=1024） | 上游提供等效生产档或该硬件档下线 |
| `examples/configs/moss_tts_prod.yaml` | MOSS-TTS 生产档（gpu 0.60、max_running=1024、cuda_graph_max_bs=1024） | 上游默认与部署口径一致后移除 |
| `pyproject.toml` | 两条 `override-dependencies` 补丁：`nvidia-cudnn-frontend>=1.32.0`（flashinfer 与 firered extra 冲突）、`humming-kernels[cu13]==0.1.20`（CUDA 工具链混装） | 上游修复依赖冲突/升级 humming-kernels 并重新生成锁后可删除对应行 |
| `sglang-omni-准入-handoff.md` | 2026-08 历史 handoff 存档（内容已过期；准入已于 2026-12-21 移除，仅历史参考） | 确认无外部引用后删除 |
| `sglang_omni/models/moss_tts/audio_tokenizer.py` | `DEFAULT_MOSS_TTS_AUDIO_TOKENIZER` 支持 `MOSS_TTS_AUDIO_TOKENIZER` env 注入；`DEFAULT_MOSS_TTS_LOCAL_AUDIO_TOKENIZER` 保持静态 fallback（local env 覆盖在 local/stages.py，不是死路径） | 上游原生支持按部署路径覆盖 codec 权重时移除 env 补丁 |
| `sglang_omni/models/moss_tts/config.py` | `additional_speech_languages` 按模型卡补齐 22 种（总 31 种，含 Filipino）；准入移除后仍保留语言 whitelist 口径 | 上游补齐相同语言表后删除 |
| `sglang_omni/models/moss_tts/request_builders.py` | 仅保留 `MOSS_TTS_DEFAULT_MAX_NEW_TOKENS=7500`；准入估算/标定/语言检测钩子已随 Item #69 移除 | 上游默认改为 7500 时删除 |
| `sglang_omni/models/moss_tts_local/config.py` | `additional_speech_languages` 补 Filipino；新增 `audio_tokenizer_name_or_path` 覆盖字段并校验非空 | 上游补齐同字段后删除 |
| `sglang_omni/models/moss_tts_local/stages.py` | 读 `MOSS_TTS_LOCAL_AUDIO_TOKENIZER` 注入 processor；`resolve_audio_tokenizer_model_path` 回退静态默认 | 上游原生支持 local tokenizer 覆盖后删除 |
| `start_tts.sh` | 部署启动脚本：代码对齐 my-deploy、依赖 `uv sync --frozen`、按显存选 YAML、并发增量 rsync、多模型 pm2 端口分配；默认 `moss_local` | 部署方式替换为容器/其他入口后与 `ecosystem.config.cjs` 一并移除 |
| `tests/test_start_tts_config_select.sh` | 显存分档/显式 CONFIG 覆盖/默认 `moss_local` 选择测试 | 与 `start_tts.sh` 同步移除 |
| `tests/test_start_tts_model_sync.sh` | rsync 并发增量、幂等、失败即停、默认 `moss_local` 同步测试 | 与 `start_tts.sh` 同步移除 |
| `tests/unit_test/ming3_tts/test_ming3_dense_tts.py` | 增加 DENSE_MAXIMUM_DECODE_STEPS=1000 与 200 token 段落在上下文内的回归断言 | 上游已有等价测试后删除 |
| `tests/unit_test/moss_tts/test_pipeline.py` | 断言默认 max_new_tokens 改为 7500 | 与 7500 默认值同进同退 |
| `tests/unit_test/moss_tts/test_speech_languages.py` | 31 语言白名单契约：两个 MOSS checkpoint 均通过 `additional_speech_languages` 接受模型卡语言（含 Filipino）；已剥离 speech_budget 引用 | 与语言白名单同进同退 |
| `tests/unit_test/moss_tts_local/test_pipeline.py` | 默认 7500、local tokenizer 覆盖优先级、生产 YAML（prod/dp3=1024、dp2=256、48gb=8）行数校验；准入估算/回喂用例已移除 | 与 local 适配同进同退 |
| `uv.lock` | 提交完整 uv 锁定依赖（配合 `uv sync --frozen`）；已按上游 d89c44619 的 pyproject 重生成 | 上游提交锁或部署取消 `--frozen` 时与 `.gitignore` 同步移除 |

> 注：上游文件 `docs/cookbook/moss_tts_local.md` 已还原为上游版本，本地新增说明已迁入本文附录。自研 KV 准入所有源码/单测已于 2026-12-21 移除，相关历史见 `MOSS_TTS_ADMISSION_NOTES.md` 与 trans_app `docs/research/moss-tts-local-mps/retract-probe-local/results-20261221.md`。

## Section 3 两张强制核对清单

### ① 新增/切换生产模型清单

1. **准入现状**：自研 KV 准入/超卖已于 2026-12-21 依 Item #69 双 PASS 移除，`omni_scheduler.py` 与上游 `d89c44619` diff 为空，回归纯上游 `retract` 恢复；若未来重新引入准入，历史设计见 `MOSS_TTS_ADMISSION_NOTES.md`（仅档案），并须重新做云端双形态探针验证。
2. **请求构建字段**：`build_sglang_*_request` 不再写 `_moss_speech_frames`；语言参数按上游语义透传；两个 MOSS checkpoint 的 `additional_speech_languages` 必须保持 31 语言口径（含 Filipino）；默认 `max_new_tokens=7500` 由 `moss_tts/request_builders.py` 常量提供。
3. **并发与图策略**：当前 Pro 6000 96GB 默认 256/256（Item #64 旧含准入冠军 C-2 与 Item #73 纯上游无准入 C-2 461.653/461.675 实测确认；**512/512 在上游 `d89c44619` 触发 CUDA device-side assert 不可用**）；若调整并发，`cuda_graph_max_bs` 必须始终 >= `max_running_requests`（源码启动校验 `generation_batch_policy.py:427-433`），并重新云端生产向复测；历史 1024/1024 对应默认 68 个 decode/frame-decode bucket，10 月配置曾因高并发瓶颈回退，不能仅凭配置放大。
4. **配置与显存分档**：新增/修改 `examples/configs/<model>_*.yaml` 并同步 `start_tts.sh` 的 `model_config_path` 分支、默认 `TTS_MODELS`、同步目录与 tokenizer 环境变量；在 `tests/test_start_tts_config_select.sh` / `test_start_tts_model_sync.sh` 补测试。
5. **语言与默认生成上限**：新增语言必须同批补两个 MOSS checkpoint 的 `additional_speech_languages` 白名单；确认默认 `max_new_tokens` 与模型帧率/时长上限一致（MOSS 家族当前 7500）。
6. **台账与文档**：更新本节上方 Section 1 矩阵对应行（填「已支持 + 文件行号」或「刻意不启用 + 原因」）、Section 2 文件表、`MOSS_TTS_ADMISSION_NOTES.md`（仅历史档案）与 `trans_app/README.md §17` 指针；补齐单测后按项目约定跑 pytest 与 shell 测试。
7. **云端复测**：任何并发/CUDA Graph/显存分档变化或新一轮性能评估都要在目标卡上重测生产向并发，旧实测数据不得复用；256/256 为当前稳定安全甜点，禁止直接放宽到 512/512。

### ② 上游同步核对清单

1. 按 `UPSTREAM_SYNC.md` 第 0–3 步完成压缩/快进/预检/重放，确认 `git log --oneline main..my-deploy` 为单提交且 `git status --short` 为空。
2. 运行 AST 静态校验（语法、交叉引用、依赖符号），并按 `UPSTREAM_SYNC.md` 第 4 步核对差异（调度器当前应与上游一致，无本地准入 hook）。
3. 逐项核对上游新增提交是否触及：`pyproject.toml` 依赖 override、`moss_tts` / `moss_tts_local`、MPS/DP、`generation_batch_policy` 的 CUDA Graph 校验、vocoder；行为变化或冲突解决记入本文件台账。
4. 运行 `git diff --name-status main..my-deploy`，与本文 Section 2 文件表逐行比对必须 100% 一致；新增/删除文件同步更新台账与 Section 1 行号。
5. 更新本文顶部元信息头的上游基线 SHA 与核对日期，核对 Section 1 所有文件行号仍指向正确位置。
6. 运行相关测试：moss_tts / moss_tts_local 单测（含 `test_speech_languages.py`）、`tests/test_start_tts_config_select.sh`、`tests/test_start_tts_model_sync.sh`、YAML 合法性、`git diff --check`；主仓运行 `node scripts/check-docs-index.mjs`。
7. 最后更新 `trans_app` 子模块指针指向新 `my-deploy` 提交并单独提交；未经确认不得 push 远端。

## 附录 A 从上游 cookbook 迁出的本地说明

以下内容原先加在 `docs/cookbook/moss_tts_local.md`（上游文件），现迁到本台账：

- 非流式 48GB、生产 80GB 与 96GB 多副本配置分别位于 `examples/configs/moss_tts_local_48gb.yaml`、`examples/configs/moss_tts_local_prod.yaml`、`examples/configs/moss_tts_local_96gb_dp2.yaml`（冠军默认；旧 `96gb_dp3.yaml` 已标 DEPRECATED 仅历史参考）；均设 `vocoder_cuda_graph: false`，并发策略见 Section 1。48GB 布局 `mps: 'off'`；96GB 默认布局使用 2 个 pipeline 副本、`mps: 'on'`、`weight_share: 'on'`、`max_running_requests=256`、`cuda_graph_max_bs=256`。
- 部分镜像中 checkpoint 的 `processor.model_config.audio_tokenizer_name_or_path` 默认指向旧 tokenizer 名。无需改 checkpoint：设 `MOSS_TTS_LOCAL_AUDIO_TOKENIZER` 为本地目录或 repo id，或在 pipeline YAML 设 `audio_tokenizer_name_or_path`。优先级为 YAML > 环境变量 > processor config；内置默认仍为 `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`。

## 附录 B 云端实测结论与剩余复测项（Pro 6000 / 96GB 等）

- **已实测（Item #64 + Item #68，2026-12-21；含旧准入口径）**：A/B 1024/1024（vocoder 0.180）、C-2/C-3 256/256（preproc/voc 0.04/0.04）与 A-256/B-256 补测（单副本 256/256、preproc/voc 0.04/0.04、engine 0.60 / static 0.600、prefill 32768；正常 266.646/379.453）六组均 0 失败/0 0s 音频/0 retract、`verify-report FAIL_COUNT=0`；C-2 vs C-3 为严格同变量干净对照（C-2 正常 Goodput 442.556、峰值显存 70,185 MiB/71.7% 胜出），因此 96GB 默认切为 `moss_tts_local_96gb_dp2.yaml`；A-256 vs B-256 是仅差 MPS off/auto 的单变量对照，但 A-256/B-256 vs C-2/C-3 仍残留 prefill（32768 vs 16384）、engine 份额/static、KV 池与副本/MPS/ws 差异，C-2 vs A/B 亦跨档，不能视为纯 MPS/权重共享增益。上述六组均在旧自研准入启用下完成；准入已于 2026-12-21 依 Item #69 双 PASS 移除，纯上游 `d89c44619` 无准入 N=1/C-2 retract 双 PASS 见 trans_app `docs/research/moss-tts-local-mps/retract-probe-local/results-20261221.md`；无准入性能实测见下方 Item #73。
- **Item #73 无准入严格固定变量实测（2026-12-21，纯上游 `d89c44619`）**：全部 `256/256`、preproc/voc 0.04、`max_prefill_tokens=16384`；A-256/B-256/C-2/C-3 Goodput 全量/正常 = 360.726/297.390、405.252/400.182、461.653/461.675、442.856/438.320，四组均 0 失败/0 0s/0 retract。C-2 仍冠军（较旧含准入 +4.0%/+4.3%），p95 100.57s、0 跑飞、峰值显存 72,073 MiB（73.6%）、启动 45.2s、KV 0.71、¥0.0103/万字；**C-2-512（512/512）冒烟即触发 CUDA device-side assert（indexSelectSmallIndex）不可用，256/256 为当前稳定安全甜点**。详见 trans_app `docs/research/moss-tts-local-mps/pro6000-v2/results-noadmit-20261221.md`。
- **Item #69 纯上游无准入验证（2026-12-21）**：N=1 `retract=26`、C-2 `retract=20`，双形态 128/128 HTTP 200、0 异常/0 Traceback/0 0s、`/metrics` 归零，`check_probe=PASS`；据此按主人拍板移除自研 KV 准入。
- 高并发长文本 0s 音频（上游 `post_prefill` 的 `is_prefill_only` 早返回仍存在）：纯上游 480s 探针未复现，保持回归观察；若未来上游行为变化或改并发/配置需复测。
- 48GB 档 `max_running_requests=8` 与 local `stream_slots=16`：未在本次 96GB 复测范围；确认是否放大/对齐 32前先测流式 vocoder 显存。
