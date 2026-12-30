# FORK_CHANGES — my-deploy 自研改动总台账

> **现行结论（2026-12-26，Item #157 极简 KV 98% 准入）**：Pro 6000 96GB TTS 默认 `C-2`（`examples/configs/moss_tts_local_96gb_dp2.yaml`：N=2、`mps: on` + `weight_share: on`、256/256）；**2026-12-26 起 MOSS-TTS Local 工厂默认启用调度层极简 KV 98% 准入**（实时 KV token usage >=0.98 且仍有运行请求时暂停放行新 prefill，等待请求留在 waiting_queue，运行中请求继续 decode，回落后自动恢复，running=0 强制放行防死锁，chunked_req 绕过；不拒绝请求；可用 `factory.kv_admission_token_usage_threshold` 或 env `SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD` 覆盖，设 `1.0`/`none`/`off` 关闭）。该闸门是新的极简放行闸门，不同于 2026-12-21 依 Item #69 移除的旧预测式准入账本/AIMD；**云端双形态探针验证尚未执行（本任务禁止云端 GPU 费用），待主人决定是否补跑或豁免，当前不得视为已验证**。以下 2026-12-21 Item #73 无准入实测是当时基线（未启用新闸门）：Goodput **461.653 / 461.675 音频s/s**（全量/正常）、p95 **100.6s**、**0 跑飞**、**¥0.0103/万字**、VRAM **72,073 MiB（73.6%）**、启动 **45.2s**、KV token usage 峰 **0.71**；**`512/512` 禁上**（冒烟即 CUDA device-side assert，0/93 成功）；最新无准入报告见 trans_app `docs/research/moss-tts-local-mps/pro6000-v2/results-noadmit-20261221.md`，旧含准入六组与历史实验仅作档案。

> 当前对齐上游基线：`main @ d89c44619`（2026-12-20 同步并核对；相对上一基线 `f014b0178` 上游前进 180 commits）。
> 本文件只放在仓库根目录，绝不放进上游 `docs/`。同步上游时按 `UPSTREAM_SYNC.md` 执行，并在完成后按本文 Section 3 清单复核。
> 历史准入专题档案见 [MOSS_TTS_ADMISSION_NOTES.md](MOSS_TTS_ADMISSION_NOTES.md)（历史/已取代；旧账本式自研 KV 准入已于 2026-12-21 移除，仅作历史参考；2026-12-26 新增的极简 98% 放行闸门由本文 Section 1/3 记录，不写入该历史档案）。

## Section 1 模型能力对齐矩阵

行 = 生产 TTS 模型，列 = 部署层能力。每格必须写明「已支持 + 文件行号」或「刻意不启用 + 原因」，禁止留空。

| 能力 | moss_tts (v1.5 delay) | moss_tts_local (v1.5) | ming (Ming-3.0-tts-0.5B) | zonos (Zonos3-Mini) |
|---|---|---|---|---|
| KV 准入/账本 | 旧账本式自研准入已于 2026-12-21 依 Item #69 双 PASS 移除；调度器支持可选极简 KV 98% 放行闸门，但 moss_tts 默认关闭（`OmniScheduler` 构造默认 `kv_admission_token_usage_threshold=None`，`sglang_omni/scheduling/omni_scheduler.py:193-243,568,613,3548-3629`；可用 env `SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD` 显式启用/覆盖；非旧账本） | 2026-12-26 起默认启用新的调度层极简 KV 98% 放行闸门（非旧账本）：实时来源 `pool_stats_observer.get_pool_stats().get_max_pool_usage()`，>=0.98 且存在运行请求时暂停放行新 prefill（等待请求留在 waiting_queue），运行中继续 decode，回落后自动恢复，running=0 强制放行防死锁，chunked 绕过，observer 缺失/异常安全放行并限频告警；工厂默认 0.98（`sglang_omni/models/moss_tts_local/stages.py:58,355-371`、`engine_builder.py:73,80,256-258`），dp2 显式 0.98（`examples/configs/moss_tts_local_96gb_dp2.yaml:46-52`），prod/48gb/dp3 继承默认并在注释标注设 1.0 可关闭；可用 `factory.kv_admission_token_usage_threshold` 或 env 覆盖/关闭；旧复杂账本已于 2026-12-21 依 Item #69 移除（`request_builders.py` 已还原）。**云端双形态探针验证尚未执行，待主人决定补跑或豁免** | 不适用：旧账本已移除；调度器极简闸门默认关闭（OmniScheduler 构造默认 threshold=None），仅显式配置/env 启用 | 不适用：旧账本已移除且极简闸门默认关闭（仅显式配置/env 启用） |
| 超卖 AIMD | 已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复（已删 `speech_oversell.py` 与调度器接线） | 已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复 | 不适用：已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复 | 不适用：已于 2026-12-21 依 Item #69 双 PASS 移除，回归纯上游 `retract` 恢复 |
| max_running_requests 策略 | 已支持：已对齐 1024 并发（并默认关闭极简 KV 闸门，见上行）：prod `examples/configs/moss_tts_prod.yaml:14-19`（1024）；48G 档保留 8（`examples/configs/moss_tts_48gb.yaml:14`），32G/24G 沿用上游单进程配置 | 已支持：prod 仅作显式覆盖且已对齐 1024 并发并默认启用极简 KV 98% 放行闸门（`examples/configs/moss_tts_local_prod.yaml:7-20`）；80GB+ / 96GB 默认锁定冠军 C-2 为 256/256（`examples/configs/moss_tts_local_96gb_dp2.yaml:58`，Item #64/Item #68 六组实测峰值显存 70,185 MiB/71.7%、正常 Goodput 442.556 音频s/s、¥0.0106/万字（旧含准入历史）；Item #73 纯上游无准入严格固定变量实测 C-2 正常 Goodput 461.675 音频s/s（全量 461.653，较旧含准入 +4.0%/+4.3%）、峰值显存 72,073 MiB（73.6%）、p95 100.57s、0 跑飞、¥0.0103/万字、启动 45.2s、KV 0.71；C-2-512（512/512）冒烟即触发 CUDA device-side assert 不可用，256/256 为稳定安全甜点；C-2 vs C-3 严格同变量，vs A/B 及补测 A-256/B-256（单副本 256/256、preproc/voc 0.04/0.04、engine 0.60 / static 0.600、prefill 32768；正常 266.646/379.453）仍属跨档（残余 prefill 32768 vs 16384、engine 份额/static、KV 池、副本/MPS/ws 差异））；旧 `moss_tts_local_96gb_dp3.yaml`（N=3、1024/1024）已标 DEPRECATED 仅作参考；48G 档保留 8（`examples/configs/moss_tts_local_48gb.yaml:6-9,22`，与 moss_tts_48gb 一致，待云端复测） | 刻意不启用本地覆盖（沿用上游默认 32）：`sglang_omni/models/ming3_tts/config.py:73`；无本地 YAML 覆盖 | 刻意不启用本地覆盖（沿用上游默认 64）：`sglang_omni/models/zonos3/config.py:33,71`；无本地 YAML 覆盖 |
| cuda_graph_max_bs | 已支持：prod 显式 1024，与 max_running_requests 同值（`examples/configs/moss_tts_prod.yaml:15-18`）；48G/32G/24G 由上游默认跟随 max_running_requests（`sglang_omni/scheduling/generation_batch_policy.py:277-301,427-433`） | 已支持：prod 仅作显式覆盖且显式 1024（`moss_tts_local_prod.yaml:18-19`）；80GB+ / 96GB 默认 dp2 显式 256，与 max_running_requests 同值（`moss_tts_local_96gb_dp2.yaml:58-59`）；旧 dp3 的 1024/1024 仅历史参考；源码校验要求 ≥ max_running_requests（`generation_batch_policy.py:427-433`），Item #64/Item #68 已测 256/256（C-2/C-3 严格同变量对照，C-2 冠军；A-256/B-256 单副本、prefill 32768，A-256 vs B-256 仅差 MPS）与 1024/1024（A/B，单副本、vocoder 0.180）；Item #73 无准入严格固定变量四组已测 256/256（C-2 461.653/461.675），512/512 冒烟触发 CUDA device-side assert 不可用；C-2 vs A/B 及 A-256/B-256 属跨档位（残余变量见 §1）；48G 默认 8 | 刻意不启用本地覆盖（沿用上游默认 32）：`sglang_omni/models/ming3_tts/config.py:74` | 刻意不启用本地覆盖（沿用上游默认 64）：`sglang_omni/models/zonos3/config.py:34,127` |
| default max_new_tokens | 已支持：7500：`sglang_omni/models/moss_tts/request_builders.py:56`；测试 `tests/unit_test/moss_tts/test_pipeline.py:1023` | 已支持：共用 7500：`sglang_omni/models/moss_tts_local/request_builders.py:32,209,536`；测试 `tests/unit_test/moss_tts_local/test_pipeline.py:1090` | 已支持（沿用上游）：DENSE_MAXIMUM_DECODE_STEPS=1000：`sglang_omni/models/ming3_tts/dense_prompt.py:39`；测试 `tests/unit_test/ming3_tts/test_ming3_dense_tts.py:150-160` | 已支持（沿用上游）：默认 2048：`sglang_omni/models/zonos3/config.py:67-72` |
| 续写模式/前缀裁剪 | 已支持：`ref_audio` 与非空 `ref_text` 同时存在时默认续写，可选 `mode`（continuation/generation）覆盖，显式续写缺引用或非法 mode 报参数错（`sglang_omni/models/moss_tts/continuation.py`、`request_builders.py`、`serve/speech_service.py`、`serve/protocol.py`）；整段/流式声码器按前缀帧裁剪参考音频（`vocoder.py`、`streaming_vocoder.py`） | 已支持：与 moss_tts 共用续写模式规则与前缀裁剪，local processor/runner/vocoder 接线在 `moss_tts_local/request_builders.py`、`model_runner.py`、`streaming_vocoder.py`、`payload_types.py`；测试见 `tests/unit_test/moss_tts_local/test_continuation.py` 等 | 不适用：Ming3 无 MOSS 续写协议/引用音频字段 | 不适用：Zonos3 无 MOSS 续写协议/引用音频字段 |
| 31 语言白名单 | 已支持：`additional_speech_languages` 按模型卡补齐 22 种（含 Filipino，总 31 种）位于 `sglang_omni/models/moss_tts/config.py:172-202`；准入/语速估算已随 Item #69 移除，不再有本地检测/语速表 | 已支持：`additional_speech_languages` 补齐含 Filipino（`sglang_omni/models/moss_tts_local/config.py:93-118`）；HTTP 校验口径与 moss_tts 一致 | 不适用：Ming3 无 MOSS 语言白名单/校验，沿用上游 `Ming3TTSPipelineConfig`（`sglang_omni/models/ming3_tts/config.py:98`） | 不适用：Zonos3 无 MOSS 语言白名单/校验，沿用上游 `Zonos3PipelineConfig`（`sglang_omni/models/zonos3/config.py:100`） |
| 本地 Tokenizer 覆盖 | 已支持：`MOSS_TTS_AUDIO_TOKENIZER` 注入默认 codec（`sglang_omni/models/moss_tts/audio_tokenizer.py:57-60`），解析优先级见 `sglang_omni/models/moss_tts/stages.py:134-141`；`DEFAULT_MOSS_TTS_LOCAL_AUDIO_TOKENIZER` 保持静态 fallback，不读 env，local 的 env 覆盖在 `moss_tts_local/stages.py:231-266` | 已支持：YAML `audio_tokenizer_name_or_path`（`sglang_omni/models/moss_tts_local/config.py:136-150,220-223`）优先于 env `MOSS_TTS_LOCAL_AUDIO_TOKENIZER`（`moss_tts_local/stages.py:231-266`），再回退 processor config / 静态默认 | 刻意不启用：Ming3 自包含模型目录，无外部 tokenizer 覆盖字段；启动路径见 `start_tts.sh:194` | 刻意不启用：Zonos3 自包含模型目录，无 MOSS tokenizer 覆盖字段；启动路径见 `start_tts.sh:195` |
| 显存分档 YAML | 已支持：`moss_tts_prod.yaml`（80G+，`start_tts.sh:225-235`）、`moss_tts_48gb.yaml`（46G+）；32G/24G 用上游 YAML | 已支持：`moss_tts_local_96gb_dp2.yaml`（>=78000 MiB（80GB+，含 A100-80GB）或显存未知回退，`start_tts.sh:236-246`，N=2/256/256 锁定默认）、`moss_tts_local_prod.yaml`（仅显式 CONFIG / CONFIG_MOSS_LOCAL 覆盖，不再自动选中）、`moss_tts_local_48gb.yaml`（>=46000）；旧 `moss_tts_local_96gb_dp3.yaml` 保留仅历史参考；其余回退上游 `moss_tts_local_non_streaming.yaml` | 刻意不启用：无本地 YAML，`start_tts.sh:247-251` 对 ming 返回内置默认；上游参数见 `ming3_tts/config.py:73-74` | 刻意不启用：无本地 YAML，`start_tts.sh:247-251` 对 zonos 返回内置默认；上游参数见 `zonos3/config.py:33-34,67-72` |
| vocoder stream_slots | 已支持：默认 32（`sglang_omni/models/moss_tts/stages.py:276`，`sglang_omni/models/moss_tts/streaming_vocoder.py:116`） | 刻意不启用对齐 32（保留 16）：`moss_tts_local/stages.py:397`、`moss_tts_local/streaming_vocoder.py:76`。无硬性 CUDA 限制，但 `CodecStreamSession` 状态池按 `2 × stream_slots` 行线性占显存（`sglang_omni/models/moss_tts/codec_session.py:31-42`）；生产配置全为非流式且 `vocoder_cuda_graph=false`，96GB vocoder 预算仅 0.04×96=3.84 GiB（实测约 2.9 GiB），未复测流式显存前不盲目对齐 32 | 刻意不启用：不适用，Ming 使用独立音频 vocoder（`sglang_omni/models/ming3_tts/streaming_vocoder.py:10,19`），无 MOSS `CodecStreamSession` 槽位 | 刻意不启用：不适用，Zonos3 使用独立流式 vocoder（`sglang_omni/models/zonos3/stages.py:144-181`，`stream_slots` 默认跟随 max_running_requests） |
| start_tts.sh 同步与端口 | 已支持：`TTS_MODELS` 默认 `moss_local`（`start_tts.sh:109`），moss_tts 同步模型 + `MOSS-Audio-Tokenizer`，端口从 `TTS_PORT_BASE` 顺序分配（`start_tts.sh:144,181-197,266-305,578-592,1174-1206`）；共享前置/快启路径支持 `PREP_ONLY=1`、`SKIP_CODE_SYNC=1`、`SKIP_MODEL_SYNC_IF_MATCH=1` 与 uv 缓存关键包快检（按当前 Python marker 校验 archive-v0 解包 dist-info、.whl 或有效缓存链接，排除 .msgpack/.http 元数据；`start_tts.sh:162-164,330-412,611-901,1112-1121`）；env 说明含 `SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD`（`:18`）与 `UV_DEFAULT_INDEX`（`:21`）；测试 `tests/test_start_tts_config_select.sh`、`tests/test_start_tts_model_sync.sh`、`tests/test_start_tts_hardening.sh` | 已支持：同上，moss_local 同步模型 + `MOSS-Audio-Tokenizer-v2` 并 export `MOSS_TTS_LOCAL_AUDIO_TOKENIZER`（`start_tts.sh:193,236-246,266-305,583-588`）；pm2 进程名 `sglang-omni-moss-local`（`start_tts.sh:184`）；共享前置/快启同上 | 已支持：`ming` 目录同步（`start_tts.sh:194,296-305`），pm2 进程名 `sglang-omni-ming`（`:185`），端口顺序分配（`:1185`） | 已支持：`zonos` 目录同步（`start_tts.sh:195,296-305`），pm2 进程名 `sglang-omni-zonos`（`:186`），端口顺序分配（`:1185`） |
| 单测 | 已支持：`tests/unit_test/moss_tts/test_pipeline.py`、`test_speech_languages.py`（31 语言白名单契约）、`test_continuation.py` / `test_streaming_vocoder.py`（续写模式与前缀裁剪） | 已支持：`tests/unit_test/moss_tts_local/test_pipeline.py`（含 prod/dp3=1024 与 dp2=256 行数校验、KV 准入阈值配置校验）、同目录 local 续写/声码器既有测试、`tests/unit_test/scheduling/test_kv_admission_gate.py`（极简 KV 准入）、`tests/unit_test/pipeline/test_scheduler.py`（真实 KV pool usage）、shell 测试 `tests/test_start_tts_config_select.sh` / `tests/test_start_tts_hardening.sh` / `tests/test_start_tts_model_sync.sh` | 已支持：`tests/unit_test/ming3_tts/test_ming3_dense_tts.py`（含 1000 step 上限测试） | 已支持（沿用上游）：`tests/unit_test/zonos3/`（无本地改动） |

> **96GB 默认配置实测锚点（2026-12-21，Item #64 + Item #68；历史含准入口径）**：生产逐段 `max_new_tokens` 520–1502、旧自研 KV 准入+AIMD 在线；六组全部 0 失败/0 0s 音频/0 retract/`verify-report FAIL_COUNT=0`。冠军为 C-2（N=2、mps on + weight_share、256/256）：启动 1m06s、Goodput 全量 443.913 / 正常 442.556 音频s/s、p50/p95/p99 76.1/104.0/112.9s、峰值显存 70,185 MiB（71.7%）、¥0.0106/万字。**变量口径**：C-2 vs C-3（N=3、256/256；正常 398.502、显存 84,079 MiB/85.9%）为严格同变量干净对照；Item #68 A-256/B-256（单副本 256/256、preproc/voc 0.04/0.04、engine 0.60 / static 0.600、prefill 32768；正常 266.646 / 379.453）中 A-256 vs B-256 仅差 MPS off/auto，但二者 vs C-2/C-3 仍残留 prefill 32768 vs 16384、engine 份额/static、KV 池与副本/MPS/ws 差异，**不能视为固定变量下纯 MPS/权重共享增益**；A/B 为单副本 colocated 1024/1024（vocoder 0.180、peak_running 603/621），与 C-2/C-3 跨档。**自研准入已于 2026-12-21 依 Item #69 双 PASS 移除，源码回归纯上游 `d89c44619` retract 恢复；以上为历史含准入基线；无准入实测见下段。** 完整证据见 trans_app `docs/research/moss-tts-local-mps/pro6000-v2/results-20261221.md`、`retract-probe-local/results-20261221.md` 与本地证据目录。

> **无准入实测锚点（2026-12-21，Item #73，纯上游 `d89c44619`）**：严格固定变量 `256/256`、preproc/vocoder 0.04、`max_prefill_tokens=16384`、`enable_metrics=true`；A-256/B-256/C-2/C-3 Goodput 全量/正常 = 360.726/297.390、405.252/400.182、461.653/461.675、442.856/438.320，四组均 0 失败/0 0s/0 retract。C-2 仍冠军，较旧含准入 +4.0%/+4.3%，p95 100.57s、0 跑飞、峰值显存 72,073 MiB（73.6%）、启动 45.2s、KV 0.71、¥0.0103/万字；**C-2-512（512/512）冒烟即触发 CUDA device-side assert（indexSelectSmallIndex），不可用；256/256 为当前稳定安全甜点**。完整结果见 trans_app `docs/research/moss-tts-local-mps/pro6000-v2/results-noadmit-20261221.md`。

## 上游同步记录（2026-12-20，f014b0178 → d89c44619）

- 上游 180 commits；合并无文本冲突。上游未修复 `pyproject.toml` 中 flashinfer 0.7.4 与 firered-tts3 的 `nvidia-cudnn-frontend` 冲突，也未约束 `humming-kernels[cu13]`，两条 `override-dependencies` 仍必需；已按新 pyproject 重生成 `uv.lock` 并把 `uv.lock` 的 356 包解析结果纳入提交。
- 上游相关变化：`7957639e3`/`eb90d3504` 增加 MOSS-TTS/local XPU 支持（XPU 默认 eager；不影响 NVIDIA 生产路径与 1024/CUDA Graph 配置）；`fc5577b44` 增加 Zonos3-Small/chat；`1af93ac14` 调整早期请求构建计数；`b8427189d`/`b95103aca`/`d0c492326` 收紧 lint 与文档注释风格。2026-12-21 依 Item #69 移除旧复杂准入后，`speech_budget.py`/`speech_oversell.py` 与旧调度器准入钩子已不存在，原上游风格豁免项失效；2026-12-26 新增的极简 KV 98% 放行闸门见 Section 1/3 ①-1。
- 上游 `post_prefill` 的 `is_prefill_only` 早返回仍未改；0s 音频复测项保留。上游 `moss_tts_local/stages.py` 默认 `stream_slots=16` 仍未变，本地保持 16 的理由见 Section 1。
- 重放后检查（2026-12-20，同步当时）：调度器与上游 `d89c44619` diff 为空；与上游差异仅保留部署/语言白名单/tokenizer/7500 默认等；`git diff --name-status main..my-deploy` 与本文件 Section 2 一致（当时 27 个文件）。2026-12-24 续写模式/前缀裁剪与 2026-12-26 极简 KV 98% 准入（Item #157）追加后，当前差异为 52 个文件，见 Section 2；`omni_scheduler.py` 现有本地极简 KV 准入 hook，不再与上游一致（见 Section 1/3 ①-1）。

## Section 2 相对上游全量改动台账

逐文件列出 `git diff --name-status main..my-deploy` 的全部文件与可移除条件。同步完成后差异文件名必须与本表 100% 一致。

| 文件 | 改动摘要 | 可移除条件 |
|---|---|---|
| `.gitignore` | 移除 `uv.lock` 忽略项，使部署锁定文件入库 | 与 `uv.lock` 一并移除（上游改为提交 lock 或部署不再用 `--frozen`） |
| `FORK_CHANGES.md` | 本统一台账（模型矩阵、差异台账、强制清单；含 2026-12-26 极简 KV 98% 放行闸门记录） | 部署层取消 fork 时随全部自有文档移除 |
| `MOSS_TTS_ADMISSION_NOTES.md` | 历史档案：原复杂准入专题细则（账本、超卖、语言/标定、进程内接线与历史记录）；2026-12-21 已移除旧自研准入，不记录 2026-12-26 新极简闸门 | 确认无引用后可归档或移除 |
| `UPSTREAM_SYNC.md` | 唯一上游同步 SOP（含本台账核对步骤；调度器极简准入 hook 的静态核对说明） | 部署层取消 fork 或改用他处流程手册 |
| `bench_model_io.sh` | 模型盘 O_DIRECT I/O 诊断脚本（运维排查用，无代码引用） | 不再需要模型盘诊断时删除 |
| `ecosystem.config.cjs` | pm2 托管配置，读取 `start_tts.sh` 导出的环境变量与固定端口；env 白名单加入 `SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD`（仅设置时注入，保持未设置默认） | 替换 pm2 启动方式时与 `start_tts.sh` 一并移除 |
| `examples/configs/moss_tts_48gb.yaml` | MOSS-TTS 48GB 显存档（gpu 0.60、max_running=8） | 上游提供等效 48GB 分档或该硬件档下线 |
| `examples/configs/moss_tts_local_48gb.yaml` | MOSS-TTS Local 48GB 非流式档（mps off、max_running=8、继承工厂默认 KV 准入 0.98，可设 `factory.kv_admission_token_usage_threshold: 1.0` 关闭） | 同上，需先完成 48GB 云端复测 |
| `examples/configs/moss_tts_local_96gb_dp2.yaml` | 80GB+（A100-80GB / H100 / H200）与 Pro 6000 96GB 默认生产配置 C-2（N=2、weight_share、mps on、256/256、KV 131072/副本）；显式接线 `tts_engine.factory.kv_admission_token_usage_threshold: 0.98`（2026-12-26 极简闸门）；Item #73 无准入基线 461.653/461.675 为当时未启用本闸门数据，512/512 触发 CUDA assert 不可用 | 上游提供等效多副本 YAML 或该硬件档/拓扑被新实测取代 |
| `examples/configs/moss_tts_local_96gb_dp3.yaml` | 旧 Pro 6000 96GB 布局历史参考（N=3、weight_share、mps on、1024/1024；已 DEPRECATED，不再默认选中；注释注明继承默认 KV 98% 准入及关闭方式） | 上游提供等效多副本 YAML 或该部署拓扑下线；当前默认见 dp2 |
| `examples/configs/moss_tts_local_prod.yaml` | MOSS-TTS Local 80G+ 显式覆盖非流式档（`start_tts.sh` 不再自动选中，仅 CONFIG / CONFIG_MOSS_LOCAL 显式覆盖；max_running/cuda_graph_max_bs=1024；注释注明继承默认 KV 98% 准入及设 1.0 关闭方式） | 上游提供等效生产档或该硬件档下线 |
| `examples/configs/moss_tts_prod.yaml` | MOSS-TTS 生产档（gpu 0.60、max_running=1024、cuda_graph_max_bs=1024） | 上游默认与部署口径一致后移除 |
| `pyproject.toml` | 两条 `override-dependencies` 补丁：`nvidia-cudnn-frontend>=1.32.0`（flashinfer 与 firered extra 冲突）、`humming-kernels[cu13]==0.1.20`（CUDA 工具链混装） | 上游修复依赖冲突/升级 humming-kernels 并重新生成锁后可删除对应行 |
| `sglang-omni-准入-handoff.md` | 2026-08 历史 handoff 存档（内容已过期；旧准入已于 2026-12-21 移除，仅历史参考） | 确认无外部引用后删除 |
| `sglang_omni/config/schema.py` | `FactoryArgs` 新增 `kv_admission_token_usage_threshold` 可选浮点字段（0 < x <= 1，默认 None 继承工厂默认；1.0 关闭） | 准入闸门移除或上游提供等效配置字段时删除 |
| `sglang_omni/models/moss_tts/audio_tokenizer.py` | `DEFAULT_MOSS_TTS_AUDIO_TOKENIZER` 支持 `MOSS_TTS_AUDIO_TOKENIZER` env 注入；`DEFAULT_MOSS_TTS_LOCAL_AUDIO_TOKENIZER` 保持静态 fallback（local env 覆盖在 local/stages.py，不是死路径） | 上游原生支持按部署路径覆盖 codec 权重时移除 env 补丁 |
| `sglang_omni/models/moss_tts/config.py` | `additional_speech_languages` 按模型卡补齐 22 种（总 31 种，含 Filipino）；旧准入移除后仍保留语言 whitelist 口径 | 上游补齐相同语言表后删除 |
| `sglang_omni/models/moss_tts/continuation.py` | 新增 MOSS 续写模式共享规则：`mode` 解析/校验、引用字段判断、前缀采样裁剪与流式前缀 key | 上游原生支持相同续写协议后删除 |
| `sglang_omni/models/moss_tts/hf_loading.py` | `MossRequestProcessor` 协议补 `build_assistant_message`，processor `mode` 支持 `continuation` | 上游协议原生支持续写消息后删除 |
| `sglang_omni/models/moss_tts/payload_types.py` | `MossTTSState` 新增 `prefix_audio_frames` 状态字段（前缀裁剪帧数） | 与续写前缀裁剪同进同退 |
| `sglang_omni/models/moss_tts/request_builders.py` | 保留 `MOSS_TTS_DEFAULT_MAX_NEW_TOKENS=7500`；新增默认续写模式选择（ref_audio+非空 ref_text）与可选 `mode` 覆盖、显式续写校验 | 上游默认 7500 且原生支持相同续写协议后删除 |
| `sglang_omni/models/moss_tts/streaming_vocoder.py` | 流式声码器锁存/刷新续写前缀帧并按前缀采样数裁剪输出，处理槽位饥饿场景 | 上游流式声码器原生支持续写前缀裁剪后删除 |
| `sglang_omni/models/moss_tts/vocoder.py` | 整段/批量声码器按前缀音频裁剪每请求输出，避免重复参考音频 | 同上 |
| `sglang_omni/models/moss_tts_local/config.py` | `additional_speech_languages` 补 Filipino；新增 `audio_tokenizer_name_or_path` 覆盖字段并校验非空 | 上游补齐同字段后删除 |
| `sglang_omni/models/moss_tts_local/engine_builder.py` | 构造参数新增 `kv_admission_token_usage_threshold`，并转发到 `extra_scheduler_kwargs` 传给 `OmniScheduler` | 准入闸门移除后删除 |
| `sglang_omni/models/moss_tts_local/model_runner.py` | 续写流式模式在主 runner 刷新/发送前缀 chunk，兼容 prefix 元数据 | 与 local 续写实现同进同退 |
| `sglang_omni/models/moss_tts_local/payload_types.py` | local payload/state 增加续写前缀字段 | 与 local 续写实现同进同退 |
| `sglang_omni/models/moss_tts_local/request_builders.py` | local 请求构建支持续写模式/引用音频转换、`mode` 校验，并沿用共享默认 `max_new_tokens=7500` | 上游原生支持 local 续写协议后删除 |
| `sglang_omni/models/moss_tts_local/stages.py` | 读 `MOSS_TTS_LOCAL_AUDIO_TOKENIZER` 注入 processor；`resolve_audio_tokenizer_model_path` 回退静态默认；新增 `DEFAULT_KV_ADMISSION_TOKEN_USAGE_THRESHOLD=0.98`，工厂默认启用并转发 builder | 上游原生支持 local tokenizer 覆盖及准入配置后删除 |
| `sglang_omni/models/moss_tts_local/streaming_vocoder.py` | local 流式声码器支持续写前缀锁存/裁剪，整段与流式路径移除参考前缀音频 | 上游 local 声码器原生支持续写前缀裁剪后删除 |
| `sglang_omni/scheduling/engine_factory.py` | `SchedulerExtras` 增加 `kv_admission_token_usage_threshold` 字段 | 准入闸门移除或上游提供等效字段时删除 |
| `sglang_omni/scheduling/omni_scheduler.py` | 新增调度层极简 KV 98% 放行闸门（非旧账本）：`resolve_kv_admission_token_usage_threshold`（env 优先，none/off/disabled/false/1.0 关闭，非法抛 ValueError）、`kv_admission_blocks_prefill`（读取 `pool_stats_observer.get_pool_stats().get_max_pool_usage()`，>= 阈值且存在运行请求时暂停新 prefill、等待留队、running=0 放行、chunked 绕过、多路径/异步 pending 运行判据、observer 缺失/异常/非有限值安全放行并 60s 限频告警），接入 `get_coalesced_batch_prefill` 与 `is_prefill_expected` | 准入闸门被上游等效机制取代或主人决定移除时删除 |
| `sglang_omni/serve/protocol.py` | 语音请求/批量项/批量请求/流式会话配置新增可选 `mode`（continuation/generation） | 上游原生支持续写 mode 后删除 |
| `sglang_omni/serve/speech_service.py` | 解析并校验批量/流式续写 mode，缺引用或非法 mode 返回参数错误，并向 tts_params 透传 mode | 与 serve 续写协议同进同退 |
| `start_tts.sh` | 部署启动脚本：代码对齐 my-deploy、依赖 `uv sync --frozen`（默认使用华为云 PyPI 源，支持 `UV_DEFAULT_INDEX` 覆盖 `--index`；启动前按当前 Python marker 做 uv 离线缓存关键包快检并给缺包修复提示，仅认可 archive-v0 解包 dist-info、真实 `.whl` 或有效缓存链接，不把 `.msgpack`/`.http` 元数据当 wheel）、按显存选 YAML（moss_local 80GB+ 及未知回退统一锁定 dp2，显式 CONFIG/CONFIG_MOSS_LOCAL 覆盖优先并打印最终配置路径）、并发增量 rsync（支持 `SKIP_MODEL_SYNC_IF_MATCH=1` 按文件清单匹配跳过同步）、支持 `PREP_ONLY=1` 无卡前置准备（含陈旧 MPS 状态清理）与 PM2 锁、多模型 pm2 端口分配；默认 `moss_local`；头部说明 `SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD` 用法（1.0/none/off 关闭） | 部署方式替换为容器/其他入口后与 `ecosystem.config.cjs` 一并移除 |
| `tests/test_start_tts_config_select.sh` | 显存分档（含 A100-80GB / 96GB 锁定 dp2、78GB 边界与未知回退）/显式 CONFIG 覆盖/默认 `moss_local` 选择测试 | 与 `start_tts.sh` 同步移除 |
| `tests/test_start_tts_hardening.sh` | start_tts PM2 文件锁串行化/超时、MPS 陈旧状态安全清理、uv sync 超时与失败测试、uv sync 源默认华为云与 `UV_DEFAULT_INDEX` 覆盖测试，及 ecosystem.config.cjs KV 准入 env 白名单测试 | 与 `start_tts.sh` 同步移除 |
| `tests/test_start_tts_model_sync.sh` | rsync 并发增量、幂等、失败即停、默认 `moss_local` 同步测试；覆盖 `PREP_ONLY=1` 无卡干净退出且不调用 pm2、`SKIP_CODE_SYNC=1`、`SKIP_MODEL_SYNC_IF_MATCH=1` 匹配跳过与本地/源变更重同步、uv 离线缓存缺包提示、仅 `.msgpack`/`.http` 元数据判缺失、有效缓存链接判存在、uv.lock 多版本 Python marker 选择 | 与 `start_tts.sh` 同步移除 |
| `tests/unit_test/ming3_tts/test_ming3_dense_tts.py` | 增加 DENSE_MAXIMUM_DECODE_STEPS=1000 与 200 token 段落在上下文内的回归断言 | 上游已有等价测试后删除 |
| `tests/unit_test/moss_tts/test_continuation.py` | MOSS-TTS 续写模式、前缀裁剪公式与批量/整段声码器裁剪测试 | 与续写实现同进同退 |
| `tests/unit_test/moss_tts/test_pipeline.py` | 断言默认 max_new_tokens 改为 7500 | 与 7500 默认值同进同退 |
| `tests/unit_test/moss_tts/test_speech_languages.py` | 31 语言白名单契约：两个 MOSS checkpoint 均通过 `additional_speech_languages` 接受模型卡语言（含 Filipino）；已剥离 speech_budget 引用 | 与语言白名单同进同退 |
| `tests/unit_test/moss_tts/test_streaming_vocoder.py` | 续写前缀流式裁剪、槽位饥饿与状态清理测试 | 与流式声码器续写实现同进同退 |
| `tests/unit_test/moss_tts_local/test_continuation.py` | MOSS-TTS Local 续写 prompt/前缀编码及非法显式续写校验测试 | 与 local 续写实现同进同退 |
| `tests/unit_test/moss_tts_local/test_pipeline.py` | 默认 7500、local tokenizer 覆盖优先级、生产 YAML 行数校验，以及 YAML `kv_admission_token_usage_threshold` 校验与工厂/ builder 构造参数测试 | 与 local 适配及准入闸门同进同退 |
| `tests/unit_test/moss_tts_local/test_streaming_vocoder.py` | local 流式/批量声码器续写前缀裁剪、槽位与续写状态清理测试 | 与 local 声码器续写实现同进同退 |
| `tests/unit_test/pipeline/test_scheduler.py` | 新增真实 OmniScheduler + CPU allocator 的实时 KV pool usage 准入测试（分配 127/128 token 触发暂停、释放后恢复） | 随准入闸门测试一并移除 |
| `tests/unit_test/scheduling/test_kv_admission_gate.py` | 新增极简 KV 准入单测：阈值暂停/恢复/零运行放行/chunked 绕过/多路径运行判据/observer 缺失异常与限频告警/暂停日志状态/阈值 env 解析/配置校验/工厂默认与 builder 转发 | 随准入闸门测试一并移除 |
| `tests/unit_test/scheduling/test_prefill_coalesce_gate.py` | 更新 prefill 调度 stub 以覆盖新准入字段与调度器测试路径 | 随准入或 coalesce 测试变化调整 |
| `tests/unit_test/serve/test_speech_moss_mode.py` | HTTP/批量/流式续写 mode 行为、默认选择与参数错误测试 | 与 serve 续写协议同进同退 |
| `tests/unit_test/xpu/test_moss_tts_local.py` | XPU local builder 构造参数补齐 `kv_admission_token_usage_threshold` | 随 builder 参数变化调整 |
| `uv.lock` | 提交完整 uv 锁定依赖（配合 `uv sync --frozen`）；已按上游 d89c44619 的 pyproject 重生成 | 上游提交锁或部署取消 `--frozen` 时与 `.gitignore` 同步移除 |

> 注：上游文件 `docs/cookbook/moss_tts_local.md` 已还原为上游版本，本地新增说明已迁入本文附录。旧自研 KV 准入所有源码/单测已于 2026-12-21 移除，相关历史见 `MOSS_TTS_ADMISSION_NOTES.md` 与 trans_app `docs/research/moss-tts-local-mps/retract-probe-local/results-20261221.md`；2026-12-26 重新引入的是调度层极简 KV 98% 放行闸门（见 Section 1/3 ①-1），与旧账本无关。

## Section 3 两张强制核对清单

### ① 新增/切换生产模型清单

1. **准入现状**：旧复杂账本/AIMD 已于 2026-12-21 依 Item #69 双 PASS 移除；2026-12-26 新增的是调度层极简 KV 98% 放行闸门（非旧账本），读取 `pool_stats_observer.get_pool_stats().get_max_pool_usage()`，实时 KV token usage >=0.98 且 running>0 时暂停放行新 prefill，等待请求留在 waiting_queue，运行中继续 decode，回落后自动恢复，running=0 强制放行防死锁，chunked_req 绕过；moss_tts_local 工厂默认 0.98，其他模型默认关闭（OmniScheduler 默认 threshold=None）；可用 `factory.kv_admission_token_usage_threshold` 或 env `SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD` 覆盖/关闭（`1.0`/`none`/`off` 关闭）。**云端双形态探针验证尚未执行（本任务禁止云端 GPU 费用），待主人决定补跑或豁免，当前不得视为已验证**；历史复杂设计见 `MOSS_TTS_ADMISSION_NOTES.md`（仅档案）。已知残余风险：chunked_req 在途时整步绕过闸门，上游将 chunk 续跑与新等待请求接纳放在同一 pass，该 pass 可能顺带接纳新等待请求；因拆分上游逻辑风险较高暂不处理。
2. **请求构建字段**：`build_sglang_*_request` 不再写 `_moss_speech_frames`；语言参数按上游语义透传；两个 MOSS checkpoint 的 `additional_speech_languages` 必须保持 31 语言口径（含 Filipino）；默认 `max_new_tokens=7500` 由 `moss_tts/request_builders.py` 常量提供。
3. **并发与图策略**：当前 Pro 6000 96GB 默认 256/256（Item #64 旧含准入冠军 C-2 与 Item #73 纯上游无准入 C-2 461.653/461.675 实测确认；**512/512 在上游 `d89c44619` 触发 CUDA device-side assert 不可用**）；若调整并发，`cuda_graph_max_bs` 必须始终 >= `max_running_requests`（源码启动校验 `generation_batch_policy.py:427-433`），并重新云端生产向复测；历史 1024/1024 对应默认 68 个 decode/frame-decode bucket，10 月配置曾因高并发瓶颈回退，不能仅凭配置放大。
4. **配置与显存分档**：新增/修改 `examples/configs/<model>_*.yaml` 并同步 `start_tts.sh` 的 `model_config_path` 分支、默认 `TTS_MODELS`、同步目录与 tokenizer 环境变量；在 `tests/test_start_tts_config_select.sh` / `test_start_tts_model_sync.sh` 补测试。
5. **语言与默认生成上限**：新增语言必须同批补两个 MOSS checkpoint 的 `additional_speech_languages` 白名单；确认默认 `max_new_tokens` 与模型帧率/时长上限一致（MOSS 家族当前 7500）。
6. **台账与文档**：更新本节上方 Section 1 矩阵对应行（填「已支持 + 文件行号」或「刻意不启用 + 原因」）、Section 2 文件表、`MOSS_TTS_ADMISSION_NOTES.md`（仅历史档案）与 `trans_app/README.md §17` 指针；补齐单测后按项目约定跑 pytest 与 shell 测试。
7. **云端复测**：任何并发/CUDA Graph/显存分档变化或新一轮性能评估都要在目标卡上重测生产向并发，旧实测数据不得复用；256/256 为当前稳定安全甜点，禁止直接放宽到 512/512。

### ② 上游同步核对清单

1. 按 `UPSTREAM_SYNC.md` 第 0–3 步完成压缩/快进/预检/重放，确认 `git log --oneline main..my-deploy` 为单提交且 `git status --short` 为空。
2. 运行 AST 静态校验（语法、交叉引用、依赖符号），并按 `UPSTREAM_SYNC.md` 第 4 步核对差异（调度器当前含 2026-12-26 新增的本地极简 KV 98% 准入 hook，读取 `pool_stats_observer`，旧复杂账本已移除，详见 Section 1 / ①-1）。
3. 逐项核对上游新增提交是否触及：`pyproject.toml` 依赖 override、`moss_tts` / `moss_tts_local`、MPS/DP、`generation_batch_policy` 的 CUDA Graph 校验、vocoder；行为变化或冲突解决记入本文件台账。
4. 运行 `git diff --name-status main..my-deploy`，与本文 Section 2 文件表逐行比对必须 100% 一致；新增/删除文件同步更新台账与 Section 1 行号。
5. 更新本文顶部元信息头的上游基线 SHA 与核对日期，核对 Section 1 所有文件行号仍指向正确位置。
6. 运行相关测试：moss_tts / moss_tts_local 单测（含 `test_speech_languages.py`）、`tests/test_start_tts_config_select.sh`、`tests/test_start_tts_hardening.sh`、`tests/test_start_tts_model_sync.sh`、YAML 合法性、`git diff --check`；主仓运行 `node scripts/check-docs-index.mjs`。
7. 最后更新 `trans_app` 子模块指针指向新 `my-deploy` 提交并单独提交；未经确认不得 push 远端。

## 附录 A 从上游 cookbook 迁出的本地说明

以下内容原先加在 `docs/cookbook/moss_tts_local.md`（上游文件），现迁到本台账：

- 非流式 48GB、显式覆盖 80GB 与 80GB+/96GB 锁定默认多副本配置分别位于 `examples/configs/moss_tts_local_48gb.yaml`、`examples/configs/moss_tts_local_prod.yaml`、`examples/configs/moss_tts_local_96gb_dp2.yaml`（80GB+ 含 A100-80GB 与 96GB 冠军默认；旧 `96gb_dp3.yaml` 已标 DEPRECATED 仅历史参考）；均设 `vocoder_cuda_graph: false`，并发策略见 Section 1。48GB 布局 `mps: 'off'`；96GB 默认布局使用 2 个 pipeline 副本、`mps: 'on'`、`weight_share: 'on'`、`max_running_requests=256`、`cuda_graph_max_bs=256`。
- 部分镜像中 checkpoint 的 `processor.model_config.audio_tokenizer_name_or_path` 默认指向旧 tokenizer 名。无需改 checkpoint：设 `MOSS_TTS_LOCAL_AUDIO_TOKENIZER` 为本地目录或 repo id，或在 pipeline YAML 设 `audio_tokenizer_name_or_path`。优先级为 YAML > 环境变量 > processor config；内置默认仍为 `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`。

## 附录 B 云端实测结论与剩余复测项（Pro 6000 / 96GB 等）

- **已实测（Item #64 + Item #68，2026-12-21；含旧准入口径）**：A/B 1024/1024（vocoder 0.180）、C-2/C-3 256/256（preproc/voc 0.04/0.04）与 A-256/B-256 补测（单副本 256/256、preproc/voc 0.04/0.04、engine 0.60 / static 0.600、prefill 32768；正常 266.646/379.453）六组均 0 失败/0 0s 音频/0 retract、`verify-report FAIL_COUNT=0`；C-2 vs C-3 为严格同变量干净对照（C-2 正常 Goodput 442.556、峰值显存 70,185 MiB/71.7% 胜出），因此 96GB 默认切为 `moss_tts_local_96gb_dp2.yaml`；A-256 vs B-256 是仅差 MPS off/auto 的单变量对照，但 A-256/B-256 vs C-2/C-3 仍残留 prefill（32768 vs 16384）、engine 份额/static、KV 池与副本/MPS/ws 差异，C-2 vs A/B 亦跨档，不能视为纯 MPS/权重共享增益。上述六组均在旧自研准入启用下完成；准入已于 2026-12-21 依 Item #69 双 PASS 移除，纯上游 `d89c44619` 无准入 N=1/C-2 retract 双 PASS 见 trans_app `docs/research/moss-tts-local-mps/retract-probe-local/results-20261221.md`；无准入性能实测见下方 Item #73。
- **Item #73 无准入严格固定变量实测（2026-12-21，纯上游 `d89c44619`）**：全部 `256/256`、preproc/voc 0.04、`max_prefill_tokens=16384`；A-256/B-256/C-2/C-3 Goodput 全量/正常 = 360.726/297.390、405.252/400.182、461.653/461.675、442.856/438.320，四组均 0 失败/0 0s/0 retract。C-2 仍冠军（较旧含准入 +4.0%/+4.3%），p95 100.57s、0 跑飞、峰值显存 72,073 MiB（73.6%）、启动 45.2s、KV 0.71、¥0.0103/万字；**C-2-512（512/512）冒烟即触发 CUDA device-side assert（indexSelectSmallIndex）不可用，256/256 为当前稳定安全甜点**。详见 trans_app `docs/research/moss-tts-local-mps/pro6000-v2/results-noadmit-20261221.md`。
- **Item #69 纯上游无准入验证（2026-12-21）**：N=1 `retract=26`、C-2 `retract=20`，双形态 128/128 HTTP 200、0 异常/0 Traceback/0 0s、`/metrics` 归零，`check_probe=PASS`；据此按主人拍板移除自研 KV 准入。
- 高并发长文本 0s 音频（上游 `post_prefill` 的 `is_prefill_only` 早返回仍存在）：纯上游 480s 探针未复现，保持回归观察；若未来上游行为变化或改并发/配置需复测。
- 48GB 档 `max_running_requests=8` 与 local `stream_slots=16`：未在本次 96GB 复测范围；确认是否放大/对齐 32前先测流式 vocoder 显存。
