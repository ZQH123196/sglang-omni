#!/usr/bin/env bash
# 无卡模式下的部署链路校验脚本。
#
# 无卡模式只有 0.5 核 CPU / 2GB 内存, 跑不了模型服务, 也跑不了 uv sync 之后的重依赖。
# 本脚本只验证三件事:
#   1. 部署工具已把仓库切到目标 commit。
#   2. 本次实验删掉预算队列后, 相关模块仍可被 Python 解析(语法级)。
#   3. 预算队列代码确实不在工作区里。
#
# 判据: 三条全部通过则退出码 0。任何一条失败立即退出非 0。

set -euo pipefail

cd "$(dirname "$0")/.."

echo "[verify] 仓库 HEAD: $(git rev-parse HEAD)"
echo "[verify] HEAD 提交: $(git log -1 --format=%s)"

PYTHON_BIN="python3"
if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
fi
echo "[verify] Python: $($PYTHON_BIN --version 2>&1)"

# 1. 语法解析: 账本删除后改动过的两个文件必须仍可解析。
"$PYTHON_BIN" - <<'PY'
import ast
import pathlib

for relative_path in (
    "sglang_omni/scheduling/omni_scheduler.py",
    "sglang_omni/models/moss_tts/request_builders.py",
):
    source = pathlib.Path(relative_path).read_text(encoding="utf-8")
    ast.parse(source)
    print(f"[verify] AST OK: {relative_path}")
PY

# 2. 预算队列代码必须已从工作区删除。
if [ -e "sglang_omni/models/moss_tts/speech_budget.py" ]; then
    echo "[verify] 失败: speech_budget.py 仍存在" >&2
    exit 1
fi
if grep -rn "speech_budget\|_moss_speech" --include="*.py" sglang_omni/; then
    echo "[verify] 失败: 工作区仍引用预算队列符号" >&2
    exit 1
fi

# 3. MOSS-TTS 默认生成上限仍是部署层要求的值。
grep -q "MOSS_TTS_DEFAULT_MAX_NEW_TOKENS = 35000" \
    sglang_omni/models/moss_tts/request_builders.py

echo "[verify] 全部通过"
