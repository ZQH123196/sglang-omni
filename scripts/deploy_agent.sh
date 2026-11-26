#!/usr/bin/env bash
# 有卡部署步骤: 同步 Python 依赖并做最小可用性校验。
#
# 模型权重同步与显存分档留在 start_tts.sh, 本脚本只负责依赖与解释器可用。
# 判据: uv sync 成功且能 import sglang, 否则退出非 0。
set -euo pipefail

cd "$(dirname "$0")/.."

# 部署工具以非交互 shell 执行本脚本, PATH 只有 /usr/local/bin:/usr/bin 等。
# uv 在 miniconda, node/npm/pm2 在 nvm, 两者都不在默认 PATH 里, 这里显式补上。
for dependency_dir in /root/miniconda3/bin /root/.nvm/versions/node/*/bin; do
    if [ -d "$dependency_dir" ]; then
        PATH="$dependency_dir:$PATH"
    fi
done
export PATH


if [ ! -d ".venv" ]; then
    echo "[deploy] 未找到 .venv, 开始创建"
    uv sync --index https://pypi.tuna.tsinghua.edu.cn/simple
else
    echo "[deploy] 同步依赖"
    uv sync --index https://pypi.tuna.tsinghua.edu.cn/simple
fi

source .venv/bin/activate
python -c "import sglang; print('[deploy] sglang', sglang.__version__)"
echo "[deploy] 依赖与解释器就绪"
