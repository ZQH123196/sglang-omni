#!/usr/bin/env bash
# MOSS-TTS 生产启动脚本: 环境准备 + 模型本地化 + 按显存选配置, 服务本体交给 pm2 托管。
# 自动检测 GPU 显存选择对应配置文件，也可手动覆盖: CONFIG=xxx bash start_tts.sh

# --- 公共函数 ---
log() {
    printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

mb() {
    awk -v b="$1" 'BEGIN { printf "%.1f MB", b / 1e6 }'
}

# 部署机上的 sglang-omni 是纯镜像：分支固定 my-deploy，不得有本地提交或未提交改动。
#
# 旧实现先 `git pull --rebase` 再 `git switch my-deploy`：pull 拉的是"当时所在的
# 分支"，本地提交还会被 rebase 到新基线上。结果是本地提交不但留下来，SHA 也变了
# ——部署机上因此长出过 origin 上不存在的提交。改为先取远端、再切分支、最后硬对齐。
#
# AutoDL 的学术加速已停止维护, GitHub 直连常被掐断 TLS。直连失败时改走
# ghproxy 镜像（AutoDL 官方推荐的三方资源）。两路都失败就停下, 不拿旧提交继续跑。
GITHUB_MIRROR="https://ghproxy.net/https://github.com/ZQH123196/sglang-omni.git"
log "同步代码: 对齐到 my-deploy (直连失败时走 ghproxy)"
if ! git fetch origin my-deploy; then
    log "origin 直连失败, 改走镜像: $GITHUB_MIRROR"
    git fetch "$GITHUB_MIRROR" my-deploy || {
        log "代码同步失败: origin 与 ghproxy 都不可达"
        exit 1
    }
fi
git switch my-deploy 2>/dev/null || git switch -c my-deploy --track origin/my-deploy

# 丢弃前先记账：本地提交与未提交改动都该是零。有就说明有人违反了"只在本地改"，
# 对齐会把它抹掉，至少让日志留下痕迹。
# 用 FETCH_HEAD 比对: 直连与镜像两条路的取回结果都落在它上面。
local_commits=$(git rev-list --count FETCH_HEAD..HEAD 2>/dev/null || echo 0)
if [ "$local_commits" != "0" ]; then
    log "警告: 部署机有 $local_commits 个本地提交, 将被丢弃:"
    git log --oneline FETCH_HEAD..HEAD | head -5
fi
if [ -n "$(git status --porcelain)" ]; then
    log "警告: 部署机有未提交改动, 将被丢弃:"
    git status --short | head -5
fi
git reset --hard FETCH_HEAD
log "代码同步完成, 当前提交: $(git rev-parse --short HEAD)"

# --- 环境准备 ---
# 强制优先加载系统自带的（更新的）C++ 基础库
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export MyWorkDir="/root/autodl-tmp"
# uv 依赖统一落系统缓存。制作镜像时缓存随系统盘保存, 克隆机直接命中。
export UV_CACHE_DIR="$HOME/.cache/uv"
# 缓存与 venv 分处系统盘与数据盘, 硬链接跨不过去, 明确用复制模式。
export UV_LINK_MODE=copy

# --- 按显存选择配置（先于模型同步，用于解析本次实际 model_path）---
if [ -z "${CONFIG:-}" ]; then
    if command -v nvidia-smi &> /dev/null; then
        # 按 MiB 整数比较,不换算成 GB:GB 除法会截断(81920 MiB → 79/80),
        # 80G 卡会掉进 `-gt 80` 不成立而误选 48G 配置。
        VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
        echo "检测到 GPU 显存: ${VRAM_MIB} MiB"

        if [ "$VRAM_MIB" -ge 80000 ]; then
            CONFIG="examples/configs/moss_tts_prod.yaml"
        elif [ "$VRAM_MIB" -ge 46000 ]; then
            CONFIG="examples/configs/moss_tts_48gb.yaml"
        elif [ "$VRAM_MIB" -ge 30000 ]; then
            CONFIG="examples/configs/moss_tts_32gb.yaml"
        else
            CONFIG="examples/configs/moss_tts_24gb.yaml"
        fi
    else
        echo "未检测到 nvidia-smi，使用 prod 配置"
        CONFIG="examples/configs/moss_tts_prod.yaml"
    fi
fi
log "使用配置: $CONFIG"
export CONFIG
case "$CONFIG" in
    /*) CONFIG_FILE="$CONFIG" ;;
    *) CONFIG_FILE="$MyWorkDir/sglang-omni/$CONFIG" ;;
esac
if [ ! -f "$CONFIG_FILE" ]; then
    log "错误: 找不到配置文件 $CONFIG_FILE"
    exit 1
fi
MODEL_PATH_REL=$(sed -n 's/^[[:space:]]*model_path:[[:space:]]*//p' "$CONFIG_FILE" | head -n 1 | sed 's/[[:space:]]*#.*$//; s/[[:space:]]*$//; s/^"//; s/"$//; s/^'\''//; s/'\''$//')
if [ -z "$MODEL_PATH_REL" ]; then
    log "错误: 配置未声明 model_path: $CONFIG_FILE"
    exit 1
fi

# --- 模型本地化 ---
# 用什么扫描什么：仅根据本次 CONFIG 的 model_path 与该模型实际引用的 tokenizer 路径
# （MOSS_TTS_AUDIO_TOKENIZER，缺省沿用代码默认）确定需要同步/加载的路径；
# 未用到的模型目录一概不扫描、不复制、不删除。网盘只作同步源，运行时只从本地加载。
REMOTE_MODEL_ROOT="/root/autodl-fs/models"
LOCAL_MODEL_ROOT="$MyWorkDir/models"
SYNC_MARKER="$LOCAL_MODEL_ROOT/.sync_manifest"
COPY_PARALLEL="${COPY_PARALLEL:-8}"

manifest_of() {
    find "$1" -type f -printf '%P %s\n' | sort | md5sum | cut -d' ' -f1
}

# 运行时实际模型路径：优先使用本次 CONFIG 中精确存在的 model_path；上游 YAML 的 model_path
# 可能是仓库 ID 大小写（当前为 OpenMOSS-Team/MOSS-TTS-v1.5）而本地镜像目录为
# OpenMOSS-Team/Moss-TTS-v1.5（启动器 ecosystem.config.cjs 实际传给 --model-path 的路径）。
# 若配置路径不存在，则读取启动器实际 --model-path 路径；不扫描父目录或其他模型目录。
MODEL_PATH_CFG_REL="$MODEL_PATH_REL"
MODEL_PATH_REL=""
if [ -d "$REMOTE_MODEL_ROOT/$MODEL_PATH_CFG_REL" ]; then
    MODEL_PATH_REL="$MODEL_PATH_CFG_REL"
elif command -v node > /dev/null 2>&1; then
    RUNTIME_MODEL_PATH=$(MODEL_ROOT_DIR="$LOCAL_MODEL_ROOT" CONFIG="$CONFIG" MyWorkDir="$MyWorkDir" \
        node -e 'const cfg = require(process.argv[1]); const a = (cfg.apps && cfg.apps[0] && cfg.apps[0].args) || []; const i = a.indexOf("--model-path"); if (i < 0 || !a[i + 1]) process.exit(2); process.stdout.write(a[i + 1]);' \
        "$MyWorkDir/sglang-omni/ecosystem.config.cjs" 2>/dev/null) || RUNTIME_MODEL_PATH=""
    case "$RUNTIME_MODEL_PATH" in
        "$LOCAL_MODEL_ROOT"/*) MODEL_PATH_REL="${RUNTIME_MODEL_PATH#"$LOCAL_MODEL_ROOT"/}" ;;
    esac
fi
if [ -z "$MODEL_PATH_REL" ] || [ ! -d "$REMOTE_MODEL_ROOT/$MODEL_PATH_REL" ]; then
    log "错误: 模型路径不存在于网盘: 配置=$REMOTE_MODEL_ROOT/$MODEL_PATH_CFG_REL，实际启动=$REMOTE_MODEL_ROOT/${MODEL_PATH_REL:-<未解析>}"
    exit 1
fi
TOKENIZER_REL="${MOSS_TTS_AUDIO_TOKENIZER:-OpenMOSS-Team/MOSS-Audio-Tokenizer}"
if [ ! -d "$REMOTE_MODEL_ROOT/$TOKENIZER_REL" ]; then
    log "错误: tokenizer 路径不存在于网盘: $REMOTE_MODEL_ROOT/$TOKENIZER_REL"
    exit 1
fi
MODEL_DIRS=("$MODEL_PATH_REL" "$TOKENIZER_REL")
log "配置 model_path: $MODEL_PATH_CFG_REL; 本次实际使用模型路径: $MODEL_PATH_REL; tokenizer 路径: $TOKENIZER_REL"

copy_one() {
    local src_dir="$1" dst_dir="$2" entry="$3" size rel begin seconds
    size=${entry%%$'\t'*}
    rel=${entry#*$'\t'}
    begin=$(date +%s)
    printf '[%s] 开始 %s (%s)\n' "$(date '+%H:%M:%S')" "$rel" "$(mb "$size")"
    if install -D -p "$src_dir/$rel" "$dst_dir/$rel"; then
        seconds=$(( $(date +%s) - begin ))
        printf '[%s] 完成 %s (用时 %ds)\n' "$(date '+%H:%M:%S')" "$rel" "$seconds"
    else
        printf '[%s] 失败 %s\n' "$(date '+%H:%M:%S')" "$rel" >&2
        return 1
    fi
}

declare -A REMOTE_SIGS=()
declare -A REMOTE_BYTES=()
for dir in "${MODEL_DIRS[@]}"; do
    remote_dir="$REMOTE_MODEL_ROOT/$dir"
    if [ ! -d "$remote_dir" ] || [ ! -r "$remote_dir" ]; then
        log "错误: 找不到或无法读取模型源目录 $remote_dir"
        exit 1
    fi
    count=$(find "$remote_dir" -type f 2>/dev/null | wc -l | tr -d ' ')
    if [ "$count" -eq 0 ]; then
        log "错误: 模型源目录为空或清单不可读 $remote_dir"
        exit 1
    fi
    bytes=$(find "$remote_dir" -type f -printf '%s\n' | awk '{ s += $1 } END { printf "%.0f", s }')
    sig=$(manifest_of "$remote_dir")
    if [ -z "$sig" ] || [ -z "$bytes" ]; then
        log "错误: 无法计算模型源目录清单 $remote_dir"
        exit 1
    fi
    REMOTE_SIGS["$dir"]="$sig"
    REMOTE_BYTES["$dir"]="$bytes"
    log "使用目录清单: $dir ($count 个文件, $(mb "$bytes"))"
done
COMBINED_SIG=$(for dir in "${MODEL_DIRS[@]}"; do printf '%s %s\n' "$dir" "${REMOTE_SIGS[$dir]}"; done | sort | md5sum | cut -d' ' -f1)

MARKER_OK=0
if [ -f "$SYNC_MARKER" ] && [ "$(cat "$SYNC_MARKER")" = "$COMBINED_SIG" ]; then
    MARKER_OK=1
fi
SYNC_DIRS=()
SYNC_BYTES=0
for dir in "${MODEL_DIRS[@]}"; do
    local_dir="$LOCAL_MODEL_ROOT/$dir"
    if [ "$MARKER_OK" = "1" ] && [ -d "$local_dir" ] \
        && [ "$(manifest_of "$local_dir")" = "${REMOTE_SIGS[$dir]}" ]; then
        log "本地目录与网盘清单一致, 跳过同步: $dir"
    else
        log "本地目录缺失或与网盘清单/同步标记不一致: $dir"
        SYNC_DIRS+=("$dir")
        SYNC_BYTES=$(( SYNC_BYTES + REMOTE_BYTES["$dir"] ))
    fi
done

if [ "${#SYNC_DIRS[@]}" -eq 0 ]; then
    log "使用的本地模型目录与网盘清单一致, 跳过同步"
else
    for dir in "${SYNC_DIRS[@]}"; do
        log "删除旧本地目录并准备全量复制: $dir"
        rm -rf "${LOCAL_MODEL_ROOT:?}/$dir"
    done
    rm -f "$SYNC_MARKER"
    mkdir -p "$LOCAL_MODEL_ROOT"
    if ! AVAIL_BYTES=$(df --output=avail -B1 "$LOCAL_MODEL_ROOT" | tail -n 1); then
        log "错误: 无法读取本地盘可用空间 $LOCAL_MODEL_ROOT"
        exit 1
    fi
    case "$AVAIL_BYTES" in
        ''|*[!0-9]*)
            log "错误: 本地盘可用空间解析失败: $AVAIL_BYTES"
            exit 1
            ;;
    esac
    if [ "$SYNC_BYTES" -ge "$AVAIL_BYTES" ]; then
        log "错误: 本地盘空间不足: 需要 $(mb "$SYNC_BYTES"), 删除旧副本后可用 $(mb "$AVAIL_BYTES")"
        exit 1
    fi
    export -f mb copy_one
    COPY_BEGIN=$(date +%s)
    for dir in "${SYNC_DIRS[@]}"; do
        remote_dir="$REMOTE_MODEL_ROOT/$dir"
        local_dir="$LOCAL_MODEL_ROOT/$dir"
        mkdir -p "$(dirname "$local_dir")"
        log "开始并行复制: $dir ($(mb "${REMOTE_BYTES[$dir]}"), 并行度 $COPY_PARALLEL)"
        if ! find "$remote_dir" -type f -printf '%s\t%P\n' | sort -t$'\t' -k1,1 -rn |
            xargs -d '\n' -P "$COPY_PARALLEL" -I{} bash -c 'copy_one "$1" "$2" "$3"' _ "$remote_dir" "$local_dir" {}; then
            log "错误: 本地模型复制失败: $dir, 不启动服务"
            exit 1
        fi
        if [ "$(manifest_of "$local_dir")" != "${REMOTE_SIGS[$dir]}" ]; then
            log "错误: 本地模型清单校验失败: $dir, 不启动服务"
            exit 1
        fi
    done
    COPY_SECONDS=$(( $(date +%s) - COPY_BEGIN ))
    for dir in "${MODEL_DIRS[@]}"; do
        local_dir="$LOCAL_MODEL_ROOT/$dir"
        if [ ! -d "$local_dir" ] || [ "$(manifest_of "$local_dir")" != "${REMOTE_SIGS[$dir]}" ]; then
            log "错误: 本地模型清单校验失败: $dir, 不启动服务"
            exit 1
        fi
    done
    if ! printf '%s\n' "$COMBINED_SIG" > "$SYNC_MARKER"; then
        log "错误: 写入同步标记失败 $SYNC_MARKER"
        exit 1
    fi
    log "复制完成: 用时 ${COPY_SECONDS}s, 平均 $(awk -v b="$SYNC_BYTES" -v s="$COPY_SECONDS" 'BEGIN { printf "%.1f", (s > 0) ? b / s / 1e6 : 0 }') MB/s, 校验通过"
fi

# 运行时只允许从本地盘加载模型；网盘仅作为本次实际使用路径的同步复制源。
export MODEL_ROOT_DIR="$LOCAL_MODEL_ROOT"
log "==> 模型来源: 本地盘 ($MODEL_ROOT_DIR; 使用路径: ${MODEL_DIRS[*]})"
# vocoder tokenizer 跟随模型来源目录，免去运行时连 HF Hub 下载。
export MOSS_TTS_AUDIO_TOKENIZER="$MODEL_ROOT_DIR/$TOKENIZER_REL"

cd "$MyWorkDir/sglang-omni"
# 依赖同步(华为云镜像)。必须在 cd 之后执行,否则 uv 作用在调用者的 cwd 上。
# 镜像地址换掉会让缓存键对不上, 全量重下; 统一一处改。
log "同步依赖: uv sync"
# 用 --frozen: 版本完全按仓库里的 uv.lock。谁改了 pyproject 没跑 uv lock,
# 启动会当场失败, 不会静默装出另一组版本, 缓存也就不会被悄悄换掉。
uv sync --frozen --index https://repo.huaweicloud.com/repository/pypi/simple
source .venv/bin/activate

# --- pm2 托管 ---
if ! command -v pm2 > /dev/null 2>&1; then
    if ! command -v npm > /dev/null 2>&1; then
        log "未找到 pm2, 也没有 npm 可用于安装。请先安装 Node.js/npm 后重试。"
        exit 1
    fi
    log "未找到 pm2, 使用 npmmirror 安装"
    npm install -g pm2 --registry=https://registry.npmmirror.com || {
        log "pm2 安装失败"
        exit 1
    }
fi

# pm2 自己的日志默认不轮转, debug 级别的输出会写满系统盘。
if ! pm2 describe pm2-logrotate > /dev/null 2>&1; then
    log "安装 pm2-logrotate (日志轮转)"
    npm_config_registry=https://registry.npmmirror.com pm2 install pm2-logrotate
fi

# 旧版脚本用 nohup 直接拉起的实例会占住 :8000, 先让它优雅退出(回收子进程要时间)。
if ! pm2 describe sglang-omni > /dev/null 2>&1 && pgrep -f "sgl-omni serve" > /dev/null; then
    log "停止旧的手工启动实例, 等待优雅退出 (最多 30s)"
    pkill -f "sgl-omni serve"
    for _ in $(seq 1 30); do
        pgrep -f "sgl-omni serve" > /dev/null || break
        sleep 1
    done
fi

# 每次重建进程, 保证参数/env 与本次显存选型一致, 并清零重启计数。
log "停止 pm2 中的旧实例 (优雅退出最多等 30s)"
pm2 delete sglang-omni > /dev/null 2>&1 || true
log "启动 pm2 进程: sglang-omni"
pm2 start ecosystem.config.cjs --update-env || exit 1
pm2 save
log "pm2 已接管, 下面是日志 (Ctrl-C 只退出日志追踪, 服务继续运行)"
pm2 logs sglang-omni

# --- 常用运维命令 ---
# pm2 status
# pm2 restart sglang-omni
# pm2 stop sglang-omni
# pm2 logs sglang-omni --lines 200
# pm2 flush
# rm /root/autodl-tmp/models/.sync_manifest   # 强制下次启动重新同步模型
# COPY_PARALLEL=16 bash start_tts.sh          # 调整复制并行度
# sudo nvidia-smi --gpu-reset -i 0
