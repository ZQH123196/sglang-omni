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

# --- 模型本地化 ---
# 网盘只作为同步复制源，本地盘是运行时唯一模型来源。
# 本地副本由脚本托管：网盘文件清单(路径+大小)变化时删除旧副本并全量复制，勿手工修改；
# 任何同步/复制/校验失败都直接退出，禁止回退网盘加载。
REMOTE_MODEL_ROOT="/root/autodl-fs/models"
LOCAL_MODEL_ROOT="$MyWorkDir/models"
MODEL_SUBDIR="OpenMOSS-Team"
REMOTE_MODELS="$REMOTE_MODEL_ROOT/$MODEL_SUBDIR"
LOCAL_MODELS="$LOCAL_MODEL_ROOT/$MODEL_SUBDIR"
SYNC_MARKER="$LOCAL_MODEL_ROOT/.sync_manifest"
COPY_PARALLEL="${COPY_PARALLEL:-8}"

MODEL_LIST=$(mktemp)
trap 'rm -f "$MODEL_LIST"' EXIT

manifest_of() {
    find "$1" -type f -printf '%P %s\n' | sort | md5sum | cut -d' ' -f1
}

signature_from_scan() {
    awk -F'\t' '{ print $2 " " $1 }' | sort | md5sum | cut -d' ' -f1
}

copy_one() {
    local entry="$1" size rel begin seconds
    size=${entry%%$'\t'*}
    rel=${entry#*$'\t'}
    begin=$(date +%s)
    printf '[%s] 开始 %s (%s)\n' "$(date '+%H:%M:%S')" "$rel" "$(mb "$size")"
    if install -D -p "$REMOTE_MODELS/$rel" "$LOCAL_MODELS/$rel"; then
        seconds=$(( $(date +%s) - begin ))
        printf '[%s] 完成 %s (用时 %ds)\n' "$(date '+%H:%M:%S')" "$rel" "$seconds"
    else
        printf '[%s] 失败 %s\n' "$(date '+%H:%M:%S')" "$rel" >&2
        return 1
    fi
}

if [ ! -d "$REMOTE_MODELS" ]; then
    log "错误: 找不到模型源目录 $REMOTE_MODELS"
    exit 1
fi

log "扫描网盘模型清单: $REMOTE_MODELS"
if ! ( cd "$REMOTE_MODELS" && find . -type f -printf '%s\t%P\n' ) > "$MODEL_LIST"; then
    log "错误: 无法读取网盘模型清单 $REMOTE_MODELS"
    exit 1
fi
REMOTE_SIGNATURE=$(signature_from_scan < "$MODEL_LIST")
FILE_COUNT=$(wc -l < "$MODEL_LIST" | tr -d ' ')
TOTAL_BYTES=$(awk -F'\t' '{ s += $1 } END { printf "%.0f", s }' "$MODEL_LIST")
if [ -z "$REMOTE_SIGNATURE" ] || [ "$FILE_COUNT" -eq 0 ]; then
    log "错误: 网盘模型清单为空或不可读 $REMOTE_MODELS"
    exit 1
fi
log "清单扫描完成: $FILE_COUNT 个文件, 共 $(mb "$TOTAL_BYTES")"

if [ -f "$SYNC_MARKER" ] && [ "$(cat "$SYNC_MARKER")" = "$REMOTE_SIGNATURE" ] \
    && [ -d "$LOCAL_MODELS" ] && [ "$(manifest_of "$LOCAL_MODELS")" = "$REMOTE_SIGNATURE" ]; then
    log "本地副本与网盘清单一致, 跳过同步"
else
    log "本地模型副本缺失或与网盘清单不一致, 删除旧副本后全量复制"
    rm -rf "$LOCAL_MODELS"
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
    if [ "$TOTAL_BYTES" -ge "$AVAIL_BYTES" ]; then
        log "错误: 本地盘空间不足: 需要 $(mb "$TOTAL_BYTES"), 删除旧副本后可用 $(mb "$AVAIL_BYTES")"
        exit 1
    fi
    mkdir -p "$LOCAL_MODELS"
    log "开始并行复制: $FILE_COUNT 个文件, $(mb "$TOTAL_BYTES"), 并行度 $COPY_PARALLEL"
    export REMOTE_MODELS LOCAL_MODELS
    export -f mb copy_one
    COPY_BEGIN=$(date +%s)
    if ! sort -t$'\t' -k1,1 -rn "$MODEL_LIST" |
        xargs -d '\n' -P "$COPY_PARALLEL" -I{} bash -c 'copy_one "$1"' _ {}; then
        log "错误: 本地模型复制失败, 不启动服务"
        exit 1
    fi
    COPY_SECONDS=$(( $(date +%s) - COPY_BEGIN ))
    if [ "$(manifest_of "$LOCAL_MODELS")" != "$REMOTE_SIGNATURE" ]; then
        log "错误: 本地模型清单校验失败, 不启动服务"
        exit 1
    fi
    if ! printf '%s\n' "$REMOTE_SIGNATURE" > "$SYNC_MARKER"; then
        log "错误: 写入同步标记失败 $SYNC_MARKER"
        exit 1
    fi
    log "复制完成: 用时 ${COPY_SECONDS}s, 平均 $(awk -v b="$TOTAL_BYTES" -v s="$COPY_SECONDS" 'BEGIN { printf "%.1f", (s > 0) ? b / s / 1e6 : 0 }') MB/s, 校验通过"
fi

# 运行时只允许从本地盘加载模型；网盘仅作为同步复制源。
export MODEL_ROOT_DIR="$LOCAL_MODEL_ROOT"
log "==> 模型来源: 本地盘 ($MODEL_ROOT_DIR/$MODEL_SUBDIR)"
# vocoder tokenizer 跟随模型来源目录，免去运行时连 HF Hub 下载。
export MOSS_TTS_AUDIO_TOKENIZER="$MODEL_ROOT_DIR/$MODEL_SUBDIR/MOSS-Audio-Tokenizer"

cd "$MyWorkDir/sglang-omni"
# 依赖同步(华为云镜像)。必须在 cd 之后执行,否则 uv 作用在调用者的 cwd 上。
# 镜像地址换掉会让缓存键对不上, 全量重下; 统一一处改。
log "同步依赖: uv sync"
# 用 --frozen: 版本完全按仓库里的 uv.lock。谁改了 pyproject 没跑 uv lock,
# 启动会当场失败, 不会静默装出另一组版本, 缓存也就不会被悄悄换掉。
uv sync --frozen --index https://repo.huaweicloud.com/repository/pypi/simple
source .venv/bin/activate

# --- 按显存选择配置 ---
if [ -z "$CONFIG" ]; then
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
