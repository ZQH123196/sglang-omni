#!/usr/bin/env bash
# 多模型 TTS 启动脚本: 环境准备 + 按所选模型 rsync 增量同步本地权重 + 按显存选配置 + pm2 托管。
#
# 用法:
#   bash start_tts.sh                                # 默认只启动 moss_local (MOSS-TTS-Local-v1.5)
#   TTS_MODELS="moss_tts" bash start_tts.sh          # 可选: moss_tts / moss_local / ming / zonos
#   TTS_MODELS="moss_local ming" bash start_tts.sh   # 多选时按顺序分配端口 8000, 8001, ...
#   MyWorkDir=/root/autodl-tmp bash start_tts.sh     # 指定本地工作根目录（默认 = 脚本所在仓库的父目录）
#   CONFIG=examples/configs/custom.yaml bash start_tts.sh  # 单模型覆盖配置；多选用 CONFIG_<KEY>
#   SKIP_CODE_SYNC=1 bash start_tts.sh               # 跳过 git 同步（本地分支/固定 commit 验证）
#   SYNC_PARALLEL=2 bash start_tts.sh                # 模型目录 rsync 并发上限（默认等于所选目录数）
#   PM2_LOCK_FILE=/tmp/trans-deploy-pm2.lock bash start_tts.sh      # PM2 启动段文件锁路径
#   PM2_LOCK_TIMEOUT_SECONDS=180 bash start_tts.sh                  # 等待 PM2 锁的超时秒数（默认 180）
#   SGLANG_OMNI_MPS_STATE_ROOT=/tmp/sglang-omni-mps-root bash start_tts.sh  # MPS 状态根目录
#   UV_SYNC_TIMEOUT_SECONDS=180 bash start_tts.sh                   # uv sync 超时秒数（默认 180）
#   SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD=1.0 bash start_tts.sh  # KV 准入阈值覆盖/关闭（1.0/none/off 关闭；MOSS-TTS Local 默认 0.98）
#
# 注意：--model-path 始终由所选模型 key 或 MODEL_PATH_<KEY> 决定，会覆盖 YAML 里的 model_path；
# 若使用自定义模型目录，请同时设置对应的 MODEL_PATH_<KEY>。
#
# 模型 key 与环境变量:
#   moss_tts   : 模型目录默认 OpenMOSS-Team/Moss-TTS-v1.5，可被 MODEL_PATH_MOSS_TTS 覆盖；
#                配套 tokenizer 目录默认 OpenMOSS-Team/MOSS-Audio-Tokenizer（MOSS_TTS_AUDIO_TOKENIZER）
#   moss_local : 模型目录默认 OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5，可被 MODEL_PATH_MOSS_LOCAL 覆盖；
#                配套 tokenizer 目录默认 OpenMOSS-Team/MOSS-Audio-Tokenizer-v2（需先存在于网盘，可用
#                MOSS_LOCAL_AUDIO_TOKENIZER_REL 覆盖；运行时注入 MOSS_TTS_LOCAL_AUDIO_TOKENIZER）
#   ming       : 模型目录默认 inclusionAI/Ming-3.0-tts-0.5B，可被 MODEL_PATH_MING 覆盖；自包含
#   zonos      : 模型目录默认 Zyphra-staging/Zonos3-Mini-Staging-Release，可被 MODEL_PATH_ZONOS 覆盖；自包含
#
# AutoDL 容器实例 Pro 没有独立数据盘（/root/autodl-tmp 是系统盘上的普通目录）。
# 默认 MyWorkDir 取本脚本所在仓库的父目录：标准实例 /root/autodl-tmp/sglang-omni → /root/autodl-tmp，
# Pro 的 /root/projects/sglang-omni → /root/projects；模型副本落在 $MyWorkDir/models。
# 需要把模型副本放到扩容系统盘或其它挂载点时，显式传 MyWorkDir=... 或 LOCAL_MODEL_ROOT=...。

# --- 公共函数 ---
log() {
    printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

mb() {
    awk -v b="$1" 'BEGIN { printf "%.1f MB", b / 1e6 }'
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$SCRIPT_DIR"
# 显式传入的 MyWorkDir 优先；否则按仓库位置推导（兼容标准实例与 Pro 单盘布局）。
export MyWorkDir="${MyWorkDir:-$(dirname "$REPO_DIR")}"
REMOTE_MODEL_ROOT="${REMOTE_MODEL_ROOT:-/root/autodl-fs/models}"
LOCAL_MODEL_ROOT="${LOCAL_MODEL_ROOT:-$MyWorkDir/models}"
REMOTE_MODEL_ROOT="${REMOTE_MODEL_ROOT%/}"
LOCAL_MODEL_ROOT="${LOCAL_MODEL_ROOT%/}"

cd "$REPO_DIR" || exit 1

# --- 代码同步 ---
# 部署机上的 sglang-omni 是纯镜像：分支固定 my-deploy，不得有本地提交或未提交改动。
#
# 旧实现先 `git pull --rebase` 再 `git switch my-deploy`：pull 拉的是"当时所在的
# 分支"，本地提交还会被 rebase 到新基线上。结果是本地提交不但留下来，SHA 也变了
# ——部署机上因此长出过 origin 上不存在的提交。改为先取远端、再切分支、最后硬对齐。
#
# AutoDL 的学术加速已停止维护, GitHub 直连常被掐断 TLS。直连失败时改走
# ghproxy 镜像（AutoDL 官方推荐的三方资源）。两路都失败就停下, 不拿旧提交继续跑。
# 需要验证本地分支/固定 commit（例如 Pro 上直接测特性分支）时传 SKIP_CODE_SYNC=1。
GITHUB_MIRROR="https://ghproxy.net/https://github.com/ZQH123196/sglang-omni.git"
if [ "${SKIP_CODE_SYNC:-0}" = "1" ]; then
    log "跳过代码同步 (SKIP_CODE_SYNC=1), 当前提交: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
else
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
fi

# --- 环境准备 ---
# 强制优先加载系统自带的（更新的）C++ 基础库
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
# uv 依赖统一落系统缓存。制作镜像时缓存随系统盘保存, 克隆机直接命中。
export UV_CACHE_DIR="$HOME/.cache/uv"
# 缓存与 venv 跨盘时, 硬链接跨不过去, 明确用复制模式。
export UV_LINK_MODE=copy

# --- 解析所选模型 ---
TTS_MODELS="${TTS_MODELS:-moss_local}"
# 逗号或空白分隔都接受
read -r -a RAW_MODELS <<< "$(printf '%s' "$TTS_MODELS" | tr ',' ' ')"
declare -a SELECTED_KEYS=()
declare -A SEEN_MODEL_KEYS=()
for raw_key in "${RAW_MODELS[@]}"; do
    [ -n "$raw_key" ] || continue
    lowered=$(printf '%s' "$raw_key" | tr '[:upper:]' '[:lower:]')
    case "$lowered" in
        moss_tts|moss_v15|moss) canon_key="moss_tts" ;;
        moss_tts_local|moss_local|moss-local) canon_key="moss_local" ;;
        ming3_tts|ming3|ming|ming-3.0-tts-0.5b) canon_key="ming" ;;
        zonos3|zonos3_mini|zonos) canon_key="zonos" ;;
        *)
            log "错误: 未知模型 '$raw_key'，可选: moss_tts / moss_local / ming / zonos"
            exit 1
            ;;
    esac
    if [ -n "${SEEN_MODEL_KEYS[$canon_key]:-}" ]; then
        log "错误: 模型 '$canon_key' 重复选择"
        exit 1
    fi
    SEEN_MODEL_KEYS["$canon_key"]=1
    SELECTED_KEYS+=("$canon_key")
done
if [ "${#SELECTED_KEYS[@]}" -eq 0 ]; then
    log "错误: TTS_MODELS 为空"
    exit 1
fi
if [ -n "${CONFIG:-}" ] && [ "${#SELECTED_KEYS[@]}" -gt 1 ]; then
    log "错误: CONFIG 只能配合单一模型；多选时请用 CONFIG_MOSS_TTS / CONFIG_MOSS_LOCAL / CONFIG_MING / CONFIG_ZONOS"
    exit 1
fi

# 端口配置在模型复制/依赖同步/删除旧 pm2 进程之前校验，配置写错时不动现有服务。
TTS_PORT_BASE="${TTS_PORT_BASE:-8000}"
case "$TTS_PORT_BASE" in
    ''|*[!0-9]*)
        log "错误: TTS_PORT_BASE 必须是整数端口号: $TTS_PORT_BASE"
        exit 1
        ;;
esac
if [ "$TTS_PORT_BASE" -lt 1 ] || [ "$TTS_PORT_BASE" -gt 65535 ]; then
    log "错误: TTS_PORT_BASE 超出端口范围: $TTS_PORT_BASE"
    exit 1
fi
if [ $((TTS_PORT_BASE + ${#SELECTED_KEYS[@]} - 1)) -gt 65535 ]; then
    log "错误: 本次 ${#SELECTED_KEYS[@]} 个模型的端口超出范围（起始 $TTS_PORT_BASE）"
    exit 1
fi

# --- 按显存选择默认配置（仅 moss_tts / moss_local 需要）---
VRAM_MIB=""
if command -v nvidia-smi &> /dev/null; then
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)
    if [ -z "$VRAM_MIB" ]; then
        echo "未读取到 GPU 显存，MOSS 配置回退到 prod"
    else
        case "$VRAM_MIB" in
            ''|*[!0-9]*)
                log "错误: 显存读数非法: $VRAM_MIB"
                exit 1
                ;;
        esac
        echo "检测到 GPU 显存: ${VRAM_MIB} MiB"
    fi
else
    echo "未检测到 nvidia-smi，MOSS 配置回退到 prod"
fi

model_app_name() {
    case "$1" in
        moss_tts) printf '%s' "sglang-omni" ;;
        moss_local) printf '%s' "sglang-omni-moss-local" ;;
        ming) printf '%s' "sglang-omni-ming" ;;
        zonos) printf '%s' "sglang-omni-zonos" ;;
    esac
}

model_path_rel() {
    case "$1" in
        moss_tts) printf '%s' "${MODEL_PATH_MOSS_TTS:-OpenMOSS-Team/Moss-TTS-v1.5}" ;;
        moss_local) printf '%s' "${MODEL_PATH_MOSS_LOCAL:-OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5}" ;;
        ming) printf '%s' "${MODEL_PATH_MING:-inclusionAI/Ming-3.0-tts-0.5B}" ;;
        zonos) printf '%s' "${MODEL_PATH_ZONOS:-Zyphra-staging/Zonos3-Mini-Staging-Release}" ;;
    esac
}

model_config_path() {
    local key="$1" explicit="" override_var=""
    case "$key" in
        moss_tts) override_var="CONFIG_MOSS_TTS" ;;
        moss_local) override_var="CONFIG_MOSS_LOCAL" ;;
        ming) override_var="CONFIG_MING" ;;
        zonos) override_var="CONFIG_ZONOS" ;;
    esac
    explicit="${!override_var:-}"
    if [ -z "$explicit" ] && [ "${#SELECTED_KEYS[@]}" -eq 1 ]; then
        explicit="${CONFIG:-}"
    fi
    if [ -n "$explicit" ]; then
        case "$explicit" in
            /*) ;;
            *) explicit="$REPO_DIR/$explicit" ;;
        esac
        if [ ! -f "$explicit" ]; then
            log "错误: 找不到配置文件 $explicit" >&2
            return 1
        fi
        printf '%s' "$explicit"
        return 0
    fi
    local rel=""
    case "$key" in
        moss_tts)
            if [ -z "$VRAM_MIB" ] || [ "$VRAM_MIB" -ge 80000 ]; then
                rel="examples/configs/moss_tts_prod.yaml"
            elif [ "$VRAM_MIB" -ge 46000 ]; then
                rel="examples/configs/moss_tts_48gb.yaml"
            elif [ "$VRAM_MIB" -ge 30000 ]; then
                rel="examples/configs/moss_tts_32gb.yaml"
            else
                rel="examples/configs/moss_tts_24gb.yaml"
            fi
            ;;
        moss_local)
            if [ -n "$VRAM_MIB" ] && [ "$VRAM_MIB" -ge 90000 ]; then
                rel="examples/configs/moss_tts_local_96gb_dp2.yaml"
            elif [ -z "$VRAM_MIB" ] || [ "$VRAM_MIB" -ge 80000 ]; then
                rel="examples/configs/moss_tts_local_prod.yaml"
            elif [ "$VRAM_MIB" -ge 46000 ]; then
                rel="examples/configs/moss_tts_local_48gb.yaml"
            else
                rel="examples/configs/moss_tts_local_non_streaming.yaml"
            fi
            ;;
        ming|zonos)
            printf '%s' ""
            return 0
            ;;
    esac
    if [ ! -f "$REPO_DIR/$rel" ]; then
        log "错误: 找不到配置文件 $REPO_DIR/$rel" >&2
        return 1
    fi
    printf '%s' "$REPO_DIR/$rel"
}

# --- 模型本地化 ---
# 网盘 /root/autodl-fs/models 是模型唯一事实源。只用选中的模型：按 TTS_MODELS 决定的
# 模型目录与配套 tokenizer，用 rsync 增量并发同步到本地盘。未选中的模型目录一概不扫描、
# 不同步、不删除。运行时只从本地盘加载。
# rsync 默认按 size+mtime 判断变更：未变文件跳过，同大小改内容会重传，源端删除的文件由
# --delete 清理。--whole-file --inplace 在本地盘混合/缓存态下最快（实测约 190 MB/s）。
# 若系统缺少 rsync 直接报错退出，不回退到全量拷贝。
DELAY_TOKENIZER_REL="${MOSS_TTS_AUDIO_TOKENIZER:-OpenMOSS-Team/MOSS-Audio-Tokenizer}"
LOCAL_TOKENIZER_REL="${MOSS_LOCAL_AUDIO_TOKENIZER_REL:-OpenMOSS-Team/MOSS-Audio-Tokenizer-v2}"

declare -a MODEL_DIRS=()
declare -A MODEL_DIR_SEEN=()
add_model_dir() {
    local rel="$1" label="$2"
    case "$rel" in
        ""|/*)
            log "错误: $label 必须是相对 $REMOTE_MODEL_ROOT 的目录路径，收到: $rel"
            exit 1
            ;;
    esac
    if [ -n "${MODEL_DIR_SEEN[$rel]:-}" ]; then
        return 0
    fi
    MODEL_DIR_SEEN["$rel"]=1
    MODEL_DIRS+=("$rel")
}

declare -A SELECTED_MODEL_REL=()
for key in "${SELECTED_KEYS[@]}"; do
    rel=$(model_path_rel "$key")
    SELECTED_MODEL_REL["$key"]="$rel"
    add_model_dir "$rel" "模型 $key"
done
if [ -n "${SEEN_MODEL_KEYS[moss_tts]:-}" ]; then
    add_model_dir "$DELAY_TOKENIZER_REL" "MOSS-TTS tokenizer"
fi
if [ -n "${SEEN_MODEL_KEYS[moss_local]:-}" ]; then
    add_model_dir "$LOCAL_TOKENIZER_REL" "MOSS-TTS Local tokenizer"
fi

log "选中模型: ${SELECTED_KEYS[*]}"
log "本地工作根 MyWorkDir=$MyWorkDir; 本地模型根 LOCAL_MODEL_ROOT=$LOCAL_MODEL_ROOT; 网盘源 $REMOTE_MODEL_ROOT"
for key in "${SELECTED_KEYS[@]}"; do
    rel="${SELECTED_MODEL_REL[$key]}"
    cfg=$(model_config_path "$key") || exit 1
    log "  $key: 模型目录=$rel, 本地路径=$LOCAL_MODEL_ROOT/$rel, 配置=${cfg:-<内置默认>}"
done

if ! command -v rsync >/dev/null 2>&1; then
    log "错误: 未找到 rsync，请先安装 rsync（如 apt-get install -y rsync）后重试"
    exit 1
fi
if [ "${#MODEL_DIRS[@]}" -eq 0 ]; then
    log "错误: MODEL_DIRS 为空，不启动服务"
    exit 1
fi
case "$LOCAL_MODEL_ROOT/" in
    "$REMOTE_MODEL_ROOT/"*)
        log "错误: LOCAL_MODEL_ROOT 不能与 REMOTE_MODEL_ROOT 相同或位于其下: $LOCAL_MODEL_ROOT"
        exit 1
        ;;
    *)
        ;;
esac

SYNC_PARALLEL="${SYNC_PARALLEL:-${#MODEL_DIRS[@]}}"
case "$SYNC_PARALLEL" in
    ''|*[!0-9]*|0)
        log "错误: SYNC_PARALLEL 必须是正整数: $SYNC_PARALLEL"
        exit 1
        ;;
    *)
        ;;
esac

for dir in "${MODEL_DIRS[@]}"; do
    remote_dir="$REMOTE_MODEL_ROOT/$dir"
    if [ ! -d "$remote_dir" ] || [ ! -r "$remote_dir" ]; then
        log "错误: 找不到或无法读取模型源目录 $remote_dir"
        exit 1
    fi
    if [ -z "$(find "$remote_dir" -type f -print -quit 2>/dev/null)" ]; then
        log "错误: 模型源目录为空或不可读 $remote_dir"
        exit 1
    fi
done

SYNC_OPTIONS=(-a --delete --whole-file --inplace --no-compress)
SYNC_STATS_PATTERN='^(Number of files|Number of created files|Number of deleted files|Number of regular files transferred|Total file size|Total transferred file size):'

# 空间校验按增量传输量计算：dry-run 只做元数据扫描，不写目标目录。
if ! mkdir -p "$LOCAL_MODEL_ROOT"; then
    log "错误: 无法创建本地模型根目录 $LOCAL_MODEL_ROOT"
    exit 1
fi
SYNC_BEGIN=$(date +%s)
NEED_BYTES=0
for dir in "${MODEL_DIRS[@]}"; do
    remote_dir="$REMOTE_MODEL_ROOT/$dir"
    local_dir="$LOCAL_MODEL_ROOT/$dir"
    if ! mkdir -p "$(dirname "$local_dir")"; then
        log "错误: 无法创建本地模型目录父路径 $(dirname "$local_dir")"
        exit 1
    fi
    if ! DRY_RUN_LOG=$(LC_ALL=C rsync "${SYNC_OPTIONS[@]}" --dry-run --stats "$remote_dir/" "$local_dir/" 2>&1); then
        log "错误: 无法计算增量同步空间需求: $dir"
        printf '%s\n' "$DRY_RUN_LOG" >&2
        exit 1
    fi
    transferred_bytes=$(printf '%s\n' "$DRY_RUN_LOG" | awk -F': ' '/^Total transferred file size:/ { gsub(/[^0-9]/, "", $2); print $2 }')
    if [ -z "$transferred_bytes" ]; then
        log "错误: 无法解析增量同步字节数: $dir"
        printf '%s\n' "$DRY_RUN_LOG" >&2
        exit 1
    fi
    NEED_BYTES=$(( NEED_BYTES + transferred_bytes ))
    log "增量空间需求: $dir 需传输 $(mb "$transferred_bytes")"
done
if ! AVAIL_BYTES=$(df --output=avail -B1 "$LOCAL_MODEL_ROOT" | tail -n 1); then
    log "错误: 无法读取本地盘可用空间 $LOCAL_MODEL_ROOT"
    exit 1
fi
case "$AVAIL_BYTES" in
    ''|*[!0-9]*)
        log "错误: 本地盘可用空间解析失败: $AVAIL_BYTES"
        exit 1
        ;;
    *)
        ;;
esac
if [ "$NEED_BYTES" -ge "$AVAIL_BYTES" ]; then
    log "错误: 本地盘空间不足: 本次增量需要 $(mb "$NEED_BYTES"), 可用 $(mb "$AVAIL_BYTES")"
    exit 1
fi

SYNC_LOG_DIR=$(mktemp -d "${TMPDIR:-/tmp}/start_tts_sync.XXXXXX") || {
    log "错误: 无法创建 rsync 日志临时目录"
    exit 1
}
cleanup_sync_logs() {
    rm -rf "$SYNC_LOG_DIR"
}
trap cleanup_sync_logs EXIT

run_model_dir_sync() {
    local dir="$1" log_file="$2" timing_file="$3"
    local begin_seconds end_seconds exit_code
    begin_seconds=$(date +%s)
    LC_ALL=C rsync "${SYNC_OPTIONS[@]}" --stats "$REMOTE_MODEL_ROOT/$dir/" "$LOCAL_MODEL_ROOT/$dir/" > "$log_file" 2>&1
    exit_code=$?
    end_seconds=$(date +%s)
    printf '%s %s\n' "$begin_seconds" "$end_seconds" > "$timing_file"
    return "$exit_code"
}

declare -a RUNNING_PIDS=()
declare -a RUNNING_DIRS=()
declare -A DIR_SYNC_STATUS=()
declare -A DIR_SYNC_SECONDS=()
declare -A DIR_SYNC_LOG=()
declare -A DIR_SYNC_TIMING=()

reap_one_sync_job() {
    local pid="${RUNNING_PIDS[0]}"
    local dir="${RUNNING_DIRS[0]}"
    local exit_code=0
    local begin_seconds=0 end_seconds=0
    wait "$pid" || exit_code=$?
    RUNNING_PIDS=("${RUNNING_PIDS[@]:1}")
    RUNNING_DIRS=("${RUNNING_DIRS[@]:1}")
    DIR_SYNC_STATUS["$dir"]="$exit_code"
    if [ -r "${DIR_SYNC_TIMING[$dir]}" ]; then
        read -r begin_seconds end_seconds < "${DIR_SYNC_TIMING[$dir]}"
        DIR_SYNC_SECONDS["$dir"]=$(( end_seconds - begin_seconds ))
    else
        DIR_SYNC_SECONDS["$dir"]=0
    fi
}

job_index=0
for dir in "${MODEL_DIRS[@]}"; do
    while [ "${#RUNNING_PIDS[@]}" -ge "$SYNC_PARALLEL" ]; do
        reap_one_sync_job
    done
    job_index=$((job_index + 1))
    log_file="$SYNC_LOG_DIR/$job_index.log"
    timing_file="$SYNC_LOG_DIR/$job_index.time"
    DIR_SYNC_LOG["$dir"]="$log_file"
    DIR_SYNC_TIMING["$dir"]="$timing_file"
    log "开始 rsync 增量同步: $dir"
    run_model_dir_sync "$dir" "$log_file" "$timing_file" &
    RUNNING_PIDS+=("$!")
    RUNNING_DIRS+=("$dir")
done
while [ "${#RUNNING_PIDS[@]}" -gt 0 ]; do
    reap_one_sync_job
done

FAILED_DIRS=()
for dir in "${MODEL_DIRS[@]}"; do
    exit_code="${DIR_SYNC_STATUS[$dir]}"
    seconds="${DIR_SYNC_SECONDS[$dir]}"
    log_file="${DIR_SYNC_LOG[$dir]}"
    if [ "$exit_code" -ne 0 ]; then
        log "错误: rsync 同步失败: $dir (exit=$exit_code, 用时 ${seconds}s)"
        while IFS= read -r line; do
            printf '    %s\n' "$line"
        done < "$log_file"
        FAILED_DIRS+=("$dir")
    else
        log "rsync 同步完成: $dir (用时 ${seconds}s)"
        grep -E "$SYNC_STATS_PATTERN" "$log_file" | while IFS= read -r line; do
            printf '    %s\n' "$line"
        done
    fi
done
SYNC_SECONDS=$(( $(date +%s) - SYNC_BEGIN ))
if [ "${#FAILED_DIRS[@]}" -gt 0 ]; then
    log "错误: 模型同步失败 (${FAILED_DIRS[*]}), 总用时 ${SYNC_SECONDS}s, 不启动服务"
    exit 1
fi
log "模型同步完成: 总用时 ${SYNC_SECONDS}s (含增量空间扫描), 预计传输 $(mb "$NEED_BYTES"), 并发上限 $SYNC_PARALLEL"
rm -rf "$SYNC_LOG_DIR"

# 运行时只允许从本地盘加载模型；网盘仅作为所选路径的同步复制源。
export MODEL_ROOT_DIR="$LOCAL_MODEL_ROOT"
for dir in "${MODEL_DIRS[@]}"; do
    if [ ! -d "$MODEL_ROOT_DIR/$dir" ]; then
        log "错误: 同步后本地模型目录缺失: $MODEL_ROOT_DIR/$dir, 不启动服务"
        exit 1
    fi
done
if [ -n "${SEEN_MODEL_KEYS[moss_tts]:-}" ]; then
    export MOSS_TTS_AUDIO_TOKENIZER="$LOCAL_MODEL_ROOT/$DELAY_TOKENIZER_REL"
else
    unset MOSS_TTS_AUDIO_TOKENIZER
fi
if [ -n "${SEEN_MODEL_KEYS[moss_local]:-}" ]; then
    export MOSS_TTS_LOCAL_AUDIO_TOKENIZER="$LOCAL_MODEL_ROOT/$LOCAL_TOKENIZER_REL"
else
    unset MOSS_TTS_LOCAL_AUDIO_TOKENIZER
fi
log "==> 模型来源: 本地盘 ($MODEL_ROOT_DIR; 使用路径: ${MODEL_DIRS[*]})"

# 依赖同步(华为云镜像)。必须在 cd 之后执行,否则 uv 作用在调用者的 cwd 上。
# 镜像地址换掉会让缓存键对不上, 全量重下; 统一一处改。
# 不强制 UV_OFFLINE=1: 缓存缺 wheel 时离线模式会秒退; 用明确超时暴露网络/缓存问题,
# 无卡阶段需提前预热并校验 uv 缓存。
UV_SYNC_TIMEOUT_SECONDS="${UV_SYNC_TIMEOUT_SECONDS:-180}"
case "$UV_SYNC_TIMEOUT_SECONDS" in
    ''|*[!0-9]*|0)
        log "错误: UV_SYNC_TIMEOUT_SECONDS 必须是正整数: $UV_SYNC_TIMEOUT_SECONDS"
        exit 1
        ;;
esac
if ! command -v timeout > /dev/null 2>&1; then
    log "错误: 未找到 timeout 命令(coreutils)，无法为 uv sync 设置超时"
    exit 1
fi
log "同步依赖: uv sync (超时 ${UV_SYNC_TIMEOUT_SECONDS}s)"
# 用 --frozen: 版本完全按仓库里的 uv.lock。谁改了 pyproject 没跑 uv lock,
# 启动会当场失败, 不会静默装出另一组版本, 缓存也就不会被悄悄换掉。
timeout --kill-after=10 "$UV_SYNC_TIMEOUT_SECONDS" uv sync --frozen --index https://repo.huaweicloud.com/repository/pypi/simple
uv_sync_exit=$?
if [ "$uv_sync_exit" -ne 0 ]; then
    if [ "$uv_sync_exit" -eq 124 ] || [ "$uv_sync_exit" -eq 137 ]; then
        log "错误: uv sync 超时 (${UV_SYNC_TIMEOUT_SECONDS}s, exit=$uv_sync_exit); 无卡阶段请先预热并校验 uv 缓存，不要盲目设置 UV_OFFLINE=1"
    else
        log "错误: uv sync 失败 (exit=$uv_sync_exit); 请检查网络/镜像与 uv 缓存，无卡阶段请先预热并校验 uv 缓存"
    fi
    exit 1
fi
source .venv/bin/activate

# --- pm2 托管 ---
# PM2 首次调用会拉起 God Daemon；同机部署脚本并发调用 pm2 会触发双 God Daemon 竞争。
# 用 flock 串行化整个 pm2 关键段，锁路径与等待超时可通过环境变量覆盖。
PM2_LOCK_FILE="${PM2_LOCK_FILE:-/tmp/trans-deploy-pm2.lock}"
PM2_LOCK_TIMEOUT_SECONDS="${PM2_LOCK_TIMEOUT_SECONDS:-180}"
case "$PM2_LOCK_TIMEOUT_SECONDS" in
    ''|*[!0-9]*)
        log "错误: PM2_LOCK_TIMEOUT_SECONDS 必须是非负整数: $PM2_LOCK_TIMEOUT_SECONDS"
        exit 1
        ;;
esac
if [ -z "$PM2_LOCK_FILE" ]; then
    log "错误: PM2_LOCK_FILE 不能为空"
    exit 1
fi
if ! command -v flock > /dev/null 2>&1; then
    log "错误: 未找到 flock 命令(util-linux)，无法串行化 pm2 启动"
    exit 1
fi
if ! exec 9>>"$PM2_LOCK_FILE" 2>/dev/null; then
    log "错误: 无法打开 PM2 锁文件: $PM2_LOCK_FILE"
    exit 1
fi
log "等待 PM2 启动锁: $PM2_LOCK_FILE (超时 ${PM2_LOCK_TIMEOUT_SECONDS}s)"
if ! flock -x -w "$PM2_LOCK_TIMEOUT_SECONDS" 9; then
    log "错误: 在 ${PM2_LOCK_TIMEOUT_SECONDS}s 内未获取到 PM2 启动锁 $PM2_LOCK_FILE; 同机另一个部署脚本可能正在操作 pm2"
    exit 1
fi
log "已获取 PM2 启动锁: $PM2_LOCK_FILE"

is_search_or_inspection_process() {
    case "${1##*/}" in
        grep|egrep|fgrep|rg|pgrep|pkill|awk|gawk|mawk|sed|ps)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

is_inline_shell_command_process() {
    local argv0_base="${1##*/}"
    shift
    case "$argv0_base" in
        bash|sh|dash|zsh|ksh)
            ;;
        *)
            return 1
            ;;
    esac
    local arg
    for arg in "$@"; do
        case "$arg" in
            -c|-?*c*)
                case "$arg" in
                    --*)
                        ;;
                    *)
                        return 0
                        ;;
                esac
                ;;
        esac
    done
    return 1
}

ps_args_match_active_tts_kind() {
    local requested_kind="$1" process_args="$2"
    local -a argv=()
    read -r -a argv <<< "$process_args" || true
    if [ "${#argv[@]}" -eq 0 ]; then
        return 1
    fi
    local argv0_base="${argv[0]##*/}"
    if is_search_or_inspection_process "$argv0_base"; then
        return 1
    fi
    if is_inline_shell_command_process "$argv0_base" "${argv[@]:1}"; then
        return 1
    fi
    # 进程实际可执行入口只可能在 argv[0]（直接执行）或 argv[1]（解释器执行脚本），
    # 只在这两个位置匹配，避免把 shell 命令文本或其它进程参数中的同名文字当成活跃进程。
    local is_serve=0 is_mps=0 index token_base next_token
    for index in 0 1; do
        [ "$index" -lt "${#argv[@]}" ] || continue
        token_base="${argv[$index]##*/}"
        next_token="${argv[$((index + 1))]:-}"
        if [ "$token_base" = "sgl-omni" ] && [ "$next_token" = "serve" ]; then
            is_serve=1
        fi
        case "$token_base" in
            nvidia-cuda-mps|nvidia-cuda-mps-*)
                is_mps=1
                ;;
        esac
    done
    case "$requested_kind" in
        serve) [ "$is_serve" -eq 1 ] ;;
        mps) [ "$is_mps" -eq 1 ] ;;
        all) [ "$is_serve" -eq 1 ] || [ "$is_mps" -eq 1 ] ;;
        *)
            log "错误: 未知的进程匹配类型: $requested_kind"
            return 2
            ;;
    esac
}

collect_active_tts_mps_processes() {
    local requested_kind="$1" snapshot line pid process_args
    if ! snapshot="$(ps -eo pid=,args=)"; then
        return 1
    fi
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        read -r pid process_args <<< "$line" || continue
        [ -n "${pid:-}" ] || continue
        if [ "$pid" = "$$" ] || [ "$pid" = "${BASHPID:-}" ]; then
            continue
        fi
        if ps_args_match_active_tts_kind "$requested_kind" "$process_args"; then
            printf '%s %s\n' "$pid" "$process_args"
        fi
    done <<< "$snapshot"
}

# MPS 状态目录路径使用引擎同一环境变量覆盖；默认与 root 用户下引擎默认路径一致。
MPS_STATE_ROOT_RAW="${SGLANG_OMNI_MPS_STATE_ROOT:-/tmp/sglang-omni-mps-root}"
MPS_STATE_ROOT="$MPS_STATE_ROOT_RAW"
while [ "${MPS_STATE_ROOT%/}" != "$MPS_STATE_ROOT" ]; do
    MPS_STATE_ROOT="${MPS_STATE_ROOT%/}"
done
case "$MPS_STATE_ROOT" in
    ""|/)
        log "错误: SGLANG_OMNI_MPS_STATE_ROOT 不能为空或根目录: $MPS_STATE_ROOT_RAW"
        exit 1
        ;;
    /*)
        ;;
    *)
        log "错误: SGLANG_OMNI_MPS_STATE_ROOT 必须是绝对路径: $MPS_STATE_ROOT_RAW"
        exit 1
        ;;
esac

clean_stale_mps_state_if_safe() {
    local active_processes
    if ! active_processes="$(collect_active_tts_mps_processes all)"; then
        log "错误: 无法检查活跃的 sgl-omni serve / nvidia-cuda-mps 进程"
        exit 1
    fi
    if [ -n "$active_processes" ]; then
        log "检测到活跃的 sgl-omni serve / nvidia-cuda-mps 进程, 跳过清理陈旧 MPS 状态目录 $MPS_STATE_ROOT:"
        local active_line
        while IFS= read -r active_line; do
            log "  $active_line"
        done <<< "$active_processes"
        return 0
    fi
    if [ ! -d "$MPS_STATE_ROOT" ]; then
        log "MPS 状态根目录不存在, 无需清理: $MPS_STATE_ROOT"
        return 0
    fi
    local -a stale_state_dirs=()
    local entry
    shopt -s nullglob
    for entry in "$MPS_STATE_ROOT"/GPU-*; do
        stale_state_dirs+=("$entry")
    done
    shopt -u nullglob
    if [ "${#stale_state_dirs[@]}" -eq 0 ]; then
        log "确认无活跃进程, 无陈旧 MPS 状态目录需要清理: $MPS_STATE_ROOT"
        return 0
    fi
    log "确认无活跃 sgl-omni serve / nvidia-cuda-mps 进程, 清理陈旧 MPS 状态目录 $MPS_STATE_ROOT:"
    local removed_count=0
    for entry in "${stale_state_dirs[@]}"; do
        if [ -L "$entry" ] || [ ! -d "$entry" ]; then
            log "  跳过非目录或符号链接项: $entry"
            continue
        fi
        log "  删除 $entry"
        if ! rm -rf -- "$entry"; then
            log "错误: 无法删除陈旧 MPS 状态目录: $entry"
            exit 1
        fi
        removed_count=$((removed_count + 1))
    done
    log "MPS 陈旧状态目录清理完成: 删除 $removed_count 个"
}

clean_stale_mps_state_if_safe

if ! command -v pm2 > /dev/null 2>&1; then
    if ! command -v npm > /dev/null 2>&1; then
        log "未找到 pm2, 也没有 npm 可用于安装。请先安装 Node.js/npm 后重试。"
        exit 1
    fi
    log "未找到 pm2, 使用 npmmirror 安装"
    npm install -g pm2 --registry=https://registry.npmmirror.com 9>&- || {
        log "pm2 安装失败"
        exit 1
    }
fi

# pm2 自己的日志默认不轮转, debug 级别的输出会写满系统盘。
if ! pm2 describe pm2-logrotate > /dev/null 2>&1 9>&-; then
    log "安装 pm2-logrotate (日志轮转)"
    npm_config_registry=https://registry.npmmirror.com pm2 install pm2-logrotate 9>&-
fi

# 旧版脚本用 nohup 直接拉起的实例会占住 :8000, 先让它优雅退出(回收子进程要时间)。
if ! pm2 describe sglang-omni > /dev/null 2>&1 9>&-; then
    if ! manual_serve_processes="$(collect_active_tts_mps_processes serve)"; then
        log "错误: 无法检查活跃的 sgl-omni serve 进程"
        exit 1
    fi
    if [ -n "$manual_serve_processes" ]; then
        log "停止旧的手工启动实例, 等待优雅退出 (最多 30s):"
        while IFS= read -r active_line; do
            active_pid="${active_line%% *}"
            log "  SIGTERM $active_line"
            kill "$active_pid" 2>/dev/null || true
        done <<< "$manual_serve_processes"
        for _ in $(seq 1 30); do
            if ! remaining_serve_processes="$(collect_active_tts_mps_processes serve)"; then
                log "错误: 无法检查旧实例退出状态"
                exit 1
            fi
            [ -z "$remaining_serve_processes" ] && break
            sleep 1
        done
        if [ -n "${remaining_serve_processes:-}" ]; then
            log "警告: 旧的手工启动实例 30s 后仍在运行, pm2 启动可能因端口被占而失败:"
            while IFS= read -r active_line; do
                log "  $active_line"
            done <<< "$remaining_serve_processes"
        fi
    fi
fi

# 每次重建进程, 保证参数/env 与本次模型选择一致, 并清零重启计数。
# 先清掉所有已知 TTS 进程，避免上次选择遗留的模型继续占显存/端口。
log "停止 pm2 中已有的 TTS 实例 (优雅退出最多等 30s)"
for app in sglang-omni sglang-omni-moss-local sglang-omni-ming sglang-omni-zonos; do
    pm2 delete "$app" > /dev/null 2>&1 9>&- || true
done

export TTS_REPO_DIR="$REPO_DIR"
FIRST_APP=""
for index in "${!SELECTED_KEYS[@]}"; do
    key="${SELECTED_KEYS[$index]}"
    app_name=$(model_app_name "$key")
    rel="${SELECTED_MODEL_REL[$key]}"
    cfg=$(model_config_path "$key") || exit 1
    port=$((TTS_PORT_BASE + index))
    if [ "$port" -gt 65535 ]; then
        log "错误: 分配端口超出范围: $port"
        exit 1
    fi
    export TTS_MODEL_KEY="$key"
    export TTS_APP_NAME="$app_name"
    export TTS_MODEL_PATH="$LOCAL_MODEL_ROOT/$rel"
    export TTS_PORT="$port"
    export CONFIG="$cfg"
    log "启动 pm2 进程: $app_name (model=$key, port=$port, model_path=$TTS_MODEL_PATH, config=${cfg:-<内置默认>})"
    pm2 start ecosystem.config.cjs --update-env 9>&- || {
        log "pm2 未能拉起 $app_name"
        exit 1
    }
    if [ -z "$FIRST_APP" ]; then
        FIRST_APP="$app_name"
    fi
done
pm2 save 9>&-
if ! flock -u 9; then
    log "错误: 释放 PM2 启动锁失败: $PM2_LOCK_FILE"
    exit 1
fi
exec 9>&-
log "已释放 PM2 启动锁: $PM2_LOCK_FILE"
if [ "${#SELECTED_KEYS[@]}" -eq 1 ]; then
    log "pm2 已接管, 下面是日志 (Ctrl-C 只退出日志追踪, 服务继续运行)"
    pm2 logs "$FIRST_APP"
else
    log "pm2 已接管 ${#SELECTED_KEYS[@]} 个模型进程 (${SELECTED_KEYS[*]}), 下面是日志 (Ctrl-C 只退出日志追踪, 服务继续运行)"
    pm2 logs
fi

# --- 常用运维命令 ---
# pm2 status
# pm2 restart sglang-omni
# pm2 stop sglang-omni
# pm2 logs sglang-omni --lines 200
# pm2 flush
# 模型同步使用 rsync 增量同步；网盘更新后重跑只传差异，无需手动清理本地副本
# SYNC_PARALLEL=2 bash start_tts.sh           # 限制模型目录并发同步数
# TTS_MODELS="moss_local" bash start_tts.sh   # 只启动 MOSS-TTS-Local
# TTS_MODELS="ming" bash start_tts.sh         # 只启动 Ming-3.0-tts-0.5B（端口 8000）
# TTS_MODELS="moss_tts moss_local" bash start_tts.sh  # 两个模型：8000 / 8001
# sudo nvidia-smi --gpu-reset -i 0
