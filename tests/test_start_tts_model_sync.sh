#!/usr/bin/env bash
# 纯本地 tmp 目录测试 start_tts.sh 的 rsync 并发增量模型同步（不触网、不启动真实服务）。
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REAL_RSYNC="$(command -v rsync)"
TEST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/start_tts_sync_test.XXXXXX")"
trap 'rm -rf "$TEST_ROOT"' EXIT

PASS_COUNT=0
FAIL_COUNT=0

fail() {
    printf 'FAIL: %b\n' "$*" >&2
    exit 1
}

assert_status() {
    local expected="$1"
    [ "$RUN_STATUS" -eq "$expected" ] || fail "期望退出码 $expected, 实际 $RUN_STATUS\n脚本输出:\n$OUTPUT"
}

assert_output_contains() {
    case "$OUTPUT" in
        *"$1"*) ;;
        *) fail "脚本输出缺少: $1\n脚本输出:\n$OUTPUT" ;;
    esac
}

assert_output_not_contains() {
    case "$OUTPUT" in
        *"$1"*) fail "脚本输出不应包含: $1\n脚本输出:\n$OUTPUT" ;;
        *) ;;
    esac
}

assert_files_equal() {
    cmp -s "$1" "$2" || fail "文件内容不一致: $1 vs $2"
}

assert_file_stat() {
    local file_path="$1" expected="$2"
    local actual
    actual="$(stat -c '%i|%y|%z' "$file_path")" || fail "无法读取文件状态: $file_path"
    [ "$actual" = "$expected" ] || fail "文件状态变化: $file_path\n期望: $expected\n实际: $actual"
}

populate_uv_cache() {
    local cache_root="${1:-$CASE/uv-cache}"
    mkdir -p "$cache_root/archive-v0/stub"
    local pkg version found
    for pkg in decord av soundfile soxr librosa torchaudio torchcodec safetensors; do
        found=0
        while IFS= read -r version; do
            [ -n "$version" ] || continue
            found=1
            mkdir -p "$cache_root/archive-v0/stub/${pkg}-${version}.dist-info"
        done < <(awk -v pkg="$pkg" '
            $0 == "name = \"" pkg "\"" { matched = 1; next }
            matched && /^\[\[package\]\]/ { matched = 0; next }
            matched && /^version = "/ {
                line = $0
                sub(/^version = "/, "", line)
                sub(/"$/, "", line)
                print line
                matched = 0
            }
        ' "$CASE/repo/uv.lock")
        [ "$found" -eq 1 ] || fail "测试构造错误: uv.lock 缺少 $pkg 版本"
    done
}

new_case() {
    CASE="$TEST_ROOT/$1"
    mkdir -p "$CASE/bin" "$CASE/repo/.venv/bin" "$CASE/repo/examples/configs" "$CASE/remote" "$CASE/work" "$CASE/home" "$CASE/tmp"
    cp "$REPO_DIR/start_tts.sh" "$CASE/repo/start_tts.sh"
    cp "$REPO_DIR/uv.lock" "$CASE/repo/uv.lock"
    cp "$REPO_DIR"/examples/configs/moss_tts_local*.yaml "$CASE/repo/examples/configs/"
    : > "$CASE/repo/.venv/bin/activate"
    cat > "$CASE/repo/.venv/bin/python" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = "-c" ]; then
    printf '3.12.3\n'
    exit 0
fi
exit 1
EOF
    chmod +x "$CASE/repo/.venv/bin/python"
    cat > "$CASE/bin/uv" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    cat > "$CASE/bin/pm2" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${PM2_CALL_LOG:?}"
exit 0
EOF
    cat > "$CASE/bin/git" <<'EOF'
#!/usr/bin/env bash
if [ -n "${GIT_CALL_LOG:-}" ]; then
    printf '%s\n' "$*" >> "$GIT_CALL_LOG"
fi
case "${1:-}" in
    rev-parse) printf 'test\n' ;;
    rev-list) printf '0\n' ;;
    status) ;;
    *) printf 'test\n' ;;
esac
exit 0
EOF
    cat > "$CASE/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
exit 1
EOF
    chmod +x "$CASE/bin/uv" "$CASE/bin/pm2" "$CASE/bin/git" "$CASE/bin/nvidia-smi"
    populate_uv_cache "$CASE/uv-cache"
    EXTRA_ENV=()
}

make_model_dir() {
    local rel="$1"
    mkdir -p "$CASE/remote/$rel/nested"
    head -c 32768 /dev/urandom > "$CASE/remote/$rel/weights.bin"
    printf '{"model":"%s"}\n' "$rel" > "$CASE/remote/$rel/config.json"
    printf 'nested %s\n' "$rel" > "$CASE/remote/$rel/nested/extra.txt"
}

run_sync_case() {
    local path_value="${1:-$CASE/bin:$PATH}"
    local tts_env=("TTS_MODELS=${TEST_TTS_MODELS:-ming zonos}")
    if [ "${TEST_USE_DEFAULT_MODELS:-0}" = "1" ]; then
        tts_env=()
    fi
    local -a skip_code_env=("SKIP_CODE_SYNC=1")
    if [ "${TEST_SKIP_CODE_SYNC:-1}" = "0" ]; then
        skip_code_env=()
    fi
    OUTPUT="$(env -i \
        PATH="$path_value" \
        HOME="$CASE/home" \
        TMPDIR="$CASE/tmp" \
        UV_CACHE_DIR="${TEST_UV_CACHE_DIR:-$CASE/uv-cache}" \
        ${skip_code_env[@]+"${skip_code_env[@]}"} \
        MyWorkDir="$CASE/work" \
        REMOTE_MODEL_ROOT="$CASE/remote" \
        LOCAL_MODEL_ROOT="$CASE/work/models" \
        ${tts_env[@]+"${tts_env[@]}"} \
        MODEL_PATH_MING="${TEST_MODEL_PATH_MING:-ming-tts}" \
        MODEL_PATH_ZONOS="${TEST_MODEL_PATH_ZONOS:-zonos-tts}" \
        PM2_CALL_LOG="$CASE/pm2.log" \
        PM2_LOCK_FILE="$CASE/tmp/trans-deploy-pm2.lock" \
        PM2_LOCK_TIMEOUT_SECONDS=10 \
        SGLANG_OMNI_MPS_STATE_ROOT="$CASE/tmp/sglang-omni-mps-root" \
        ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
        bash "$CASE/repo/start_tts.sh" 2>&1)"
    RUN_STATUS=$?
}

assert_pm2_starts() {
    local expected_count="$1"
    local actual_count
    actual_count="$(grep -c '^start ' "$CASE/pm2.log" 2>/dev/null || true)"
    [ "$actual_count" = "$expected_count" ] || fail "pm2 start 次数应为 $expected_count, 实际 $actual_count"
}

assert_pm2_not_started() {
    if [ -s "$CASE/pm2.log" ]; then
        fail "模型同步失败后不应调用 pm2:\n$(cat "$CASE/pm2.log")"
    fi
}

test_first_sync_parallel_and_complete() {
    new_case first_sync
    make_model_dir ming-tts
    make_model_dir zonos-tts
    mkdir -p "$CASE/parbin" "$CASE/trace"
    cat > "$CASE/parbin/rsync" <<'EOF'
#!/usr/bin/env bash
for arg in "$@"; do
    case "$arg" in
        --dry-run) exec "$REAL_RSYNC_PATH" "$@" ;;
        *) ;;
    esac
done
src="${*: -2:1}"
src="${src%/}"
name="${src##*/}"
touch "$WRAPPER_TRACE_DIR/$name.started"
attempt=0
while true; do
    all_started=1
    for expected in $WRAPPER_EXPECT_DIRS; do
        [ -f "$WRAPPER_TRACE_DIR/$expected.started" ] || all_started=0
    done
    [ "$all_started" -eq 1 ] && break
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 50 ]; then
        touch "$WRAPPER_TRACE_DIR/$name.timeout"
        break
    fi
    sleep 0.1
done
exec "$REAL_RSYNC_PATH" "$@"
EOF
    chmod +x "$CASE/parbin/rsync"
    EXTRA_ENV=(
        "REAL_RSYNC_PATH=$REAL_RSYNC"
        "WRAPPER_TRACE_DIR=$CASE/trace"
        "WRAPPER_EXPECT_DIRS=ming-tts zonos-tts"
    )
    run_sync_case "$CASE/parbin:$CASE/bin:$PATH"
    assert_status 0
    if compgen -G "$CASE/trace/*.timeout" > /dev/null; then
        fail "rsync 未并发启动: $(ls "$CASE/trace")"
    fi
    for dir in ming-tts zonos-tts; do
        for rel in weights.bin config.json nested/extra.txt; do
            assert_files_equal "$CASE/remote/$dir/$rel" "$CASE/work/models/$dir/$rel"
        done
    done
    assert_pm2_starts 2
    assert_output_contains "模型同步完成: 总用时"
    if compgen -G "$CASE/tmp/start_tts_sync.*" > /dev/null; then
        fail "同步日志临时目录未清理"
    fi
}

test_default_tts_models_is_moss_local() {
    new_case default_moss_local
    make_model_dir "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
    make_model_dir "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
    make_model_dir "OpenMOSS-Team/Moss-TTS-v1.5"
    TEST_USE_DEFAULT_MODELS=1
    run_sync_case
    TEST_USE_DEFAULT_MODELS=0
    assert_status 0
    assert_output_contains "选中模型: moss_local"
    assert_output_not_contains "OpenMOSS-Team/Moss-TTS-v1.5"
    for rel in weights.bin config.json nested/extra.txt; do
        assert_files_equal \
            "$CASE/remote/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5/$rel" \
            "$CASE/work/models/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5/$rel"
        assert_files_equal \
            "$CASE/remote/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2/$rel" \
            "$CASE/work/models/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2/$rel"
    done
    [ ! -e "$CASE/work/models/OpenMOSS-Team/Moss-TTS-v1.5" ] \
        || fail "默认 moss_local 不应同步 moss_tts 目录"
    assert_pm2_starts 1
}

test_second_run_is_idempotent() {
    new_case idempotent_rerun
    make_model_dir ming-tts
    make_model_dir zonos-tts
    run_sync_case
    assert_status 0
    local before_stat
    before_stat="$(stat -c '%i|%y|%z' "$CASE/work/models/ming-tts/weights.bin")"
    : > "$CASE/pm2.log"
    run_sync_case
    assert_status 0
    assert_output_contains "Number of regular files transferred: 0"
    assert_output_contains "Total transferred file size: 0 bytes"
    assert_file_stat "$CASE/work/models/ming-tts/weights.bin" "$before_stat"
    assert_pm2_starts 2
}

test_single_file_same_size_content_change() {
    new_case same_size_change
    mkdir -p "$CASE/remote/ming-tts/nested" "$CASE/remote/zonos-tts"
    head -c 262144 /dev/urandom > "$CASE/remote/ming-tts/weights.bin"
    printf '{"revision":1,"value":"aaaaaaaa"}' > "$CASE/remote/ming-tts/token.json"
    printf 'nested\n' > "$CASE/remote/ming-tts/nested/extra.txt"
    printf 'zonos\n' > "$CASE/remote/zonos-tts/config.json"
    run_sync_case
    assert_status 0
    local before_untouched
    before_untouched="$(stat -c '%i|%y|%z' "$CASE/work/models/ming-tts/weights.bin")"
    local new_content='{"revision":2,"value":"bbbbbbbb"}'
    local old_size new_size
    old_size="$(wc -c < "$CASE/remote/ming-tts/token.json" | tr -d ' ')"
    new_size="$(printf '%s' "$new_content" | wc -c | tr -d ' ')"
    [ "$old_size" = "$new_size" ] || fail "测试构造错误: 新旧内容字节数不同"
    printf '%s' "$new_content" > "$CASE/remote/ming-tts/token.json"
    touch -d "@$(( $(stat -c %Y "$CASE/remote/ming-tts/token.json") + 10 ))" "$CASE/remote/ming-tts/token.json"
    run_sync_case
    assert_status 0
    assert_output_contains "Number of regular files transferred: 1"
    assert_output_contains "Total transferred file size: $new_size bytes"
    assert_output_contains "Number of created files: 0"
    printf '%s' "$new_content" > "$CASE/expected-token.json"
    assert_files_equal "$CASE/expected-token.json" "$CASE/work/models/ming-tts/token.json"
    assert_file_stat "$CASE/work/models/ming-tts/weights.bin" "$before_untouched"
}

test_source_deletion_cleans_local() {
    new_case source_delete
    make_model_dir ming-tts
    make_model_dir zonos-tts
    run_sync_case
    assert_status 0
    rm "$CASE/remote/ming-tts/nested/extra.txt"
    run_sync_case
    assert_status 0
    [ ! -e "$CASE/work/models/ming-tts/nested/extra.txt" ] || fail "--delete 未清理本地残留文件"
    assert_output_contains "Number of deleted files: 1"
    assert_files_equal "$CASE/remote/ming-tts/weights.bin" "$CASE/work/models/ming-tts/weights.bin"
}

test_unselected_model_dir_untouched() {
    new_case unselected_untouched
    make_model_dir ming-tts
    make_model_dir zonos-tts
    make_model_dir unselected-model
    mkdir -p "$CASE/work/models/zonos-tts" "$CASE/work/models/unselected-model"
    printf 'keep zonos\n' > "$CASE/work/models/zonos-tts/keep.txt"
    printf 'extra zonos\n' > "$CASE/work/models/zonos-tts/should-stay.txt"
    printf 'keep unselected\n' > "$CASE/work/models/unselected-model/keep.txt"
    local before_tree
    before_tree="$(cd "$CASE" && find remote/zonos-tts remote/unselected-model work/models/zonos-tts work/models/unselected-model -printf '%p|%s|%T@\n' | sort)"
    TEST_TTS_MODELS="ming"
    run_sync_case
    assert_status 0
    assert_files_equal "$CASE/remote/ming-tts/weights.bin" "$CASE/work/models/ming-tts/weights.bin"
    local after_tree
    after_tree="$(cd "$CASE" && find remote/zonos-tts remote/unselected-model work/models/zonos-tts work/models/unselected-model -printf '%p|%s|%T@\n' | sort)"
    [ "$before_tree" = "$after_tree" ] || fail "未选中模型目录被触碰\n之前:\n$before_tree\n之后:\n$after_tree"
    assert_output_not_contains "zonos-tts"
    assert_output_not_contains "unselected-model"
}

test_rsync_failure_fails_without_starting_service() {
    new_case rsync_failure
    make_model_dir ming-tts
    make_model_dir zonos-tts
    mkdir -p "$CASE/failbin"
    cat > "$CASE/failbin/rsync" <<'EOF'
#!/usr/bin/env bash
for arg in "$@"; do
    case "$arg" in
        --dry-run) exec "$REAL_RSYNC_PATH" "$@" ;;
        *) ;;
    esac
done
for arg in "$@"; do
    case "$arg" in
        */zonos-tts/)
            printf '模拟 rsync 失败\n' >&2
            exit 23
            ;;
        *) ;;
    esac
done
exec "$REAL_RSYNC_PATH" "$@"
EOF
    chmod +x "$CASE/failbin/rsync"
    EXTRA_ENV=("REAL_RSYNC_PATH=$REAL_RSYNC")
    run_sync_case "$CASE/failbin:$CASE/bin:$PATH"
    [ "$RUN_STATUS" -ne 0 ] || fail "rsync 失败时脚本应返回非零"
    assert_output_contains "rsync 同步失败: zonos-tts"
    assert_output_contains "rsync 同步完成: ming-tts"
    assert_output_contains "不启动服务"
    assert_pm2_not_started
}

test_missing_rsync_fails_fast() {
    new_case missing_rsync
    make_model_dir ming-tts
    mkdir -p "$CASE/minbin"
    local cmd cmd_path
    for cmd in bash dirname date tr awk sed grep find wc sort cut md5sum mkdir rm df head tail sleep cat stat; do
        cmd_path="$(command -v "$cmd" || true)"
        if [ -n "$cmd_path" ]; then
            ln -s "$cmd_path" "$CASE/minbin/$cmd"
        fi
    done
    ln -sf "$CASE/bin/git" "$CASE/minbin/git"
    ln -sf "$CASE/bin/uv" "$CASE/minbin/uv"
    ln -sf "$CASE/bin/pm2" "$CASE/minbin/pm2"
    [ ! -e "$CASE/minbin/rsync" ] || fail "测试构造错误: minbin 中存在 rsync"
    run_sync_case "$CASE/minbin"
    [ "$RUN_STATUS" -ne 0 ] || fail "缺少 rsync 时脚本应返回非零"
    assert_output_contains "未找到 rsync"
    assert_pm2_not_started
}

test_prep_only_skips_pm2_and_gpu() {
    new_case prep_only
    make_model_dir ming-tts
    make_model_dir zonos-tts
    local mps_root="$CASE/tmp/sglang-omni-mps-root"
    mkdir -p "$mps_root/GPU-stale"
    EXTRA_ENV=("PREP_ONLY=1")
    run_sync_case
    assert_status 0
    assert_output_contains "PREP_ONLY=1 无卡前置准备模式: 跳过 GPU 显存探测"
    assert_output_contains "uv 离线缓存快检通过"
    assert_output_contains "MPS 陈旧状态目录清理完成: 删除 1 个"
    assert_output_contains "PREP_ONLY=1 无卡前置准备完成"
    assert_output_not_contains "启动 pm2 进程"
    [ ! -e "$CASE/pm2.log" ] || fail "PREP_ONLY 不应调用 pm2:\n$(cat "$CASE/pm2.log")"
    assert_pm2_not_started
    [ ! -e "$mps_root/GPU-stale" ] || fail "PREP_ONLY 应清理陈旧 MPS 状态目录"
    for dir in ming-tts zonos-tts; do
        assert_files_equal "$CASE/remote/$dir/weights.bin" "$CASE/work/models/$dir/weights.bin"
        assert_files_equal "$CASE/remote/$dir/config.json" "$CASE/work/models/$dir/config.json"
    done
    [ -f "$CASE/work/models/.start_tts_model_sync/ming-tts.local.list" ] || fail "PREP_ONLY 应写入本地模型同步清单"
}

test_skip_code_sync_skips_git_alignment() {
    new_case skip_code_sync
    make_model_dir ming-tts
    make_model_dir zonos-tts
    EXTRA_ENV=("GIT_CALL_LOG=$CASE/git.log")
    run_sync_case
    assert_status 0
    assert_output_contains "跳过代码同步 (SKIP_CODE_SYNC=1)"
    if grep -Eq '^(fetch|switch|reset|rev-list)' "$CASE/git.log" 2>/dev/null; then
        fail "SKIP_CODE_SYNC=1 不应执行代码对齐命令:\n$(cat "$CASE/git.log")"
    fi
    assert_pm2_starts 2
}

test_default_code_sync_still_aligns() {
    new_case default_code_sync
    make_model_dir ming-tts
    make_model_dir zonos-tts
    TEST_SKIP_CODE_SYNC=0
    EXTRA_ENV=("GIT_CALL_LOG=$CASE/git.log")
    run_sync_case
    assert_status 0
    assert_output_contains "同步代码: 对齐到 my-deploy"
    assert_output_contains "代码同步完成"
    if [ ! -f "$CASE/git.log" ]; then
        fail "默认模式应调用 git 同步"
    fi
    grep -q '^fetch origin my-deploy$' "$CASE/git.log" || fail "默认模式应 fetch my-deploy:\n$(cat "$CASE/git.log")"
    grep -q '^reset --hard FETCH_HEAD$' "$CASE/git.log" || fail "默认模式应硬对齐 FETCH_HEAD:\n$(cat "$CASE/git.log")"
    assert_pm2_starts 2
}

test_model_sync_skip_when_manifest_matches() {
    new_case fastboot_match
    make_model_dir ming-tts
    make_model_dir zonos-tts
    EXTRA_ENV=("PREP_ONLY=1")
    run_sync_case
    assert_status 0
    assert_pm2_not_started

    mkdir -p "$CASE/forbidbin"
    cat > "$CASE/forbidbin/rsync" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${RSYNC_CALL_LOG:?}"
exit 99
EOF
    chmod +x "$CASE/forbidbin/rsync"
    local before_stat
    before_stat="$(stat -c '%i|%y|%z' "$CASE/work/models/zonos-tts/weights.bin")"
    : > "$CASE/pm2.log"
    EXTRA_ENV=(
        "SKIP_MODEL_SYNC_IF_MATCH=1"
        "RSYNC_CALL_LOG=$CASE/rsync.log"
    )
    run_sync_case "$CASE/forbidbin:$CASE/bin:$PATH"
    assert_status 0
    assert_output_contains "模型同步跳过 (SKIP_MODEL_SYNC_IF_MATCH=1, 本地文件清单与上次同步一致): ming-tts zonos-tts"
    assert_output_contains "模型同步完成: 全部 2 个目录本地文件清单匹配，跳过 rsync"
    if [ -s "$CASE/rsync.log" ]; then
        fail "清单匹配时不应调用 rsync:\n$(cat "$CASE/rsync.log")"
    fi
    assert_file_stat "$CASE/work/models/zonos-tts/weights.bin" "$before_stat"
    assert_pm2_starts 2
}

test_model_sync_mismatch_syncs_only_changed_dir() {
    new_case fastboot_local_mismatch
    make_model_dir ming-tts
    make_model_dir zonos-tts
    EXTRA_ENV=("PREP_ONLY=1")
    run_sync_case
    assert_status 0

    printf 'corrupted-local\n' > "$CASE/work/models/ming-tts/config.json"
    local zonos_stat
    zonos_stat="$(stat -c '%i|%y|%z' "$CASE/work/models/zonos-tts/weights.bin")"
    : > "$CASE/pm2.log"
    EXTRA_ENV=("SKIP_MODEL_SYNC_IF_MATCH=1")
    run_sync_case
    assert_status 0
    assert_output_contains "模型同步跳过 (SKIP_MODEL_SYNC_IF_MATCH=1, 本地文件清单与上次同步一致): zonos-tts"
    assert_output_contains "模型本地清单未匹配或缺失，仍需 rsync 同步: ming-tts"
    assert_output_contains "rsync 同步完成: ming-tts"
    assert_output_not_contains "开始 rsync 增量同步: zonos-tts"
    assert_files_equal "$CASE/remote/ming-tts/config.json" "$CASE/work/models/ming-tts/config.json"
    assert_file_stat "$CASE/work/models/zonos-tts/weights.bin" "$zonos_stat"
    assert_pm2_starts 2
}

test_model_sync_mismatch_detects_remote_change() {
    new_case fastboot_remote_mismatch
    make_model_dir ming-tts
    make_model_dir zonos-tts
    EXTRA_ENV=("PREP_ONLY=1")
    run_sync_case
    assert_status 0

    printf '{"model":"updated"}\n' > "$CASE/remote/zonos-tts/config.json"
    touch -d "@$(( $(stat -c %Y "$CASE/remote/zonos-tts/config.json") + 10 ))" "$CASE/remote/zonos-tts/config.json"
    : > "$CASE/pm2.log"
    EXTRA_ENV=("SKIP_MODEL_SYNC_IF_MATCH=1")
    run_sync_case
    assert_status 0
    assert_output_contains "模型同步跳过 (SKIP_MODEL_SYNC_IF_MATCH=1, 本地文件清单与上次同步一致): ming-tts"
    assert_output_contains "模型本地清单未匹配或缺失，仍需 rsync 同步: zonos-tts"
    assert_output_contains "rsync 同步完成: zonos-tts"
    assert_files_equal "$CASE/remote/zonos-tts/config.json" "$CASE/work/models/zonos-tts/config.json"
    assert_pm2_starts 2
}

test_model_sync_requires_manifest_not_directory_only() {
    new_case fastboot_no_manifest
    make_model_dir ming-tts
    make_model_dir zonos-tts
    mkdir -p "$CASE/work/models/ming-tts" "$CASE/work/models/zonos-tts"
    printf 'stale\n' > "$CASE/work/models/ming-tts/weights.bin"
    EXTRA_ENV=("SKIP_MODEL_SYNC_IF_MATCH=1")
    run_sync_case
    assert_status 0
    assert_output_contains "模型本地清单未匹配或缺失，仍需 rsync 同步: ming-tts zonos-tts"
    assert_output_contains "rsync 同步完成: ming-tts"
    assert_output_contains "rsync 同步完成: zonos-tts"
    assert_files_equal "$CASE/remote/ming-tts/weights.bin" "$CASE/work/models/ming-tts/weights.bin"
    assert_files_equal "$CASE/remote/zonos-tts/weights.bin" "$CASE/work/models/zonos-tts/weights.bin"
    assert_pm2_starts 2
}

test_uv_cache_missing_package_warns_without_offline() {
    new_case uv_missing_online
    make_model_dir ming-tts
    make_model_dir zonos-tts
    rm -rf "$CASE/uv-cache/archive-v0/stub/decord-"*.dist-info
    run_sync_case
    assert_status 0
    assert_output_contains "uv 离线缓存快检缺少关键包: decord"
    assert_output_contains "修复步骤: 在无卡阶段不要设置 UV_OFFLINE=1"
    assert_output_contains "当前未强制离线"
    assert_output_contains "uv sync"
    assert_pm2_starts 2
}

test_uv_cache_missing_package_offline_fails_with_hint() {
    new_case uv_missing_offline
    make_model_dir ming-tts
    make_model_dir zonos-tts
    rm -rf "$CASE/uv-cache/archive-v0/stub/decord-"*.dist-info
    EXTRA_ENV=("UV_OFFLINE=1")
    run_sync_case
    [ "$RUN_STATUS" -ne 0 ] || fail "UV_OFFLINE=1 且缓存缺关键包时应快速失败"
    assert_output_contains "uv 离线缓存快检缺少关键包: decord"
    assert_output_contains "当前设置 UV_OFFLINE=1 但缓存缺少关键包"
    assert_output_contains "请先在无卡阶段预热 uv 缓存"
    assert_pm2_not_started
    if [ -s "$CASE/uv.log" ]; then
        fail "离线缺包应在盲跑 uv sync 前拦截:\n$(cat "$CASE/uv.log")"
    fi
}

test_uv_cache_metadata_only_counts_as_missing() {
    new_case uv_metadata_only
    make_model_dir ming-tts
    make_model_dir zonos-tts
    rm -rf "$CASE/uv-cache/archive-v0/stub/decord-"*.dist-info
    mkdir -p "$CASE/uv-cache/wheels-v6/pypi/decord" \
        "$CASE/uv-cache/wheels-v6/index/abc123/decord"
    : > "$CASE/uv-cache/wheels-v6/pypi/decord/0.6.0-py3-none-manylinux2010_x86_64.msgpack"
    : > "$CASE/uv-cache/wheels-v6/pypi/decord/0.6.0-py3-none-manylinux2010_x86_64.http"
    : > "$CASE/uv-cache/wheels-v6/index/abc123/decord/0.6.0-py3-none-manylinux2010_x86_64.msgpack"
    ln -s "$CASE/uv-cache/nonexistent-target" \
        "$CASE/uv-cache/wheels-v6/pypi/decord/0.6.0-py3-none-manylinux2010_x86_64-dangling"
    EXTRA_ENV=("UV_OFFLINE=1")
    run_sync_case
    [ "$RUN_STATUS" -ne 0 ] || fail "仅存在 .msgpack/.http 元数据时不应判定缓存存在"
    assert_output_contains "uv 离线缓存快检缺少关键包: decord"
    assert_output_not_contains "uv 离线缓存快检通过"
    assert_pm2_not_started
}

test_uv_cache_valid_symlink_counts_as_present() {
    new_case uv_valid_symlink
    make_model_dir ming-tts
    make_model_dir zonos-tts
    rm -rf "$CASE/uv-cache/archive-v0/stub/decord-"*.dist-info
    mkdir -p "$CASE/uv-cache/unpacked-decord" \
        "$CASE/uv-cache/wheels-v6/pypi/decord"
    ln -s "$CASE/uv-cache/unpacked-decord" \
        "$CASE/uv-cache/wheels-v6/pypi/decord/0.6.0-py3-none-manylinux2010_x86_64"
    EXTRA_ENV=("UV_OFFLINE=1")
    run_sync_case
    assert_status 0
    assert_output_contains "uv 离线缓存快检通过"
    assert_pm2_starts 2
}

test_uv_lock_marker_rejects_non_current_python_version() {
    new_case uv_lock_marker_reject
    make_model_dir ming-tts
    make_model_dir zonos-tts
    rm -rf "$CASE/uv-cache/archive-v0/stub/librosa-1.0.1.dist-info"
    [ -d "$CASE/uv-cache/archive-v0/stub/librosa-0.11.0.dist-info" ] \
        || fail "测试构造错误: 缺少 librosa 0.11.0 缓存"
    EXTRA_ENV=("UV_OFFLINE=1")
    run_sync_case
    [ "$RUN_STATUS" -ne 0 ] || fail "仅缓存非当前 Python marker 的 librosa 版本时不应放行"
    assert_output_contains "uv 离线缓存快检缺少关键包: librosa"
    assert_output_not_contains "uv 离线缓存快检通过"
    assert_pm2_not_started
}

test_uv_lock_marker_accepts_current_python_version() {
    new_case uv_lock_marker_accept
    make_model_dir ming-tts
    make_model_dir zonos-tts
    rm -rf "$CASE/uv-cache/archive-v0/stub/librosa-0.11.0.dist-info"
    [ -d "$CASE/uv-cache/archive-v0/stub/librosa-1.0.1.dist-info" ] \
        || fail "测试构造错误: 缺少 librosa 1.0.1 缓存"
    EXTRA_ENV=("UV_OFFLINE=1")
    run_sync_case
    assert_status 0
    assert_output_contains "uv 离线缓存快检通过"
    assert_pm2_starts 2
}

test_default_mode_resyncs_even_when_manifest_exists() {
    new_case default_ignore_manifest
    make_model_dir ming-tts
    make_model_dir zonos-tts
    EXTRA_ENV=("PREP_ONLY=1")
    run_sync_case
    assert_status 0
    : > "$CASE/pm2.log"
    EXTRA_ENV=()
    run_sync_case
    assert_status 0
    assert_output_contains "增量空间需求: ming-tts"
    assert_output_contains "Number of regular files transferred: 0"
    assert_output_not_contains "本地文件清单匹配，跳过 rsync"
    assert_pm2_starts 2
}

run_case() {
    local case_name="$1"
    if ( "$case_name" ); then
        PASS_COUNT=$((PASS_COUNT + 1))
        printf 'PASS: %s\n' "$case_name"
    else
        FAIL_COUNT=$((FAIL_COUNT + 1))
        printf 'FAIL: %s\n' "$case_name"
    fi
}

if [ -z "$REAL_RSYNC" ]; then
    printf '需要本机安装 rsync 才能运行测试\n' >&2
    exit 1
fi

run_case test_first_sync_parallel_and_complete
run_case test_default_tts_models_is_moss_local
run_case test_second_run_is_idempotent
run_case test_single_file_same_size_content_change
run_case test_source_deletion_cleans_local
run_case test_unselected_model_dir_untouched
run_case test_rsync_failure_fails_without_starting_service
run_case test_missing_rsync_fails_fast
run_case test_prep_only_skips_pm2_and_gpu
run_case test_skip_code_sync_skips_git_alignment
run_case test_default_code_sync_still_aligns
run_case test_model_sync_skip_when_manifest_matches
run_case test_model_sync_mismatch_syncs_only_changed_dir
run_case test_model_sync_mismatch_detects_remote_change
run_case test_model_sync_requires_manifest_not_directory_only
run_case test_uv_cache_missing_package_warns_without_offline
run_case test_uv_cache_missing_package_offline_fails_with_hint
run_case test_uv_cache_metadata_only_counts_as_missing
run_case test_uv_cache_valid_symlink_counts_as_present
run_case test_uv_lock_marker_rejects_non_current_python_version
run_case test_uv_lock_marker_accepts_current_python_version
run_case test_default_mode_resyncs_even_when_manifest_exists

printf '\n结果: %d 通过, %d 失败\n' "$PASS_COUNT" "$FAIL_COUNT"
[ "$FAIL_COUNT" -eq 0 ]
