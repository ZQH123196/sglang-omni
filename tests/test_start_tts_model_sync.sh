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

new_case() {
    CASE="$TEST_ROOT/$1"
    mkdir -p "$CASE/bin" "$CASE/repo/.venv/bin" "$CASE/repo/examples/configs" "$CASE/remote" "$CASE/work" "$CASE/home" "$CASE/tmp"
    cp "$REPO_DIR/start_tts.sh" "$CASE/repo/start_tts.sh"
    cp "$REPO_DIR"/examples/configs/moss_tts_local*.yaml "$CASE/repo/examples/configs/"
    : > "$CASE/repo/.venv/bin/activate"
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
printf 'test\n'
exit 0
EOF
    cat > "$CASE/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
exit 1
EOF
    chmod +x "$CASE/bin/uv" "$CASE/bin/pm2" "$CASE/bin/git" "$CASE/bin/nvidia-smi"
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
    OUTPUT="$(env -i \
        PATH="$path_value" \
        HOME="$CASE/home" \
        TMPDIR="$CASE/tmp" \
        SKIP_CODE_SYNC=1 \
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

printf '\n结果: %d 通过, %d 失败\n' "$PASS_COUNT" "$FAIL_COUNT"
[ "$FAIL_COUNT" -eq 0 ]
