#!/usr/bin/env bash
# 纯本地 tmp 目录测试 start_tts.sh 的 PM2 文件锁、MPS 陈旧状态安全清理与 uv sync 超时
# （不触网、不触碰 GPU、不触碰真实 /tmp/sglang-omni-mps-root）。
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/start_tts_hardening_test.XXXXXX")"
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

assert_status_nonzero() {
    [ "$RUN_STATUS" -ne 0 ] || fail "期望脚本返回非零退出码\n脚本输出:\n$OUTPUT"
}

assert_output_contains() {
    case "$OUTPUT" in
        *"$1"*) ;;
        *) fail "脚本输出缺少: $1\n脚本输出:\n$OUTPUT" ;;
    esac
}

assert_pm2_not_called() {
    if [ -s "$CASE/pm2-call.log" ]; then
        fail "该失败路径不应调用 pm2:\n$(cat "$CASE/pm2-call.log")"
    fi
}

new_case() {
    CASE="$TEST_ROOT/$1"
    mkdir -p "$CASE/bin" "$CASE/repo/.venv/bin" "$CASE/repo/examples/configs" \
        "$CASE/remote/ming-tts" "$CASE/work" "$CASE/home" "$CASE/tmp"
    cp "$REPO_DIR/start_tts.sh" "$CASE/repo/start_tts.sh"
    : > "$CASE/repo/.venv/bin/activate"
    printf 'model\n' > "$CASE/remote/ming-tts/config.json"
    cat > "$CASE/bin/git" <<'EOF'
#!/usr/bin/env bash
printf 'test\n'
exit 0
EOF
    cat > "$CASE/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
exit 1
EOF
    cat > "$CASE/bin/uv" <<'EOF'
#!/usr/bin/env bash
printf 'UV_OFFLINE=%s args=%s\n' "${UV_OFFLINE:-<unset>}" "$*" >> "${UV_STUB_LOG:?}"
if [ -n "${UV_STUB_SLEEP_SECONDS:-}" ]; then
    sleep "$UV_STUB_SLEEP_SECONDS"
fi
exit "${UV_STUB_EXIT:-0}"
EOF
    cat > "$CASE/bin/pm2" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "${PM2_CALL_LOG:?}"
if [ "$1" = "start" ]; then
    if [ -n "${PM2_ENV_LOG:-}" ]; then
        printf 'SPEAKER_SAMPLES_DIR=%s\n' "${SPEAKER_SAMPLES_DIR-<unset>}" >> "$PM2_ENV_LOG"
    fi
    printf '%s %s begin\n' "${TEST_RUN_ID:-run}" "$*" >> "${PM2_EVENT_LOG:?}"
    sleep "${STUB_PM2_START_SLEEP_SECONDS:-0}"
    printf '%s %s end\n' "${TEST_RUN_ID:-run}" "$*" >> "${PM2_EVENT_LOG:?}"
fi
if [ "$1" = "logs" ] && [ -n "${PM2_LOGS_MARKER:-}" ]; then
    : > "$PM2_LOGS_MARKER"
    while [ ! -f "${PM2_LOGS_STOP_FILE:?}" ]; do
        sleep 0.1
    done
fi
exit 0
EOF
    chmod +x "$CASE/bin/git" "$CASE/bin/nvidia-smi" "$CASE/bin/uv" "$CASE/bin/pm2"
    UV_STUB_SLEEP_SECONDS=""
    UV_STUB_EXIT=0
    UV_DEFAULT_INDEX=""
    UV_SYNC_TIMEOUT_SECONDS=10
    PM2_LOCK_TIMEOUT_SECONDS=10
    STUB_PM2_START_SLEEP_SECONDS=0
    TEST_RUN_ID="run"
    TEST_LOCAL_MODEL_ROOT="$CASE/work/models"
    PM2_LOGS_MARKER=""
    PM2_LOGS_STOP_FILE=""
    EXTRA_ENV=()
}

run_script() {
    local run_mode="${1:-normal}"
    local local_model_root="$TEST_LOCAL_MODEL_ROOT"
    local -a env_args=(
        PATH="$CASE/bin:$PATH"
        HOME="$CASE/home"
        TMPDIR="$CASE/tmp"
        SKIP_CODE_SYNC=1
        MyWorkDir="$CASE/work"
        REMOTE_MODEL_ROOT="$CASE/remote"
        LOCAL_MODEL_ROOT="$local_model_root"
        TTS_MODELS=ming
        MODEL_PATH_MING=ming-tts
        PM2_CALL_LOG="$CASE/pm2-call.log"
        PM2_EVENT_LOG="$CASE/pm2-event.log"
        PM2_LOGS_MARKER="$PM2_LOGS_MARKER"
        PM2_LOGS_STOP_FILE="$PM2_LOGS_STOP_FILE"
        PM2_LOCK_FILE="$CASE/tmp/trans-deploy-pm2.lock"
        PM2_LOCK_TIMEOUT_SECONDS="$PM2_LOCK_TIMEOUT_SECONDS"
        SGLANG_OMNI_MPS_STATE_ROOT="$CASE/tmp/sglang-omni-mps-root"
        UV_STUB_LOG="$CASE/uv.log"
        UV_STUB_SLEEP_SECONDS="$UV_STUB_SLEEP_SECONDS"
        UV_STUB_EXIT="$UV_STUB_EXIT"
        UV_SYNC_TIMEOUT_SECONDS="$UV_SYNC_TIMEOUT_SECONDS"
        STUB_PM2_START_SLEEP_SECONDS="$STUB_PM2_START_SLEEP_SECONDS"
        TEST_RUN_ID="$TEST_RUN_ID"
    )
    if [ -n "${UV_DEFAULT_INDEX:-}" ]; then
        env_args+=("UV_DEFAULT_INDEX=$UV_DEFAULT_INDEX")
    fi
    if [ "${#EXTRA_ENV[@]}" -gt 0 ]; then
        env_args+=("${EXTRA_ENV[@]}")
    fi
    case "$run_mode" in
        normal)
            OUTPUT="$(timeout 30 env -i "${env_args[@]}" bash "$CASE/repo/start_tts.sh" 2>&1)"
            RUN_STATUS=$?
            ;;
        self_text)
            OUTPUT="$(timeout 30 env -i "${env_args[@]}" bash -c 'bash "$1"' 'self-test # sgl-omni serve nvidia-cuda-mps' "$CASE/repo/start_tts.sh" 2>&1)"
            RUN_STATUS=$?
            ;;
        *)
            fail "未知运行模式: $run_mode"
            ;;
    esac
}

test_stale_mps_cleaned_when_no_active_process() {
    new_case stale_cleanup
    local mps_root="$CASE/tmp/sglang-omni-mps-root"
    mkdir -p "$mps_root/GPU-11111111-aaaa" "$mps_root/GPU-22222222-bbbb" "$mps_root/keep-other"
    printf 'lease\n' > "$mps_root/GPU-11111111-aaaa/lease"
    printf 'keep\n' > "$mps_root/keep-other/sentinel"

    run_script normal

    assert_status 0
    [ ! -e "$mps_root/GPU-11111111-aaaa" ] || fail "陈旧 GPU 状态目录未被清理: $mps_root/GPU-11111111-aaaa"
    [ ! -e "$mps_root/GPU-22222222-bbbb" ] || fail "陈旧 GPU 状态目录未被清理: $mps_root/GPU-22222222-bbbb"
    [ -d "$mps_root/keep-other" ] || fail "非 GPU 状态目录不应被清理"
    assert_output_contains "MPS 陈旧状态目录清理完成: 删除 2 个"
    assert_output_contains "已获取 PM2 启动锁"
    assert_output_contains "已释放 PM2 启动锁"
    case "$(cat "$CASE/uv.log")" in
        *"UV_OFFLINE=<unset>"*"args=sync --frozen"*) ;;
        *) fail "uv sync 应保留 --frozen 且不得强制 UV_OFFLINE=1:\n$(cat "$CASE/uv.log")" ;;
    esac
}

test_command_text_does_not_count_as_active_process() {
    new_case command_text_self_match
    local mps_root="$CASE/tmp/sglang-omni-mps-root"
    mkdir -p "$mps_root/GPU-33333333-cccc"
    mkfifo "$CASE/pattern.fifo"
    grep -E 'sgl-omni serve|nvidia-cuda-mps' "$CASE/pattern.fifo" > /dev/null 2>&1 &
    local grep_pid=$!
    sleep 0.2

    run_script self_text

    kill "$grep_pid" 2>/dev/null || true
    wait "$grep_pid" 2>/dev/null || true
    assert_status 0
    [ ! -e "$mps_root/GPU-33333333-cccc" ] || fail "命令文本中的模式串被误判为活跃进程，陈旧状态目录未清理"
    assert_output_contains "MPS 陈旧状态目录清理完成: 删除 1 个"
}

test_active_serve_process_skips_cleanup() {
    new_case active_serve
    local mps_root="$CASE/tmp/sglang-omni-mps-root"
    mkdir -p "$mps_root/GPU-44444444-dddd" "$CASE/livebin"
    cat > "$CASE/livebin/sgl-omni" <<'EOF'
#!/usr/bin/env bash
while true; do sleep 0.2; done
EOF
    chmod +x "$CASE/livebin/sgl-omni"
    "$CASE/livebin/sgl-omni" serve &
    local live_pid=$!
    sleep 0.3

    run_script normal

    kill "$live_pid" 2>/dev/null || true
    wait "$live_pid" 2>/dev/null || true
    assert_status 0
    [ -d "$mps_root/GPU-44444444-dddd" ] || fail "存在活跃 sgl-omni serve 进程时不应清理 MPS 状态目录"
    assert_output_contains "检测到活跃的 sgl-omni serve / nvidia-cuda-mps 进程, 跳过清理陈旧 MPS 状态目录"
}

test_active_mps_process_skips_cleanup() {
    new_case active_mps
    local mps_root="$CASE/tmp/sglang-omni-mps-root"
    mkdir -p "$mps_root/GPU-55555555-eeee" "$CASE/livebin"
    cat > "$CASE/livebin/nvidia-cuda-mps-control" <<'EOF'
#!/usr/bin/env bash
while true; do sleep 0.2; done
EOF
    chmod +x "$CASE/livebin/nvidia-cuda-mps-control"
    "$CASE/livebin/nvidia-cuda-mps-control" -d &
    local live_pid=$!
    sleep 0.3

    run_script normal

    kill "$live_pid" 2>/dev/null || true
    wait "$live_pid" 2>/dev/null || true
    assert_status 0
    [ -d "$mps_root/GPU-55555555-eeee" ] || fail "存在活跃 nvidia-cuda-mps 进程时不应清理 MPS 状态目录"
    assert_output_contains "检测到活跃的 sgl-omni serve / nvidia-cuda-mps 进程, 跳过清理陈旧 MPS 状态目录"
    assert_output_contains "nvidia-cuda-mps-control"
}

test_pm2_lock_serializes_concurrent_starts() {
    new_case lock_serialize
    STUB_PM2_START_SLEEP_SECONDS="0.5"
    (
        TEST_RUN_ID="run-a"
        TEST_LOCAL_MODEL_ROOT="$CASE/work/models-a"
        run_script normal
        printf '%s' "$RUN_STATUS" > "$CASE/run-a.status"
        printf '%s' "$OUTPUT" > "$CASE/run-a.output"
    ) &
    local pid_a=$!
    (
        TEST_RUN_ID="run-b"
        TEST_LOCAL_MODEL_ROOT="$CASE/work/models-b"
        run_script normal
        printf '%s' "$RUN_STATUS" > "$CASE/run-b.status"
        printf '%s' "$OUTPUT" > "$CASE/run-b.output"
    ) &
    local pid_b=$!
    wait "$pid_a" || true
    wait "$pid_b" || true

    [ -f "$CASE/run-a.status" ] && [ -f "$CASE/run-b.status" ] || fail "并发运行未产出状态文件"
    [ "$(cat "$CASE/run-a.status")" = "0" ] || fail "并发运行 run-a 失败:\n$(cat "$CASE/run-a.output")"
    [ "$(cat "$CASE/run-b.status")" = "0" ] || fail "并发运行 run-b 失败:\n$(cat "$CASE/run-b.output")"
    local -a event_lines=()
    while IFS= read -r event_line; do
        [ -n "$event_line" ] || continue
        event_lines+=("$event_line")
    done < "$CASE/pm2-event.log"
    [ "${#event_lines[@]}" -eq 4 ] || fail "每个并发运行应各有一次 pm2 start begin/end, 实际事件:\n$(cat "$CASE/pm2-event.log")"
    local first_run_id="${event_lines[0]%% *}"
    local second_run_id="${event_lines[1]%% *}"
    [ "$first_run_id" = "$second_run_id" ] || fail "并发启动的 pm2 关键段发生重叠:\n$(cat "$CASE/pm2-event.log")"
    local third_run_id="${event_lines[2]%% *}"
    local fourth_run_id="${event_lines[3]%% *}"
    [ "$third_run_id" = "$fourth_run_id" ] || fail "并发启动的 pm2 关键段发生重叠:\n$(cat "$CASE/pm2-event.log")"
    [ "$first_run_id" != "$third_run_id" ] || fail "并发事件不属于两个不同的运行:\n$(cat "$CASE/pm2-event.log")"
}

test_pm2_lock_timeout_fails_fast() {
    new_case lock_timeout
    local lock_file="$CASE/tmp/trans-deploy-pm2.lock"
    exec 7>>"$lock_file"
    flock -x 7 || fail "测试构造错误: 无法持有锁"
    PM2_LOCK_TIMEOUT_SECONDS=1

    run_script normal

    flock -u 7
    exec 7>&-
    assert_status_nonzero
    assert_output_contains "未获取到 PM2 启动锁 $lock_file"
    assert_pm2_not_called
}

test_pm2_lock_released_before_logs_streaming() {
    new_case lock_released_before_logs
    PM2_LOGS_MARKER="$CASE/pm2-logs.started"
    PM2_LOGS_STOP_FILE="$CASE/pm2-logs.stop"
    (
        TEST_RUN_ID="run-logs"
        TEST_LOCAL_MODEL_ROOT="$CASE/work/models-logs"
        run_script normal
        printf '%s' "$RUN_STATUS" > "$CASE/run-logs.status"
        printf '%s' "$OUTPUT" > "$CASE/run-logs.output"
    ) &
    local logs_pid=$!
    local attempt
    for attempt in $(seq 1 100); do
        [ -f "$PM2_LOGS_MARKER" ] && break
        sleep 0.05
    done
    if [ ! -f "$PM2_LOGS_MARKER" ]; then
        kill "$logs_pid" 2>/dev/null || true
        wait "$logs_pid" 2>/dev/null || true
        fail "测试构造错误: 首个运行未进入 pm2 logs"
    fi
    PM2_LOCK_TIMEOUT_SECONDS=1
    PM2_LOGS_MARKER=""
    TEST_LOCAL_MODEL_ROOT="$CASE/work/models-second"
    run_script normal
    local second_status=$RUN_STATUS
    local second_output=$OUTPUT
    : > "$CASE/pm2-logs.stop"
    wait "$logs_pid" || true

    [ "$second_status" -eq 0 ] || fail "pm2 logs 仍持有锁时第二次启动失败:\n$second_output"
    case "$second_output" in
        *"已获取 PM2 启动锁"*) ;;
        *) fail "第二次启动未获取到 PM2 锁:\n$second_output" ;;
    esac
    [ "$(cat "$CASE/run-logs.status")" = "0" ] || fail "首个运行失败:\n$(cat "$CASE/run-logs.output")"
}

test_uv_sync_timeout_fails_fast() {
    new_case uv_timeout
    UV_STUB_SLEEP_SECONDS=5
    UV_SYNC_TIMEOUT_SECONDS=1

    run_script normal

    assert_status_nonzero
    assert_output_contains "uv sync 超时 (1s"
    assert_output_contains "无卡阶段请先预热并校验 uv 缓存"
    assert_pm2_not_called
}

test_uv_sync_failure_fails_fast() {
    new_case uv_failure
    UV_STUB_EXIT=7

    run_script normal

    assert_status_nonzero
    assert_output_contains "uv sync 失败 (exit=7)"
    assert_pm2_not_called
}

test_uv_sync_default_index_is_huaweicloud() {
    new_case uv_default_index

    run_script normal

    assert_status 0
    case "$(cat "$CASE/uv.log")" in
        *"args=sync --frozen --index https://repo.huaweicloud.com/repository/pypi/simple"*) ;;
        *) fail "默认 uv sync 应使用华为云源:\n$(cat "$CASE/uv.log")" ;;
    esac
}

test_uv_sync_honors_uv_default_index() {
    new_case uv_custom_index
    UV_DEFAULT_INDEX="https://mirror.example/simple"

    run_script normal

    assert_status 0
    case "$(cat "$CASE/uv.log")" in
        *"args=sync --frozen --index https://mirror.example/simple"*) ;;
        *) fail "设置 UV_DEFAULT_INDEX 时应透传给 uv sync --index:\n$(cat "$CASE/uv.log")" ;;
    esac
}

test_speaker_samples_dir_set_is_created_and_forwarded() {
    new_case speaker_samples_dir_set
    local speaker_dir="$CASE/persist/speakers"
    EXTRA_ENV=(
        "SPEAKER_SAMPLES_DIR=$speaker_dir"
        "PM2_ENV_LOG=$CASE/pm2-env.log"
    )

    run_script normal

    assert_status 0
    [ -d "$speaker_dir" ] || fail "设置 SPEAKER_SAMPLES_DIR 时脚本应先创建目录: $speaker_dir"
    [ "$(cat "$CASE/pm2-env.log")" = "SPEAKER_SAMPLES_DIR=$speaker_dir" ] \
        || fail "pm2 进程 env 未收到 SPEAKER_SAMPLES_DIR:\n$(cat "$CASE/pm2-env.log")"
}

test_speaker_samples_dir_unset_and_empty_are_not_injected() {
    new_case speaker_samples_dir_unset
    EXTRA_ENV=("PM2_ENV_LOG=$CASE/pm2-env-unset.log")

    run_script normal

    assert_status 0
    [ "$(cat "$CASE/pm2-env-unset.log")" = "SPEAKER_SAMPLES_DIR=<unset>" ] \
        || fail "未设置 SPEAKER_SAMPLES_DIR 时不应注入子进程 env:\n$(cat "$CASE/pm2-env-unset.log")"
    [ ! -e "$CASE/home/.cache/sglang-omni/speakers" ] || fail "未设置时不应创建默认音色目录"

    new_case speaker_samples_dir_empty
    EXTRA_ENV=(
        "SPEAKER_SAMPLES_DIR="
        "PM2_ENV_LOG=$CASE/pm2-env-empty.log"
    )

    run_script normal

    assert_status 0
    [ "$(cat "$CASE/pm2-env-empty.log")" = "SPEAKER_SAMPLES_DIR=<unset>" ] \
        || fail "SPEAKER_SAMPLES_DIR 为空时不应注入空值:\n$(cat "$CASE/pm2-env-empty.log")"
    [ ! -e "$CASE/home/.cache/sglang-omni/speakers" ] || fail "空值时不应创建默认音色目录"
}

test_ecosystem_preserves_speaker_samples_dir_env() {
    new_case ecosystem_speaker_samples_dir
    cp "$REPO_DIR/ecosystem.config.cjs" "$CASE/repo/ecosystem.config.cjs"
    if ! command -v node > /dev/null 2>&1; then
        printf 'SKIP: node 不可用，跳过 ecosystem.config.cjs SPEAKER_SAMPLES_DIR env 白名单测试\n'
        return 0
    fi

    local node_bin="$(command -v node)"
    local unset_env empty_env set_env
    unset_env="$(env -i PATH="$PATH" HOME="$CASE/home" TTS_REPO_DIR="$CASE/repo" TTS_MODEL_PATH=model "$node_bin" -e 'const c=require(process.argv[1]); process.stdout.write(JSON.stringify(c.apps[0].env));' "$CASE/repo/ecosystem.config.cjs" 2>&1)" \
        || fail "ecosystem.config.cjs 未设置 env 时加载失败: $unset_env"
    case "$unset_env" in
        *SPEAKER_SAMPLES_DIR*)
            fail "未设置 SPEAKER_SAMPLES_DIR 时不应注入: $unset_env"
            ;;
        *)
            ;;
    esac

    empty_env="$(env -i PATH="$PATH" HOME="$CASE/home" TTS_REPO_DIR="$CASE/repo" TTS_MODEL_PATH=model SPEAKER_SAMPLES_DIR= "$node_bin" -e 'const c=require(process.argv[1]); process.stdout.write(JSON.stringify(c.apps[0].env));' "$CASE/repo/ecosystem.config.cjs" 2>&1)" \
        || fail "ecosystem.config.cjs 空 SPEAKER_SAMPLES_DIR 时加载失败: $empty_env"
    case "$empty_env" in
        *SPEAKER_SAMPLES_DIR*)
            fail "SPEAKER_SAMPLES_DIR 为空时不应注入: $empty_env"
            ;;
        *)
            ;;
    esac

    set_env="$(env -i PATH="$PATH" HOME="$CASE/home" TTS_REPO_DIR="$CASE/repo" TTS_MODEL_PATH=model SPEAKER_SAMPLES_DIR=/persist/speakers "$node_bin" -e 'const c=require(process.argv[1]); process.stdout.write(JSON.stringify(c.apps[0].env));' "$CASE/repo/ecosystem.config.cjs" 2>&1)" \
        || fail "ecosystem.config.cjs 设置 env 时加载失败: $set_env"
    case "$set_env" in
        *'"SPEAKER_SAMPLES_DIR":"/persist/speakers"'*) ;;
        *)
            fail "ecosystem.config.cjs 未透传 SPEAKER_SAMPLES_DIR: $set_env"
            ;;
    esac
}

test_ecosystem_preserves_kv_admission_env() {
    new_case ecosystem_kv_admission_env
    cp "$REPO_DIR/ecosystem.config.cjs" "$CASE/repo/ecosystem.config.cjs"
    if ! command -v node > /dev/null 2>&1; then
        printf 'SKIP: node 不可用，跳过 ecosystem.config.cjs env 白名单测试\n'
        return 0
    fi

    local node_bin="$(command -v node)"
    local unset_env set_env
    unset_env="$(env -i PATH="$PATH" HOME="$CASE/home" TTS_REPO_DIR="$CASE/repo" TTS_MODEL_PATH=model "$node_bin" -e 'const c=require(process.argv[1]); process.stdout.write(JSON.stringify(c.apps[0].env));' "$CASE/repo/ecosystem.config.cjs" 2>&1)" \
        || fail "ecosystem.config.cjs 未设置 env 时加载失败: $unset_env"
    case "$unset_env" in
        *SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD*)
            fail "未设置 KV 准入 env 时不应注入: $unset_env"
            ;;
        *'"SGLANG_OMNI_STRICT_PORT":"1"'*) ;;
        *)
            fail "ecosystem.config.cjs env 缺少 SGLANG_OMNI_STRICT_PORT: $unset_env"
            ;;
    esac

    set_env="$(env -i PATH="$PATH" HOME="$CASE/home" TTS_REPO_DIR="$CASE/repo" TTS_MODEL_PATH=model SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD=1.0 "$node_bin" -e 'const c=require(process.argv[1]); process.stdout.write(JSON.stringify(c.apps[0].env));' "$CASE/repo/ecosystem.config.cjs" 2>&1)" \
        || fail "ecosystem.config.cjs 设置 env 时加载失败: $set_env"
    case "$set_env" in
        *'"SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD":"1.0"'*) ;;
        *)
            fail "ecosystem.config.cjs 未透传 KV 准入 env: $set_env"
            ;;
    esac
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

run_case test_stale_mps_cleaned_when_no_active_process
run_case test_command_text_does_not_count_as_active_process
run_case test_active_serve_process_skips_cleanup
run_case test_active_mps_process_skips_cleanup
run_case test_pm2_lock_serializes_concurrent_starts
run_case test_pm2_lock_timeout_fails_fast
run_case test_pm2_lock_released_before_logs_streaming
run_case test_uv_sync_timeout_fails_fast
run_case test_uv_sync_failure_fails_fast
run_case test_uv_sync_default_index_is_huaweicloud
run_case test_uv_sync_honors_uv_default_index
run_case test_speaker_samples_dir_set_is_created_and_forwarded
run_case test_speaker_samples_dir_unset_and_empty_are_not_injected
run_case test_ecosystem_preserves_speaker_samples_dir_env
run_case test_ecosystem_preserves_kv_admission_env

printf '\n结果: %d 通过, %d 失败\n' "$PASS_COUNT" "$FAIL_COUNT"
[ "$FAIL_COUNT" -eq 0 ]
