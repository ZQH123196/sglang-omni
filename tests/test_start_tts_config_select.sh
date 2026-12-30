#!/usr/bin/env bash
# 纯本地 tmp 目录测试 start_tts.sh 的 moss_local 按显存选配置与显式覆盖（不触网、不启动真实服务）。
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REAL_RSYNC="$(command -v rsync)"
TEST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/start_tts_config_test.XXXXXX")"
trap 'rm -rf "$TEST_ROOT"' EXIT

PASS_COUNT=0
FAIL_COUNT=0

fail() {
    printf 'FAIL: %b\n' "$*" >&2
    exit 1
}

new_case() {
    CASE="$TEST_ROOT/$1"
    mkdir -p "$CASE/bin" "$CASE/repo/examples/configs" "$CASE/repo/.venv/bin" \
        "$CASE/remote" "$CASE/work" "$CASE/home" "$CASE/tmp"
    cp "$REPO_DIR/start_tts.sh" "$CASE/repo/start_tts.sh"
    cp "$REPO_DIR"/examples/configs/moss_tts_local*.yaml "$CASE/repo/examples/configs/"
    : > "$CASE/repo/.venv/bin/activate"
    cat > "$CASE/bin/uv" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
    cat > "$CASE/bin/pm2" <<'EOF'
#!/usr/bin/env bash
if [ "$1" = "start" ]; then
    printf '%s\n' "${CONFIG:-}" >> "${PM2_CONFIG_LOG:?}"
fi
exit 0
EOF
    cat > "$CASE/bin/git" <<'EOF'
#!/usr/bin/env bash
printf 'test\n'
exit 0
EOF
    cat > "$CASE/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
if [ -n "${TEST_VRAM_MIB:-}" ]; then
    printf '%s\n' "$TEST_VRAM_MIB"
    exit 0
fi
exit 1
EOF
    chmod +x "$CASE/bin/uv" "$CASE/bin/pm2" "$CASE/bin/git" "$CASE/bin/nvidia-smi"
    if [ "${TEST_NVIDIA_SMI_MISSING:-0}" = "1" ]; then
        rm -f "$CASE/bin/nvidia-smi"
    fi

    mkdir -p "$CASE/remote/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5" \
        "$CASE/remote/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
    printf 'model\n' > "$CASE/remote/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5/config.json"
    printf 'tokenizer\n' > "$CASE/remote/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2/config.json"
    EXTRA_ENV=()
}

run_moss_local_case() {
    local tts_env=("TTS_MODELS=moss_local")
    if [ "${TEST_USE_DEFAULT_MODELS:-0}" = "1" ]; then
        tts_env=()
    fi
    OUTPUT="$(env -i \
        PATH="$CASE/bin:$PATH" \
        HOME="$CASE/home" \
        TMPDIR="$CASE/tmp" \
        SKIP_CODE_SYNC=1 \
        MyWorkDir="$CASE/work" \
        REMOTE_MODEL_ROOT="$CASE/remote" \
        LOCAL_MODEL_ROOT="$CASE/work/models" \
        ${tts_env[@]+"${tts_env[@]}"} \
        PM2_CONFIG_LOG="$CASE/pm2-config.log" \
        PM2_LOCK_FILE="$CASE/tmp/trans-deploy-pm2.lock" \
        PM2_LOCK_TIMEOUT_SECONDS=10 \
        SGLANG_OMNI_MPS_STATE_ROOT="$CASE/tmp/sglang-omni-mps-root" \
        TEST_VRAM_MIB="${TEST_VRAM_MIB:-}" \
        ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
        bash "$CASE/repo/start_tts.sh" 2>&1)"
    RUN_STATUS=$?
}

assert_selected_config() {
    local expected_yaml="$1"
    [ "$RUN_STATUS" -eq 0 ] || fail "脚本退出码应为 0, 实际 $RUN_STATUS\n脚本输出:\n$OUTPUT"
    local expected_path="$CASE/repo/examples/configs/$expected_yaml"
    local actual_path
    actual_path="$(tail -n 1 "$CASE/pm2-config.log" 2>/dev/null || true)"
    [ "$actual_path" = "$expected_path" ] || fail "应选 $expected_yaml, 实际: ${actual_path:-<空>}\n脚本输出:\n$OUTPUT"
    case "$OUTPUT" in
        *"最终选用配置=$expected_path"*) ;;
        *) fail "启动日志未打印最终选用的配置路径 $expected_path\n脚本输出:\n$OUTPUT" ;;
    esac
}

test_vram_selection() {
    local case_name="$1" vram="$2" expected="$3"
    new_case "$case_name"
    TEST_VRAM_MIB="$vram"
    run_moss_local_case
    assert_selected_config "$expected"
}

test_deploy_env_dev_selection() {
    local case_name="$1" vram="$2" expected="$3"
    new_case "$case_name"
    TEST_VRAM_MIB="$vram"
    EXTRA_ENV=("DEPLOY_ENV=dev")
    run_moss_local_case
    assert_selected_config "$expected"
}

test_deploy_env_non_dev_keeps_default() {
    new_case deploy_env_non_dev_keeps_default
    TEST_VRAM_MIB="81920"
    EXTRA_ENV=("DEPLOY_ENV=test")
    run_moss_local_case
    assert_selected_config "moss_tts_local_96gb_dp2.yaml"
}

test_deploy_env_dev_below_min_vram_falls_back_with_warning() {
    new_case deploy_env_dev_below_min_vram
    TEST_VRAM_MIB="24564"
    EXTRA_ENV=("DEPLOY_ENV=dev")
    run_moss_local_case
    assert_selected_config "moss_tts_local_non_streaming.yaml"
    case "$OUTPUT" in
        *"回退 moss_tts_local_non_streaming.yaml"*) ;;
        *) fail "DEPLOY_ENV=dev 小显存回退应打印警告\n脚本输出:\n$OUTPUT" ;;
    esac
}

test_deploy_env_dev_respects_config_override() {
    new_case deploy_env_dev_respects_config_override
    TEST_VRAM_MIB="49152"
    EXTRA_ENV=("DEPLOY_ENV=dev" "CONFIG=examples/configs/moss_tts_local_48gb.yaml")
    run_moss_local_case
    assert_selected_config "moss_tts_local_48gb.yaml"
}

test_default_tts_models_is_moss_local() {
    new_case default_tts_models
    TEST_VRAM_MIB="97887"
    TEST_USE_DEFAULT_MODELS=1
    run_moss_local_case
    TEST_USE_DEFAULT_MODELS=0
    assert_selected_config "moss_tts_local_96gb_dp2.yaml"
    case "$OUTPUT" in
        *"选中模型: moss_local"*) ;;
        *) fail "默认 TTS_MODELS 应选 moss_local\n脚本输出:\n$OUTPUT" ;;
    esac
}

test_config_moss_local_override() {
    new_case override_moss_local
    TEST_VRAM_MIB="97887"
    EXTRA_ENV=("CONFIG_MOSS_LOCAL=examples/configs/moss_tts_local_non_streaming.yaml")
    run_moss_local_case
    assert_selected_config "moss_tts_local_non_streaming.yaml"
}

test_config_override() {
    new_case override_single_config
    TEST_VRAM_MIB="49152"
    EXTRA_ENV=("CONFIG=examples/configs/moss_tts_local_prod.yaml")
    run_moss_local_case
    assert_selected_config "moss_tts_local_prod.yaml"
}

test_explicit_prod_override_on_80gb() {
    new_case override_prod_on_80gb
    TEST_VRAM_MIB="81920"
    EXTRA_ENV=("CONFIG=examples/configs/moss_tts_local_prod.yaml")
    run_moss_local_case
    assert_selected_config "moss_tts_local_prod.yaml"
}

test_missing_nvidia_smi() {
    TEST_NVIDIA_SMI_MISSING=1
    new_case missing_nvidia_smi
    run_moss_local_case
    assert_selected_config "moss_tts_local_96gb_dp2.yaml"
}

run_case() {
    local case_name="$1"
    shift
    if ( "$@" ); then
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

run_case "pro6000_97887" test_vram_selection "pro6000_97887" 97887 moss_tts_local_96gb_dp2.yaml
run_case "boundary_90000" test_vram_selection "boundary_90000" 90000 moss_tts_local_96gb_dp2.yaml
run_case "boundary_89999" test_vram_selection "boundary_89999" 89999 moss_tts_local_96gb_dp2.yaml
run_case "a100_81920" test_vram_selection "a100_81920" 81920 moss_tts_local_96gb_dp2.yaml
run_case "h100_81559" test_vram_selection "h100_81559" 81559 moss_tts_local_96gb_dp2.yaml
run_case "boundary_78000" test_vram_selection "boundary_78000" 78000 moss_tts_local_96gb_dp2.yaml
run_case "boundary_77999" test_vram_selection "boundary_77999" 77999 moss_tts_local_48gb.yaml
run_case "rtx3090_49152" test_vram_selection "rtx3090_49152" 49152 moss_tts_local_48gb.yaml
run_case "colab_a100_40960_default_not_dev" test_vram_selection "colab_a100_40960_default_not_dev" 40960 moss_tts_local_non_streaming.yaml
run_case "rtx4090_24564" test_vram_selection "rtx4090_24564" 24564 moss_tts_local_non_streaming.yaml
run_case "probe_failed_empty" test_vram_selection "probe_failed_empty" "" moss_tts_local_96gb_dp2.yaml
run_case test_default_tts_models_is_moss_local
run_case test_config_moss_local_override
run_case test_config_override
run_case test_explicit_prod_override_on_80gb
run_case test_missing_nvidia_smi
run_case "deploy_env_dev_below_38gb" test_deploy_env_dev_selection "deploy_env_dev_below_38gb" 37999 moss_tts_local_non_streaming.yaml
run_case "deploy_env_dev_38000" test_deploy_env_dev_selection "deploy_env_dev_38000" 38000 moss_tts_local_40gb_dev_colocated.yaml
run_case "deploy_env_dev_40gb" test_deploy_env_dev_selection "deploy_env_dev_40gb" 40960 moss_tts_local_40gb_dev_colocated.yaml
run_case "deploy_env_dev_45999" test_deploy_env_dev_selection "deploy_env_dev_45999" 45999 moss_tts_local_40gb_dev_colocated.yaml
run_case "deploy_env_dev_46000" test_deploy_env_dev_selection "deploy_env_dev_46000" 46000 moss_tts_local_48gb_dev_colocated.yaml
run_case "deploy_env_dev_48gb" test_deploy_env_dev_selection "deploy_env_dev_48gb" 49152 moss_tts_local_48gb_dev_colocated.yaml
run_case "deploy_env_dev_80gb_conservative_48gb" test_deploy_env_dev_selection "deploy_env_dev_80gb_conservative_48gb" 81920 moss_tts_local_48gb_dev_colocated.yaml
run_case "deploy_env_dev_unknown_vram" test_deploy_env_dev_selection "deploy_env_dev_unknown_vram" "" moss_tts_local_40gb_dev_colocated.yaml
run_case test_deploy_env_dev_below_min_vram_falls_back_with_warning
run_case test_deploy_env_dev_respects_config_override
run_case test_deploy_env_non_dev_keeps_default

printf '\n结果: %d 通过, %d 失败\n' "$PASS_COUNT" "$FAIL_COUNT"
[ "$FAIL_COUNT" -eq 0 ]
