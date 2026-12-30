// pm2 只托管 sgl-omni 本体; git sync / uv sync / 显存选型 / 模型同步由 start_tts.sh 在启动前完成,
// 避免崩溃自动重启时重复同步依赖。路径等参数从 start_tts.sh 导出的环境变量读取。
// 兼容旧直连方式（未传 TTS_* 时按 MyWorkDir/MODEL_ROOT_DIR/CONFIG 还原单模型 MOSS-TTS-v1.5）。
const path = require("node:path");

const repoDir = process.env.TTS_REPO_DIR || (process.env.MyWorkDir ? path.join(process.env.MyWorkDir, "sglang-omni") : "");
const appName = process.env.TTS_APP_NAME || "sglang-omni";
const modelPath = process.env.TTS_MODEL_PATH;
const configPath = process.env.CONFIG || "";
const port = process.env.TTS_PORT || "8000";

if (!repoDir) {
  throw new Error("TTS_REPO_DIR 或 MyWorkDir 未设置, 请通过 start_tts.sh 启动");
}

let resolvedModelPath = modelPath;
if (!resolvedModelPath) {
  const modelRootDir = process.env.MODEL_ROOT_DIR;
  if (!modelRootDir) {
    throw new Error("TTS_MODEL_PATH 或 MODEL_ROOT_DIR 未设置, 请通过 start_tts.sh 启动");
  }
  resolvedModelPath = path.join(modelRootDir, "OpenMOSS-Team", "Moss-TTS-v1.5");
}
if (!modelPath && !configPath) {
  throw new Error("兼容模式缺少 CONFIG, 请通过 start_tts.sh 启动");
}

const args = [
  "serve",
  "--model-path",
  resolvedModelPath,
];
if (configPath) {
  args.push("--config", configPath);
}
args.push(
  // 不要加 --allowed-media-domain '*': 上游只认精确域和 .后缀域, '*' 会让所有远程
  // 参考音频报 "Domain X is not allowed"; 不传该参数即放行全部远程域名。
  "--port",
  String(port),
);

const env = {
  // 端口被占时直接失败, 不要静默换端口让 pm2 和调用方看到假健康。
  SGLANG_OMNI_STRICT_PORT: "1",
};
for (const name of ["LD_PRELOAD", "MODEL_ROOT_DIR", "MOSS_TTS_AUDIO_TOKENIZER", "MOSS_TTS_LOCAL_AUDIO_TOKENIZER", "SGLANG_OMNI_KV_ADMISSION_TOKEN_USAGE_THRESHOLD", "SPEAKER_SAMPLES_DIR"]) {
  if (process.env[name]) {
    env[name] = process.env[name];
  }
}

module.exports = {
  apps: [
    {
      name: appName,
      cwd: repoDir,
      script: path.join(repoDir, ".venv", "bin", "sgl-omni"),
      args,
      interpreter: "none",
      env,
      // pm2 默认 1.6s 后就 SIGKILL; launcher 回收子进程最多需要 STOP_GRACE_S=15s。
      kill_timeout: 30000,
      kill_signal: "SIGINT",
      // OOM 之类确定性失败停在 errored 暴露问题, 而不是无限重启抢显存。
      max_restarts: 5,
      restart_delay: 5000,
      time: true,
    },
  ],
};
