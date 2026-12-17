# IndexTTS 2.5 单角色语音微调 · 工程化配方封存

> 一个角色语音合成在 **IndexTTS 2.5 + LoRA** 上的完整工程复盘：v1 可用配方、从零复现、扩池失败的归因，以及"句尾发一半就断"的源码级诊断。
>
> **本仓库只含代码、文档、配置与方法；不含任何音频、字幕原文、模型权重。**

## 这不是什么

- 不含训练音频 / 台词语料 / 参考音（版权归原作方，不随仓库分发）；
- 不含模型权重（`gpt.pth` / `codec.pth` / `s2mel.pth` 等，需自行准备）；
- 不是开箱即用的推理服务，而是"方法论 + 可复用脚本"。

## 核心结论（全部来自实测，非猜测）

1. **v1（36 条精裁完整句）是唯一可用基座**；v2 / v2b / v3 / v4 全崩，v5 用同 36 条 UVR 素材复现 v1。
2. **扩池的命门不是条数**，而是每条同时满足：文本-音频严格对齐 + 文本规范 + 单一 UVR 音源 + 完整句 3–6s + 单人 + **句尾发满**。把 104 条全收（v9）反而比 36 条差。
3. **"句尾发一半就断"的根因**（`infer_v2_5.py`）：GPT 遇 `stop_mel_token` 即停，音频长度由 token 数推算（`×1.72×duration_factor`），`fade_out_tail` 只遮最后 20ms——被截掉的音已经不存在。调 `temperature` / `min_new_tokens` / 换种子 / 补静音重训（0.4s、0.2s）**均无法根治**。
4. **CER 与能量判据都会骗人**：ASR 会把发一半的音"幻听补全"（CER 仍为 0），鼻音自然衰减会被能量判据误判为"完整"。**最终以人耳为准（P4 原则）**。
5. **`duration_factor` 偏小**（`speed 0.82 → df≈1.22`）会放大"短/快"假象；`df≈1.6` 才恢复 v1 原貌（3.83s ≈ 原 take 3.89s）。df 偏小与 stop 截断是两条独立链路。

## 仓库结构

```
tools/                     # 工程化脚本（管线、切句、对齐校验、合成、分析）
voice-ryo/
  docs/                    # 方法论文档（v1 复现 SOP、训练配方、数据归因、尾音诊断）
  src/                     # cli / engine / render / score（IndexTTS 2.5 封装）
  config/                  # 训练与叙事配置
  plans/                   # 计划
  characters/<name>/profile.yaml  # 角色合成参数（不含参考音）
  README.md / PROJECT.md / STATUS.md
HANDOVER.md                # 交接说明
manifest.csv               # 音视频清单（仅元数据，不含音频）
规范分析-*.md              # 规范分析
config/                    # 顶层配置
```

## 环境

三套 venv **绝不混用**：

- 引擎 / 训练：`<index-tts>/.venv`
- 人声分离：`<project>/.venv-uvr`
- ASR / 工具：`<project>/.venv`

引擎需 IndexTTS **2.5**，权重（`gpt.pth`、`codec.pth`、`s2mel.pth`）放在 `checkpoints/`。

## 已知问题

- 脚本与配置中的路径改为读**环境变量**（`INDEXTTS_ROOT`、`RYO_ROOT`、`FFMPEG`、`WHISPER_MODEL` 等），未设置时回退到占位符/通用默认（如 `<INDEX_TTS_ROOT>`、`<RYO_ROOT>`、`medium`），无需再改源码；
- 这些脚本是"个人工程快照"，不保证开箱即跑，需按 `profile.yaml` 与 `config/` 调整。
- **当前 `voice-ryo/config/train/m3_finetune.yaml` 已漂移**（`epochs: 4`、104 条 UVR 数据），不能直接复现 v1；v1 复现须按 `docs/V1_FROM_SCRATCH.md` §8/§14 改回 `epochs: 8` + `audio_list.v5.tsv` + `processed_data`。
- 缓存键已于 2026-12-10 补入权重指纹（`gpt.pth` 的 size+mtime），换微调权重后旧 take 不再被误命中。

## v1 复现

完整 14 步见 `voice-ryo/docs/V1_FROM_SCRATCH.md`。要点：

- 训练素材：36 条**逐条精裁的完整句**（文本=音频完整对应），单一 UVR 音源；
- 起训权重：`gpt_base_backup.pth`（原始训练格式，**不能**用推理格式 `gpt.pth`）；
- 8 epoch / lr 5e-5 / LoRA r16 α32 / 22050Hz / seed 42；
- 合成走 `src/cli.py`（读 profile），**不要用裸 `IndexTTS2.infer`**（会碎、快、长句崩）；
- seed 必须 42；验收 CER ≤ 0.35、cps 5–8。

## 数据与权重如何获取

- **模型权重**：自行获取 IndexTTS 2.5 官方权重，按上方环境放置；
- **训练语料**：需自行取得合法授权的音频与字幕，按 `docs/TRAINING_PLAYBOOK.md` §2 的质量清单入池；
- 本仓库不提供、不链接任何版权音频 / 字幕。

## 版权与免责

- 本项目为**技术研究**，角色名与相关台词版权归原作方所有；本仓库**不包含**任何原作音频、字幕或模型权重。
- 请自行确保所用语料拥有合法授权，遵守所在地区版权法规。

## License

代码与文档均以 MIT 许可发布，详见 `LICENSE`。