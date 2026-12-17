# STATUS · indextts-ryo-recipe

- 状态: **已归档（2026-12-07 封存）**
- 创建日期: 2026-12-05（配方源自 `voice-ryo` 的 IndexTTS 阶段）
- 最后更新: 2026-12-07
- 一句话说明: IndexTTS 2.5 + LoRA 单角色微调的工程化配方封存——记录 v1 可用配方、从零复现、扩池失败归因与「句尾发一半就断」的源码级诊断，供复盘查阅，不再继续开发。

## 归档时结论

- **v1（36 条精裁完整句）是唯一可用基座**；v2/v2b/v3/v4 全崩，v5 用同 36 条 UVR 素材复现 v1。
- **扩池命门是「每条同时达标」而非条数**（文本-音频对齐 + 单一 UVR 音源 + 完整句 3–6s + 单人 + 句尾发满）。
- **「句尾发一半就断」是架构级硬伤**：GPT 遇 `stop_mel_token` 即停，音频长度按 token 推算，
  `fade_out_tail` 只遮最后 20ms；调 `temperature` / `min_new_tokens` / 换种子 / 补静音重训均无效。
- **CER 与能量判据都会骗人**（ASR 幻听补全、鼻音衰减误判），最终以人耳为准（P4）。

## 归档原因

句尾截断无法在 IndexTTS 2.5 链路内根治，项目于 2026-12-07 转向 **GPT-SoVITS 微调 + RVC**，
实现迁至 `../ryo-voice-clone`（私有·克隆即用）。本仓库仅保留方法论与脚本快照，不再维护、不再训练。

## 复用提示

- **2026-12-10 复核补丁**：`voice-ryo/src/engine.py` 的 `fingerprint` 纳入 `gpt.pth`（size+mtime），修掉「换权重仍命中旧缓存」；README 补「当前配置已漂移、不能直接复现 v1」。仓库仍为归档状态，不恢复开发。
- 脚本/配置的路径已改读环境变量（`INDEXTTS_ROOT`/`RYO_ROOT`/`FFMPEG`/`WHISPER_MODEL` 等，回退占位符），无需改源码；
- 不含任何版权音频、字幕原文与模型权重；
- 配方与数据归因结论仍有参考价值，见 `voice-ryo/docs/`（ABSORB / TRAINING_PLAYBOOK / V1_FROM_SCRATCH / V8_DATASET）。