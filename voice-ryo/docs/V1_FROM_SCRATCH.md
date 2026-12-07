# v1 从零复现 SOP（考古版，2026-12-07）

> 本文由"docs + scripts/src + corpus/train/db 三路考古"综合而成。每条尽量给出处；标注【反推】=台账逆推、非文档原文；标注【存疑】=证据缺失或冲突。首发详见对话记录。

## 0. 一句话真相（重要纠正）
**v1 不靠"台词表"，也不靠"少"这个数量本身**。它是：**BD 日文字幕文本 + 声纹筛候选 + 盲听挑 36 条 + verdict 逐条精裁成"精确完整句" + 7_HP2-UVR 单一音源 + 8ep/lr5e-5/LoRA r16 + cli 正规合成(neutral + speed + 分段/交叉淡化) + CER 门禁**。曾经记成"v1 用 animemanga33 86 句台词表"是**错的**——台词表是 v2+ 扩池才引入，Kaggle transcript 是 v8；v1 用的是 **BD 字幕 + 盲听 + 声纹**。

## 1. 环境与引擎
- 三套 venv 隔离：引擎/训练 `index-tts\.venv`、分离 `.venv-uvr`、ASR/工具 `.venv`。
- 引擎 IndexTTS **2.5**（`v2.5.0-11-gd9e41aa`），`use_bf16=True, use_qwen_emo=False`。
- `INDEX_TTS_ROOT=<INDEX_TTS_ROOT>`。出处：HANDOVER §0/§3。

## 2. 提取音频（extract）
- 源：TV E01–E12 BD Remux FLAC 2.0；总集篇 Re: 前後編 DTS-HD 5.1。
- `tools/pipeline.py extract`：立体声下混 mono（标记 NEED_UVR）；5.1 取中置 FC。**48k / 24bit / mono**（`pcm_s24le`）。
- 判据：peak>-1dBFS / RMS<-40dBFS 告警。出处：pipeline.py L229-254。
- **注意**：`scripts/01_extract_audio.deprecated.py` 是旧 44.1k/16bit 链，已被 corpus.yaml 声明作废；v1 真值用 pipeline.py。

## 3. 切片（slice）
- `tools/pipeline.py slice`：默认 `mn=3.0, mx=10.0, pad=0.08, thr=-35, sil=0.28`；整轨峰值>-3dBFS 先下压(headroom) 防母带过热误判。
- 命名 `{stem}_{n:04d}.wav`，元数据 segments.csv。出处：pipeline.py L309-361；corpus.yaml:3-12。

## 4. QC
- `tools/pipeline.py qc`：peak≤-1dBFS；clip_ratio≤0.001；SNR≥15dB；DC≤0.01；首静音≤300ms；尾静音≤400ms；dur<1.0s→SHORT；voiced<0.2→SILENT。
- 单人：`turn_sim≥0.5`（spk_turn_check）。F0 在 `pipeline.py pitch_dir`（自相关 70–400Hz，非 pyin）；声纹在 `ryo_recap_screen/score.SpkEmbedder`(CAMPPlus 192维)。
- **注意**：旧 `03_qc.deprecated.py` 不含 F0/声纹；v1 真值以 pipeline.py + 声纹脚本为准。

## 5. 归属/候选池（v1 不用台词表！）
- 12 集入库 → **BD 日文字幕对齐**（sub_text 权威、ASR 兜底）→ 首轮盲听 16→8 锚点 → 声纹 max-余弦排序 **1,616 条** → round2 盲听 109 条。
- 阈值（ryo_ranked.tsv，v1 锚点 8 条）：≥0.80=40、≥0.75=109、≥0.70=259，中位 0.5863。
- 出处：STATUS/PROJECT；corpus/ryo_ranked.tsv。
- 【反推】1,616 来源：e01-12 共 1,095 + recap1 294 + recap2 227；text_src subs 1,503 / asr 113。

## 6. 逐条精裁到"精确完整句"（v1 的灵魂）
- 对 round2 裁定执行 **verdict 裁剪**（10 种指令：clean/tail/head_only/drop_head/keep_first/keep_latter/…），把切片裁到"凉说的那一整句"，去头尾多余人声/他人插话/语气词。
- **36 条里 24 条被裁剪**（clean 12）；最小裁到 1.31s；**以 3–6s 完整句为主**；滤 <1.2s 碎片与「はい/えっ/ん？」纯应答。
- **不按"合并句"直切**（合并句跨角色→混入他人）。出处：TRAINING_PLAYBOOK §1/§2；KNOWLEDGE §2；E01_METHOD §4/§9。

## 7. 固化 v1 确认集
- `corpus/ryo_confirmed/` + `confirmed.pre_round5.tsv`：**36 条 / 114.58s ≈1.9min**。
- 【反推】集数分布：e01 4、e02 1、e03 2、e04 3、e05 7、e06 1、e08 2、e09 2、e10 4、e11 1、e12 3、recap1 4、recap2 2（e07 0）。含 6 条 recap（5.1）切片【存疑，见 §13】。
- 训练清单 `audio_list.v5.tsv` = **35 条 / 111.28s**（pre_round5 36 去掉 `round2_021_e01.wav` 3.3s；该排除原因未找到）。【存疑：文档"34条"= train 切分后? 未载】

## 8. 训练（正式配方）
- 起训权重：**`gpt_base_backup.pth`**（原始 UnifiedVoice fp16 3109MB；**不能用推理格式 gpt.pth**）。
- `train_v25_m3.py --config m3_finetune.yaml`：
  - **epochs 8**（v1 文档口径）、**lr 5e-5**、batch 2、
  - LoRA **r16 / α32 / dropout0.05 / target `c_attn,c_proj`（只打 attention）**、
  - `loraplus_lr_ratio=1.0`（无倍率）、text_weight 0.1、seed 42、bf16、**22050Hz**。
- 挑 best：`val_mel_loss`（v1 = 8.04）；结束 merge LoRA → `best_model.pth` → 复制为 `gpt.pth`（fp32 ~4999MB），备份 `gpt_v1_backup.pth`。
- 出处：TRAINING_PLAYBOOK §4；HANDOVER §4.3/§5；config/train/2.5.yaml。
- **⚠️ 复现陷阱**：当前 `m3_finetune.yaml` 已被后续实验改成 **epochs:4 + data_path=processed_data_uvr/audio_list_uvr(104条)**，**不能复现 v1**。复现 v1 须用 `audio_list.v5.tsv`(35条) + epochs 8 + data_path 指其 processed_data（该目录现不存在，需重跑 extract_codec_v25.py）。

## 9. 音色参考 timbre_deadpan
- 从确认集选中位 F0 两条拼：`round2_021_e01`（241Hz,3.3s）+ `round2_032_e10`（234Hz）→ **6.7s** `characters/ryo/prompts/timbre_deadpan.wav`。
- A/B：v4 低(210Hz 沙哑)→ v5 亮(278-299)→ v6 中位定版。要求：单人/无BGM/无混响/平淡。F0 std≤18Hz 是**合成口径**，自然语音实测 36-65Hz 不能套。
- 出处：HANDOVER §0/§5；SOURCES §3.2/§6；KNOWLEDGE §6。【存疑：规范8-12s，实际6.7s】

## 10. 合成（必须走 cli.py 正规，不是裸 infer）
- `index-tts\.venv\python.exe src\cli.py synth "<台词>" --emotion neutral --takes 4 --spk characters\ryo\prompts\timbre_deadpan.wav`
- 长文本：`cli.py plan/run` + `render.py`（分段 6-12s、pause 200ms、**crossfade 120ms**、**-16 LUFS**、peak天花板 -1dBFS）。
- 参数映射（engine.py）：**neutral 不传情绪参数**；**speed→duration_factor=1/speed**（0.82→1.2195；v1 当年 speed 可能 0.95→1.0526【存疑】）。
- 默认 `takes=4`（profile）；`synth.takes=4`。
- **教训**：裸 `IndexTTS2.infer`（我之前的 synth_*）无分段/无放慢/短参考/单采样 → 碎、快、长句崩。这不是模型坏，是没用 cli。

## 11. 验收门禁
- **CER = ASR转写 vs 原文**：**>0.35 判崩坏**（v1 实测 **0.07/0.22/0.00**，对应"金ないの？…貸してあげる/ベースは四弦だよ…/ふーん。で、今日は練習するの？"）。
- **cps = 字符数/秒**：正常 **5–8**；>10 过快 / <3 过慢。
- P4：机器只排序筛选，采用由人耳。
- 出处：TRAINING_PLAYBOOK §3；db scores takes 43-45 = 0.0667/0.2222/0.0（精确吻合）。
- 【存疑：项目 G4 目标 CER≤3%，与崩坏门禁 0.35 非一口径；v1 的 0.22 未达 G4】

## 12. db / 可观测证据
- takes 43-45（2026-12-06 20:27）CER 0.0667/0.2222/0.0 = v1 关键三句（v5 复现为 takes 73-75）。accepts 仅 2 条(M1/M2 测试)，v1 无 accept（靠 CER+人耳）。profile 定版 hash `b98ab4fefeb1`@22:09。
- 出处：db.sqlite takes/scores/accepts/runs。

## 13. 复现 v1 的最小动作（若要做）
1. 恢复 `audio_list.v5.tsv`（35条，已存在）；
2. 重跑 `extract_codec_v25.py --audio_list audio_list.v5.tsv --out processed_data`（现缺）；
3. `m3_finetune.yaml` 改回 epochs 8、data_path 指 processed_data、gpt_checkpoint=gpt_base_backup.pth；
4. 训练 → best_model → gpt.pth；用 timbre_deadpan + cli 合成 3 句 → CER 应复现 ~0.07/0.22/0.00。
- v5 曾用同 36 条 UVR 完美复现 v1。

## 14. 存疑/未找到（诚实清单）
1. **34 vs 35 vs 36 条**：清单 35、确认集 36、文档 34（疑 train 切分）。
2. **当前 m3_finetune.yaml 已漂移**（4ep/104条），非 v1 原始；v1 独立配置快照未找到。
3. **v1 合成 speed**：HANDOVER 说 v1 太快→v4 才定 0.82；v1 当年可能是 0.95。
4. **36 条含 6 条 recap(5.1) 切片**：与"5.1 训练必崩"结论矛盾，为何未毁 v1 未解释。
5. **processed_data 目录、v1 训练日志、gpt_v1_backup**：项目内均未找到（在引擎侧/未留）。
6. **台词表关系**：v1 不用台词表；v2+ 用 86 句；v8 用 Kaggle；352 句库另属——无总表。
7. **CER 口径**：G4 目标 3% vs 崩坏门禁 35%，v1 0.22 的定性未统一。
8. **v6/v7 无模型定义**；**v8b 结果未记载**。