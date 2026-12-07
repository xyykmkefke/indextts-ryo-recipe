# 角色语音工坊 · v8 已认可素材数据集（104 条）

> 目的：把 **P4 逐条听审通过的 104 条凉语音**固化下来。**以后扩池 / 换音源重训，直接复用此规格，不必重新人工听审筛选。**

## 权威来源（三处，互为备份）

| 用途 | 位置 |
|---|---|
| **规格表（重切用这个）** | `voice-ryo/corpus/v8_accepted.tsv` — 列：`ep, line_start, line_end, ja_text, dur, origin, file` |
| 音频 + 清单存档 | `work/final_dataset/`（104 个 `.wav` + `manifest.csv`）— **Roformer 音源版** |
| 说明文档 | 本文件 `voice-ryo/docs/V8_DATASET.md` |

> 每条的行段 `[line_start, line_end]` 就是"这句在日文字幕个体行里的起止行"，配合 `ep` 即可定位；`ja_text` 为训练文本。**边界与内容已由人工确认，复用时无需再听。**

## 分布（104 条 / 约 379s）

E01:8 E02:9 E03:7 E04:21 E05:13 E06:1 E07:3 E08:3 E09:11 E10:9 E11:12 E12:7（多行合并句 29 条）

## 筛选历史（为什么是这 104 条）

全季凉台词 → Kaggle 角色标注 + 日文字幕行段对齐 → 自动切句 + 词级 ASR 完整度/噪声守卫 → **P4 逐条听审**：
- **弃**：强情绪（哭腔/激动/感激）、夸张演绎（快速机械念稿）、含他人拟声短词（ええ～/えっ/ぐあっ）、混入他人的行段、<2s、末尾混动静（能量精切后仍不净者）。
- **留**：轻情绪（严肃/劳累）、干净完整句、长句完整者。
- 详细规则见记忆「凉语音素材听审筛选规则」与 `voice-ryo/docs/E01_METHOD.md`。

## 如何复用（不重筛）

1. **换音源重切**（如回 UVR 7_HP2）：按 `v8_accepted.tsv` 的 `[ep, line_start, line_end]` 从该集**新音源**切对应行段，`ja_text` 作训练文本。边界/内容已定，**无需重新听审**。
2. **扩量**：新增集走同流程，但**这 104 条不必再核**。
3. **注意音源域**：`work/final_dataset/*.wav` 是 **Mel-Band Roformer** 版；v8 崩坏已对照确证为 **Roformer 训练域问题**，故 v8b 用**同一规格 + `7_HP2-UVR` 音源**重切重训。

## 剔除记录

被弃条目与原因：见对话听审记录、`tools/apply_feedback.py` / `tools/apply_final.py` 的 DROP 集、`work/final_tofix.tsv`（待修记录）。门禁规则见 `project-voice-ryo-training-playbook` 与 feedback「凉语音素材听审筛选规则」。