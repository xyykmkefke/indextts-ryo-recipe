# 项目知识库 · 避坑与经验（voice-ryo）

> 用途：沉淀藏在代码 / 数据 / 配置里、文档没写或写错了、能直接指导实践的"隐性知识"。
> 来源：对 `src/`(11)、`tools/`(25)、`docs/`(4)、`scripts/`(4) 及全部数据台账逐文件通读后的提炼。
> 维护：发现新的坑 / 反直觉事实，直接补到对应小节，并在文末"更新记录"加一行。
> 铁律不变：**不确定先读文档与真实数据，再动手；一切自动判定都只是"提案"，采用由人耳决定（P4）。**

---

## 一、缓存与复现（最容易被误判"为什么全量重跑"）

- **take 指纹** = `sha256(text + params + engine + profile_ver + seed + spk_prompt)`（`src/store.py`、`src/engine.py:113`，`sort_keys=True`）。由此推出：
  - **改 `profile.yaml` 任意一个字节（哪怕注释 / 无关字段）→ `profile_ver` 变 → 所有 take 缓存失效、全量重合成。**
  - **`pause` 不进指纹**（改停顿只影响 render 拼接，不触发重合成）——设计意图，非 bug（`engine.py:117`，DESIGN P5）。
  - **`inproc` ↔ `http` 两引擎缓存不共享**（`engine.name` 进指纹）。
  - `--takes` 扩容安全（前 N 个 seed 不变）；**改 `--seed` 全部失效**。CLI 内 `seed = base + i`，默认 `base=42` → 42,43,44,45。
  - `params` 含 `duration_factor` 与 `emo_audio_prompt` 绝对路径 → **改 speed 或换 prompt 文件路径都改指纹**。
- ⚠️ **`profile.synth.seed=null` 并未被 CLI 使用**——CLI 硬编码 `seed_base=42`。想"定版固定 seed"要改 `src/cli.py`，改 profile 无效。
- `store` 的 SQLite 只是索引；缓存命中还需**输出 wav 文件实际存在**（`cli.py:95`）。删了 wav 但 DB 有记录 → 会重合成。
- `get_line` 先查后插（无 DB 级 UNIQUE）；`params_json` 含 spk → **换 `--spk` 会新建一条 line**（合理隔离）。

## 二、数据字段的隐含语义（台账里最坑人的列）

| 字段 | 真实含义 / 坑 |
|---|---|
| `candidates.f0_med` | 全池中位 **286 Hz**（p90=324），远超 profile 的 165–225；真正选用的在 **170–230 Hz**。**音高必须人工硬筛，自动 QC 不管音高** |
| `candidates.turn_sim` | 切片前后半段"说话人相似度"（判多说话人），**不是音色相似度**；`<0.5` 判 `multi_spk` 弃用（316 条声学 QC=PASS 但仍被弃即因它） |
| `quote_new.ratio` | 引用文本占字幕窗口比例；**`<0.6` = 字幕对不上/半句，音频大概率不干净**（扩池分层终审依据） |
| `sim`（ranked） | 说话人余弦相似度。**v1 与 v2 打分口径不同、分布不可比**：v1 中位 0.586、v2 中位 0.695。**阈值必须绑定版本** |
| `verdict`（confirmed） | 10 种"裁剪指令"：`clean/tail/drop_head/keep_first/keep_latter/head_only/tail_only/middle_only/keep_latter+drop_tail/tail+drop_head_tail`；裁剪后最小仅 **1.31s** |
| `text_src` | `subs`(字幕优先) / `asr`(兜底)；recap 双语包只取 `Text - JP` |
| `cluster` | 音色聚类 C0/C1/C2（F0 分堆，仅供粗看，不能单独定角色） |

**必剥控制符**：ASS/PGS 双向控制符 `U+200E/200F/202A–202E/2066–2069` 会污染训练文本（`corpus.py:173`）。

## 三、声纹 / 音色链经验（round2→5 的真实规律）

- 声纹排序用**与最近锚点的 max-余弦**（不是均值，因锚点跨语域）；经验阈值：**≥0.75 进盲听、≥0.65 进 deadpan 预筛、全池中位 ≈0.59**（说明大多数候选根本不是凉）。
- **锚点 `turn_sim` 只有 0.52–0.78**——短切片前后半段声纹天然偏低，**不能用 turn_sim 阈值卡锚点**。
- 每轮盲听**约 60–75% 候选被判 reject**（round2 92 判→reject 62；round3 20→reject 15）——别指望候选池质量。
- round5 方法转向：从"相似度排序"改"**按语域关键词（バイト/ベース/お金/別に）定向挖 + 引用级切片**"，因纯声纹排序已到顶。
- `score.spk_sim` 用 CAMPPlus（与引擎 spk 同模型同口径）；**声纹分不清凉 vs 喜多/虹夏**（`spk_probe` 实测），声纹只作粗筛。

## 四、切分 / 评分 / 渲染的坑

- **`compile` 的 pause 只挂在"一个物理行切出的最后一片"**（中间片 `pause=0` → 走交叉淡化连读）。这是理解 render 接缝行为的关键（`compile.py:164`）。
- **`score` 对"未打分的 take"在 penalty 模式下 F0 分虚高到 1.0**（`f0_std=None→0→min(1, f0_max/1e-6)=1`，`score.py:244`）。→ **`render --auto` 前必须 `vls score`**，否则可能选到静音/未打分的片。
- **`render` 反查 line 只用 `text+register`**（`render.py:105`），但 line 真实唯一键含 `lang/params_json`——多音色/多 seed 时会**取 id 最大那条**，可能渲染错 take。
- **neutral 的 `alpha:0.0` 在代码里被忽略**：neutral 走"不传情绪参数"分支，等价于全零 `emo_vector`（07 实测 F0 std 38.9 vs 37.5）。
- **`duration_factor = 1/speed`**（speed 0.82→factor 1.22 变长）；http 侧限 `[0.5,2.0]`，**inproc 无限制**——两引擎极端 speed 行为不一致。
- render 两级增益：①单 take 峰值 > -3dBFS 先压到 -3dBFS（只降不升）；②整体 LUFS→-16，但若 `peak+gain > -1dBFS` 以峰值天花板优先（宁低勿削）。

## 五、配置漂移 / 文档过时（★ 最容易踩的"文档骗人"）

- **`corpus.py` 的 3–10s 时长窗、去重规则是代码硬编码**，与 `config/corpus.yaml` 的 `slice.min/max` **重复但不同步——改 yaml 不生效**。
- **字数上限三处不一致**：`LONGFORM §4` 写"40/70"，`narration.yaml`/`DESIGN` 是"**42/72**"。
- **speed 混乱**：`DESIGN §5.2`、`07/08` 脚本用 **0.95**，`profile.yaml` 现值 **0.82**。
- **训练配方两份打架**：`config/train/2.5.yaml`(epochs5 / lr1e-4 / ratio4.0) vs `config/train/m3_finetune.yaml`(epochs8 / **lr 5e-5** / **ratio 1.0**)，且 `m3_finetune.yaml` 的 schema 不满足 `scripts/05_check_recipe.py`（**直接跑 05 会判 FAIL**）。
- `MODEL_VER="2.5"` 在 `compile.py` / `engine.py` 多处各写死一份；`norm_text` 正则 `corpus.py` 与 `score.py` 口径不同（score 含 `ー`）。

## 六、跨文件通用经验

- **"12 字滚动重叠"是全项目统一去重指纹**：`dedupe_sfx` / `make_deadpan` / `mine_subtitles` / `nofit_manual` 全用它对齐"同句不同版本 / 总集篇 vs TV"。
- **pad 是"场景量"不是全局量**：锚点去尾 0.3s（防他人残留）、`apply_verdicts` 0.15s（0.3 会带被丢句起音）、`nofit` 头 0.2 / 尾 0.3 非对称。
- **F0 std 双口径**：规范 18Hz 是**合成口径**；自然语音 36–66Hz，直接套 18 必得空集。
- **recap（总集篇）占候选 32%**——必须与 TV 版按句去重，别重复计数。
- **台词站是改写非原文**（`PROJECT §7#16`）→ 归属靠台词表，但文本↔音频必须 difflib 模糊滑窗，命中后仍需人耳审"音频是否干净、只含凉"。
- 台词表解决"**文本归属**"，终审解决"**音频质量**"——两者不可互相替代。

## 七、环境 / 跨 venv

- **三套 venv 绝不混用**：`.venv`(ASR / 标准库) / `index-tts\.venv`(torch / 引擎 / score) / `.venv-uvr`(分离 + soundfile)。`score` 用 `FORGE_PY` 跨 venv 拉 `asr_worker`。
- **`extract_codec_v25.py` 必须设 `INDEX_TTS_ROOT`**（脚本 `ROOT=os.environ.get("INDEX_TTS_ROOT", r"C:\index-tts")`），否则 ROOT 默认算成 `C:\index-tts` 直接 `FileNotFoundError`（已踩）。
- Windows CUDA：需手动 `add_dll_directory(nvidia/*/bin)`；`HF_ENDPOINT=hf-mirror.com` 兜底下载。
- `soundfile` 只在 `.venv-uvr` 中；读写 wav 脚本（如精听拼接）要用 `.venv-uvr\Scripts\python.exe`。
- pip：全局 `PIP_USER=1`，venv 内装包须 `--no-user` + `PIP_USER=0`；源降级链 tuna→aliyun→官方。

## 八、死代码 / 小 bug（读代码时要知道）

- `pipeline.py extract_subs` 有死代码（算后未用）。
- `ryo_nofit_manual.py` 有永远 `pass` 的死分支，且该轮 **0/9 命中**（`nofit_clips.tsv` 为空，该 NOFIT 清单当前无价值）。
- `spk_turn_check.py` docstring 写 0.75/0.60、代码实际 `0.50`；`ryo_deadpan` 首条 `sim=1.0` 是**锚点自身切片自匹配**混入。
- `ryo_ranked.tsv` 与 `ryo_ranked_core.tsv` **字节完全相同**（冗余副本）。
- `corpus.py` 的去重占位 `seen_text.setdefault(tn,"")` 对**被其它原因拒收的行也占坑**——统计口径需留意"被拒也占坑"。

---

## 附录 A · 对"扩池重训 v2"最关键的 3 条

1. **语料量真相**：现有确认集 **36 条 ≈ 1.9 分钟**，低于 ABSORB 实证的"**50 条 / ~6 分钟**才明显收益"门槛——这就是扩池的必要性。
2. **确认集裁剪后最小仅 1.31s**（<3s 微调建议下限）——`extract_codec_v25` 的 `min_duration_sec=1.0` 能放行，但过短片段贡献弱，扩池后占比会被稀释。
3. **`m3_finetune.yaml` 与标准 2.5 配方偏差大**（lr 5e-5 vs 1e-4、ratio 1.0 vs 4.0、epochs 8 vs 5）——`HANDOVER §4.3` 记的就是当前这套（epochs8/lr5e-5/loraplus1.0），是有意为之，重训沿用即可。

## 附录 B · 配置/文档冲突速查

| 项 | A 处 | B 处 | 现状 |
|---|---|---|---|
| 字数上限 | LONGFORM §4: 40/70 | narration.yaml/DESIGN: 42/72 | 以 42/72 为准 |
| speed | DESIGN §5.2 / 07 / 08: 0.95 | profile.yaml: 0.82 | 以 0.82 为准（脚本是旧值） |
| 训练配方 | 2.5.yaml: lr1e-4/ratio4.0/ep5 | m3_finetune.yaml: lr5e-5/ratio1.0/ep8 | 重训用 m3_finetune |
| 切片时长窗 | corpus.yaml slice.min/max | corpus.py 硬编码 3–10s | 改 yaml 不生效 |
| F0 平淡门槛 | 规范: ≤18Hz（合成口径）| 自然语音: 36–66Hz | 选片按升序不卡 18 |

---

## 附录 C · 扩池重训 v2 失败教训（2026-12-06，★ 慎重复用）

一次"扩池重训"从开工到回滚的完整教训，避免再次重蹈覆辙：

1. **训练输入权重格式**：`gpt.pth` 是**推理格式**（`{"model": {"inference_model.*", "gpt.wte.weight"}}`），`train_v25_m3.py` 的 `load_UnifiedVoice(strict=True)` **无法加载**（unexpected keys 报错）。训练必须从**原始训练格式**的 `gpt_base_backup.pth`（456-key）出发。v1 推理权重已备份 `gpt_v1_backup.pth` 供回滚。
2. **quote 文本-音频不对齐 = 生成崩坏主因**：quote 的 `sub_text` 是模糊匹配到的**半条字幕行**，音频却是完整句甚至夹带他人（"えっ?"）。直接重训时 **text loss 几乎不降（5.99→5.88）、生成语速乱/不成语言**。→ 必须先做 ASR 对齐清洗（保留 CER≤0.3，剔除他人/错配；本次 53→31 条）。
3. **音质才是硬门槛（致命）**：即使对齐清洗后重训（67 条，text loss 7.07→4.58 证明映射学到了），**音色仍沙哑、卡痰、完全不如 v1**。根因：**quote 来自 UVR 分离人声切片，高频损失 / 分离残留**（`ab_check.py` 可量化，高频比塌陷 >3dB 即磨平），微调把音色带坏。→ **扩池不能只审"是不是凉"，必须先审"音频音质"（SNR / 高频 / 分离残留）**。
4. **短样本拉低平均语速**：31 条保留 quote 多为短促句，重训后平均时长偏短（line3 1.16s vs v1 1.88s）；靠 speed 0.55 可放慢到正常（治标，非治本）。
5. **结论 / 未来方向**：quote 素材音质不达标，当前**不可用于微调**；v1 音色好，作为定版保留。若仍要扩池：换更强分离（roformer）、只选高 SNR 干净片段、`ab_check` 量化高频后再入池；否则放弃 quote、另找高质量音源。

## 附录 D · 扩池探索完整结论（quote / recap / roformer 三线全否，2026-12-06）

围绕"给 v1 扩池增加干净凉语料"，把三条技术路线都验证了一遍，**全部走不通**：

| 路线 | 做法 | 结果 |
|---|---|---|
| ① TV 正篇 quote（UVR-HP2）| 台词表↔字幕模糊匹配 → UVR 切片 | 音质沙哑（flat≈0.126，约确认集 3 倍），重训毁音色 |
| ② Recap 5.1 中置 | 从 Recap DTS 5.1 中央声道取人声 | 5.1 中置 = UVR 已分离（无增益）；但 recap 切片音质达标率 79%；五道筛选（音质+台词表/声纹归属+单人+ASR对齐+去重）后**仅 4 条**可用 → 量太少 |
| ③ roformer 全量重分离 | vocals_mel_band_roformer（SDR 12.6）对 S01 立体声重分离 | **12 段纯对话量化：flat 0.032 vs HP2 0.021（roformer 更脏，噪声约高 50%）、hnr 持平、仅 cent 略高（高频噪声）；不比 HP2 干净** |

**根本结论：可用凉原声素材本身稀缺，且现有 UVR-HP2 分离已是够用的最优。换分离算法（roformer）无增益；换 5.1 源（recap）量不够。想真正扩池只能靠新的原始素材（新季/新作/更大语料），不是"现有素材 + 换算法"能解决。**

**归属判据澄清（重要）：** 声纹（CAMPPlus）分不清凉 vs 喜多/虹夏，**不能**用于判"是不是凉"；权威归属靠**人物台词表**（animemanga33，按 1–12 话）。台词表是 TV 版的（剧场版=TV 重剪、台词相同），本地已有 recap 官方字幕=完整剧场版台词。台词表只 86 句精选，覆盖有限（recap 候选里仅匹配 7 条）。声纹只宜作音色一致性辅助。

**本轮可复用工具（已落库）：** `ryo_audio_quality.py`（音质量化 flat/hnr/contrast）、`ryo_clean_quotes.py`（ASR 对齐 CER 清洗）、`ryo_recap_screen.py`（五道筛选）、`ryo_merge_round5.py`（quote 落库合并）、`separate_roformer.py`（roformer 分离）、`ryo_quote_match_roformer.py`（台词表↔roformer 源截取）。

---

## 更新记录

- 2026-12-06：初版，源自对 src/tools/docs/scripts + 数据台账的逐文件通读提炼。
- 2026-12-06：补 **附录 C**（扩池重训 v2 三次失败教训：权重格式 / 文本-音频不对齐 / quote 音质沙哑卡痰）。
- 2026-12-06：补 **附录 D**（quote / recap / roformer 三线全否 + 归属判据澄清）。