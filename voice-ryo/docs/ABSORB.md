# 经验吸收（ABSORB）· 同赛道项目怎么做的，我们抄什么

| 项 | 内容 |
|---|---|
| 版本 | v0.1 |
| 日期 | 2026-12-05 |
| 方法 | **拉源码逐行核对**，不读 README 转述；参数以代码默认值为准 |
| 覆盖面 | 元信息扫了 6 个仓库；实读代码 5 个（risingore、asr-pub、hxyinan、Einzieg 全读关键文件；Mars-1438 只看了目录与文档标题） |
| 产出 | `config/train/2.0.yaml`、`config/train/2.5.yaml`、`scripts/05_check_recipe.py` |

---

## 1. 五条结论

1. **配方完全可以照抄，但要照抄代码里的值，不是 README 里的说法。** 两个不相干的仓库（risingore 3 星 / asr-pub 343 星）在 `lora` 与 `optimizer` 两段上**逐字段相同**——这比任何单个仓库的自述都可信。
2. **"50 条就能测出收益"这件事成立了。** risingore 用 ~50 条片段 + 8 GB 显存跑 LoRA，意味着 M3 不必先攒 30 分钟语料才能验证"微调值不值"。
3. **2.0 与 2.5 不是同一套东西，配方不能平移。** 采样率 24000 vs 22050、bpe 词表 12000 vs 60509、LoRA 打 4 类矩阵 vs 只打 2 类注意力。混用不会报错，只会训出一个"能出声但不像"的模型。
4. **同赛道没有人在做"选择"。** Einzieg 做到了"一行多个渲染 + 选中一个"（`renders[]` + `selectedRenderId`），但**没有任何打分字段**。择优这一层是我们真正的空位，不是包装。
5. **语料的自动转写够用。** asr-pub 用 ASR + 标点模型生成文本、**未人工校对**，270 条照样训出可用模型。这把我们的 M2 人工校对工作量砍掉一大半。

---

## 2. 读到的真实配方（可复现）

### 2.1 两版共用、两仓库互相印证的部分

| 参数 | 值 | 出处 |
|---|---|---|
| `lora.r` / `alpha` / `dropout` | 16 / 32 / 0.1 | risingore `train.py:43-45`；asr-pub `config.yaml:128-131` |
| `target_modules` | `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj` | 同上（4 类 × 24 层 = 96 个矩阵） |
| 基础学习率 | 5e-5 | 两家一致 |
| LoRA+ B 矩阵倍数 | 8.0 | 两家一致 |
| 权重衰减 / warmup | 0.01 / 0.1 | 两家一致 |
| 双 CE 损失 | `0.1·CE(text) + 0.9·CE(mel)` | risingore `train.py:56,155`；asr-pub `text_weight: 0.1` |
| 说话人条件 | 训练集 **medoid** 初始化，且**作为可训练参数** | risingore `train.py:247-251`、`extract_codec.py:214-223` |

### 2.2 两版真正不同的地方

| 维度 | 2.0 | 2.5 | 后果 |
|---|---|---|---|
| 采样率 | 24000 | 22050 | 音频预处理的 resample 目标不同 |
| bpe 词表 | 12000 | 60509 | **`bpe.model` 不能互换** |
| LoRA 目标 | 4 类（含 MLP） | 2 类（只注意力） | 2.5 的配方打到 MLP 上是无效参数 |
| dropout | 0.1 | 0.05 | — |
| 学习率 / LoRA+ | 5e-5 / ×8 | 1e-4 / ×4 | 2.5 更激进但只动注意力 |
| warmup | 0.1 | 0.03 | — |
| epoch / batch | 15 / 4（或 1×4 累积） | 5 / 2 | — |
| 最优判据 | `val_loss` | `val_mel_loss` | — |
| 存盘形态 | 只存 `lora_*` 权重 + speaker_cond | **合并成整权重**（`merge_lora=True`） | 2.5 产物可直接推理，2.0 需 merge 步骤 |

### 2.3 数据侧（比配方更值钱）

| 事实 | 数值 | 出处 |
|---|---|---|
| 训练数据实测规模 | 30.03 分钟 / 270 条 / 均值 6.67 秒 | asr-pub `README_zh.md:19-30` |
| 训练验证切分 | 244 / 26（约 9:1） | 同上 |
| 片段时长过滤 | 1.0–20.0 秒，超窗**直接跳过** | risingore `extract_codec.py:55-58,142` |
| 文本来源 | ASR + 标点模型，未人工校对 | asr-pub 明确写「存在一定错误率」但仍可用 |
| 数据契约 | `音频路径 \t 文本` 单文件，训练/验证自动切 | asr-pub 调用示例 |
| 长行硬上限 | `max_text_tokens: 600`、`max_mel_tokens: 800`（2.0） | 两家 `config.yaml` 的 `gpt` 段 |

**对我们的直接含义**：`config/corpus.yaml` 现在切 3–10 秒、均值会落在 7–8 秒，正好在 1–20 秒窗口里且接近 asr-pub 实测的 6.67 秒——不用改。若要凑 risingore 的 50 条门槛，约需 6–7 分钟干净音频，比原先估计的 15–25 分钟宽松得多。

### 2.4 工程侧（Einzieg 的数据模型）

| 实体 | 关键字段 | 借什么 |
|---|---|---|
| `ProjectConfig` | `episodes[]` | 项目→分集 |
| `ScriptLine` | `speaker`、`text`、`override{}`、`start_ms/end_ms` | **行级参数覆盖** + 时间轴 |
| `MAX_SCRIPT_LINE_TEXT_CHARS` | **60** | 单行硬上限，写死在常量里 |
| `JobRecord` / `JobLineRecord` | 行级状态机 `pending/running/done/skipped/failed`、`continue_on_error`、`skip_existing` | 可恢复批处理 |
| `StudioTableRowRecord` | `renders[]` + `selectedRenderId` | 多 take + 选中，**无打分** |
| `AudioMergeReport` | `mode: sequence\|timeline`、`gap_ms`、`tail_padding_ms` | 拼接语义显式化 |
| `GenerationOptions` | `temperature/top_p/top_k/num_beams/repetition_penalty/length_penalty/max_text_tokens_per_segment/interval_silence` | 推理可控项清单（我们只暴露其中 5 个） |

---

## 3. 逐条吸收：落到哪个文件、怎么验收

| # | 吸收项 | 我方落点 | 验收 |
|---|---|---|---|
| A1 | 2.0 配方（含累积步数、早停） | `config/train/2.0.yaml` | `05_check_recipe.py` 全绿 |
| A2 | 2.5 配方（只动注意力、存盘合并） | `config/train/2.5.yaml` | 同上 |
| A3 | 配方越界即拦 | `scripts/05_check_recipe.py` | 负例（采样率/dropout 篡改）必须退 1 |
| A4 | 1–20 秒训练窗 | `config/train/*.yaml: dataset.*_duration_sec`；切片窗交叉校验 | 脚本比对 `corpus.slice ⊂ 训练窗` |
| A5 | medoid 说话人条件 + 可训练 | `profile.yaml` 增 `speaker_condition` 段（M3 填） | 档案里能查到 medoid 来自哪条片段 |
| A6 | 60 字符行上限 | `docs/DESIGN.md §4.4` + 编译期切分 | 编译超长行必须报错不静默 |
| A7 | 多 take + 人工选中 | 已有 `takes`/`accepts` 表 | 保留；**并加 `scores`**（Einzieg 的空位） |
| A8 | 行级状态机 | 已有 `runs` 表 → 增行级状态（M2） | 中断续跑不重做已完成行 |
| A9 | 拼接语义显式化 | `render` 配置增 `gap_ms`、`tail_padding_ms`、`mode` | plan 里可见，不藏在代码里 |
| A10 | 版本锁定不可混比 | `plan.model_version`；take 记录 `model_ver` | 跨版本 take 禁止进同一排序 |

---

## 4. 被实证推翻的四个假设

原先立项时的判断，读过代码后要改：

1. ~~必须先攒 15–25 分钟语料才能微调~~ → **50 条（约 6 分钟）即可跑通并判断收益**。M3 的止损点从"语料不够"改成"50 条跑完相似度不涨"。
2. ~~ASR 文本必须人工逐条校对~~ → **不必**。asr-pub 用未校对文本训出可用模型。我们要做的是**保留标点**（停顿与切分依赖标点），把错误率交给 `scores.cer` 事后度量。
3. ~~参考音频必须固定不变~~ → **条件向量可训练**。微调后模型自带音色，推理时不再挂参考音频；参考音频退化为"零样本载体"的输入。
4. ~~2.0 的 LoRA 脚本改个版本号就能上 2.5~~ → **不能**。词表、采样率、目标模块三处全不同，硬上等于白训。

---

## 5. 明确不采纳

| 不采纳 | 来源 | 原因 |
|---|---|---|
| DPO 偏好对齐 | SrQingChen | 需要成对偏好数据；单角色旁白没有偏好对，标注成本远超收益 |
| TRT / Triton / vLLM 后端 | SrQingChen、Ksuriuri | 单机单角色旁白，吞吐不是瓶颈；且 vLLM 路径偏 1.x |
| 多角色 / 项目隔离 | Einzieg、Unitale | 我们只有一个角色，多角色是负资产 |
| Web UI / Studio 表 | Einzieg、SrQingChen | CLI 更快；M1–M2 不做界面 |
| ComfyUI 节点 | 多个 | 图形化不利于批处理与回归 |
| SFX / BGM / 多轨混音 | Mars-1438 | 旁白只需要一条人声轨 |

---

## 6. 还差的（不假装读过）

| 项 | 状态 | 影响 |
|---|---|---|
| SrQingChen 的 `tools/loudness_probe.py`、`continuity_acceptance.py` | **未读**（48 MB 包没下完，仅看了目录） | 旁白连续性验收的具体阈值仍是我们自己拍的，不是抄的 |
| Mars-1438 的 `docs/技术路线_长篇台本与时间轴.md`（244 KB） | 未读 | 长文切分参数暂用 Einzieg 的 60 字符上限兜底 |
| 两版配方的实际 loss 曲线 | **无法验证**（本机无 GPU） | 配方状态只能是 `candidate`，跑通后才允许改 `validated` |
| `extract_codec.py` 的 `hidden_states[17]` 这一层选择 | 未验证为何是 17 | 属于上游实现细节，不改，只记录 |

---

## 7. 决策

1. **M3 先跑 2.0 配方**（门槛低、有 8 GB 实证），2.5 配方只备着，版本升级时用。
2. **配方作为数据入库**（`config/train/*.yaml`），不写死在脚本里——换模型版本只换配置文件。
3. **加一道配方门禁**：开训前必须 `python scripts/05_check_recipe.py` 退 0。
4. **不追求"抄到一模一样"**：抄的是"两仓库互相印证的区间"，落在区间内即可，具体值按我们的语料量调。

---

## 8. 引用与许可

| 仓库 | 许可 | 我们用了什么 |
|---|---|---|
| risingore/index-tts-2-lora | MIT | `train.py` 与 `extract_codec.py` 的参数与流程 |
| asr-pub/index-tts-lora | Apache-2.0 | `config.yaml` 调度参数、数据规模与文本来源结论 |
| hxyinan/index-tts25-lora-finetune | MIT | `finetune_config.yaml` 全量 |
| Einzieg/IndexTTS-Studio | MIT | 数据模型字段与 60 字符上限 |
| Mars-1438/indextts2-longform-workbench | NOASSERTION | 仅目录层面参考，未取实现 |

**只抄数值与结构，不复制代码**；模型权重与其衍生物受上游 bilibili 许可约束，不得公开分发。
