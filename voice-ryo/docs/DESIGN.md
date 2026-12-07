# 设计稿（DESIGN）

| 项 | 内容 |
|---|---|
| 版本 | v0.1 |
| 日期 | 2026-12-05 |
| 输入 | `../../参考/先行项目调研-2026-12-05.md` + `../PROJECT.md` |
| 目标 | 定下架构、数据模型、关键机制，供 M1 直接实现 |

---

## 1. 从先行项目学到什么

| 来源 | 学到的东西 | 落到本项目的设计 |
|---|---|---|
| asr-pub/index-tts-lora | 数据契约越简单越好：`音频路径 \t 文本`，训练/验证自动切分 | 语料统一为 `manifest.tsv`，所有工具读同一份 |
| risingore/index-tts-2-lora | 说话人条件用训练集 medoid 初始化；微调后不再依赖参考音频 | 角色有"零样本"与"LoRA"两种载体，共用一份档案 |
| SrQingChen/IndexTTS-2.5-Pro | 表现力是**逐句决策**；Best-of-N 比调参有效 | 计划按行编译，行级覆盖；每行 N take 择优 |
| Einzieg/IndexTTS-Studio | 项目→分集→角色→行的实体关系；行级参数、SRT 合并、可恢复队列 | 直接照搬四层实体 + 任务表 |
| Mars-1438 长文本工作台 | 输出不是单个 wav，是"轨道工程" | 成品以"轨道 + 时间轴"组织 |
| sdsds222/Unitale | LLM 拆剧本/判情绪有效，但误判无法纠正就是灾难 | LLM 只产出**可编辑的计划草案** |
| ComfyUI 各节点 | 把 20 个采样参数摊给用户 = 没人会用 | 参数三层收敛：角色默认 / 场景预设 / 行级覆盖 |
| Ksuriuri/index-tts-vllm | 批量比单条快一个量级 | 执行器按"批"调度 |
| TTS-Audio-Suite / TTS-WebUI | 多引擎 = 依赖地狱 | 只接 IndexTTS，适配器接口留一个，不实现第二个 |

> 本表的展开版（含逐字段核对到的数值、来源文件、被推翻的假设、明确不采纳项）见 `docs/ABSORB.md`。设计上可执行的部分已落成 `config/train/{2.0,2.5}.yaml` 与 `scripts/05_check_recipe.py`。

---

## 2. 七条设计原则

**P1 意图与执行分离。** 文本和标签是意图，参数是执行，中间必须有可 diff 的编译产物（plan）。

**P2 计划是纯函数输入。** `plan + profile_version + model_version + seed` 唯一决定输出，重跑必须一致。

**P3 决策下沉到行。** 参数按 `默认 → 角色 → 预设 → 段落 → 行` 五级继承，就近覆盖。

**P4 人在决策环上。** 自动打分只做排序和淘汰，不做"采用"；采用必须人工标记且可回滚。

**P5 一切内容寻址。** take 以 `sha256(text + synth_params + engine + profile_ver + seed)` 命名，SQLite 只做索引。**`pause_after` 不在指纹里**——停顿属时间轴属性，改了停顿不该触发重合成（已由 `06_check_narration.py` 卡死）。

**P6 单角色，多语域。** 不做多角色，做同一角色的多个语域：常态、冷嘲、聊摇滚、乞讨、醉态。

**P7 评测内建。** 每次批量渲染顺带产出 CER / 相似度 / F0 方差 / 响度，存进 `runs` 表。

---

## 3. 分层架构

```
0 资产层   corpus/ manifest.tsv prompts/ lexicon nonverbal
1 意图层   带标签的文本（人写）
2 计划层   plan.json（编译产物，可 diff、可进 git）
3 执行层   adapter: zeroshot | lora；批量、并发上限、重试、缓存
4 决策层   自动打分 → 排序 → 人工 accept → 台账
5 输出层   时间轴、静音、响度归一、交叉淡化、导出 + 评测
```

**1→2 和 2→3 是两个断点。** 调标签不碰 GPU；调引擎不改文本。

---

## 4. 数据模型

### 4.1 实体

```
character → register → preset → project → episode → plan → line → take → scoring
```

### 4.2 SQLite 表

| 表 | 关键字段 | 说明 |
|---|---|---|
| `characters` | id, name, profile_path, profile_hash | 档案改了就换 hash |
| `plans` | id, episode_id, path, compiled_at, script_hash | 计划 + 源文本 hash |
| `lines` | id, plan_id, idx, text, register, params_json, duration_target | params 是合并后的结果 |
| `takes` | id, line_id, sha256, path, engine, model_ver, seed, created_at | 内容寻址 |
| `scores` | take_id, cer, spk_sim, f0_std, f0_mean, lufs | 自动指标 |
| `accepts` | line_id, take_id, accepted_by, accepted_at, note | 人工采用，取最新 |
| `runs` | id, plan_id, started_at, finished_at, engine, ok/fail, cost_sec | 一次批量 |
| `anchors` | run_id, take_id, spk_sim, f0_mean | 锚点句 |

### 4.3 参数继承

```
default.yaml → profile.yaml → register → preset → line.params
```

`null` 表示显式清空。合并结果写回 `lines.params_json`，执行时不再重算。

### 4.4 行、渲染与选中（照 Einzieg 抄字段，补它缺的层）

Einzieg 的实体关系直接可用，但它停在"多版本 + 选中"，没有打分。我们的结构是：

```
line 1 ──< render (N 个 take) ──< score (自动指标)
   └── selected_render_id ──< accept (人工采用，可回滚)
```

| 字段 | 来源 | 说明 |
|---|---|---|
| `line.text` | Einzieg `ScriptLine` | **硬上限 60 字符**（`MAX_SCRIPT_LINE_TEXT_CHARS`）；超长由编译器在标点处切，不静默截断 |
| `line.override{}` | Einzieg | 行级参数覆盖，与 §4.3 的第五级合并 |
| `line.start_ms/end_ms` | Einzieg | 有时间轴需求的场景才填 |
| `render.take_idx` | 本项目 | 第 N 个候选，0 起 |
| `render.selected` | Einzieg `selectedRenderId` | 每行最多一个，切换即覆盖 |
| `score.*` | **本项目新增** | `cer / spk_sim / f0_std / lufs`；Einzieg 没有，这是我们的差异点 |
| `run.line_status` | Einzieg `JobLineRecord` | `pending/running/done/skipped/failed`，中断续跑按行跳过已完成 |

合并参数由 Einzieg 的 `AudioMergeReport` 补三项，显式进配置而非藏在代码里：`mode(sequence|timeline)`、`gap_ms`、`tail_padding_ms`。

---

## 5. 关键机制

### 5.1 计划编译

```
[scene: 社团教室]
[register: neutral]
今天也……没什么事。 [pause:0.4]
[register: begging]
那个……能借我一千日元吗？
```

编译为逐行 JSON：`idx / text / register / params / pause_after / est_sec`。

**切分规则（照 Mars-1438 的四步，`config/narration.yaml: split`）**：

1. 只在**括号深度 0** 的句末标点（`。！？!?…\n`）切——引号、括号、旁白括注内部不切；
2. 按字数上限合并（上限 = 语速 × 段时长上界，中文 42 / 日文 72，不手写）；
3. 仍超长 → 在深度 0 的逗号顿号处再切；
4. 找不到安全切点 → **整段保留并标 `over`**，进 issues 交人工，禁止静默截断。

标点定基础停顿（默认 200 ms，上限 5000 ms），`[pause:x]` 覆盖；编译期完成拼音/假名标注；未定义 register 直接报错，不静默降级。

**语速自校**：`est_sec` 先用 3.5 字/秒（中文口径），一旦有已生成的 take，就用「字数 ÷ 实测时长」反推覆盖，误差不再累积。

### 5.2 双载体适配器

```python
class Engine(Protocol):
    def synth(self, line: Line, take_idx: int) -> Take: ...

ZeroShotEngine(profile, http_url | inproc)
LoraEngine(profile, adapter_path)      # M3
```

同一 plan 跑两个引擎，输出进同一张表——"微调有没有变好"变成同批文本的 A/B。

#### 档案 → infer 参数映射表（2.5 定版，2026-12-06 实测，出处 scripts/07、08）

引擎入口：`indextts.infer_v2_5.IndexTTS2(cfg_path, model_dir, use_bf16=True, use_qwen_emo=False)`
（venv：`<INDEX_TTS_ROOT>\.venv`，勿用工坊自己的）。实测：加载 22–57 s，
单 take ≈5.4 s / 5.1 s 音频（RTF ≈1.05），峰值显存 5.5 GiB @ 8 GB；<10 GB 显存自动进
low-VRAM 模式，文本 >40 字符时引擎自切——**喂已切分短行，避免双层切分**。

| profile 字段 | infer 参数 | 规则与实测依据 |
|---|---|---|
| 档位 `neutral`（prompt: null, alpha: 0） | **不传任何情绪参数** | `emo_audio_prompt=None` 时引擎以音色参考为情绪源、alpha 强制 1.0（infer_v2_5 L612-617）；与全零 `emo_vector` 数学等价（实测 F0 std 38.9/37.5 Hz）。平淡靠音色 prompt 选取（SOURCES §3.2 F0 std ≤ 18 Hz），G3 卡点前移到 prompt 层 |
| 情绪档（有 prompt，alpha 0.35–1.0） | `emo_audio_prompt=<档位 prompt>, emo_alpha=<alpha>` | 实测 alpha 0.35 起伏显著增大（F0 std 57.5 Hz），方向正确 |
| `overrides.speed` | `duration_factor = 1/speed` | 0.95 → 1.0526；引擎语义是时长倍数（0.5–2.0），与 speed 互为例数 |
| `synth.seed` | 适配器每次 take 前 `random/np/torch/cuda` 全部 manual_seed | infer 无 seed 参数；实测同 seed 重跑 bit 级一致（G5 原口径可验收） |
| `identity.lang` | `lang="ja"` | 跨语种中文台词走同接口，口音问题见 PROJECT 遗留问题 |
| 采样项（temperature/top_p/top_k/repetition_penalty） | **不进 profile，M1 用引擎默认**（0.8/0.8/30/10.0） | 遵循"只暴露 5 个可控项"；变更需过验收集 |
| 输出 | 22050 Hz wav，响度归一交 render 层（narration.yaml -16 LUFS） | — |

`use_qwen_emo=False`：profile 不用 `emo_text`，不加载 1.19 GB 的 QwenEmotion。

### 5.3 锚点句与漂移检测

每批开始/结束各合成同一句 anchor，记录相似度与基频；首尾差 > 0.05 标记该 run 不可信；旁白每 2 分钟插一次。

### 5.4 择优权重按语域配置

```yaml
select:
  neutral:    {weights: {spk_sim: 0.4, f0_penalty: 0.4, cer: 0.2}}
  rock_talk:  {weights: {spk_sim: 0.5, f0_bonus: 0.3, cer: 0.2}}
```

deadpan 罚 F0 方差，rock_talk 奖励起伏，写死会打架。

### 5.5 训练配方与门禁（M3）

配方不写进代码，写成数据：`config/train/2.0.yaml`、`config/train/2.5.yaml`，逐项带来源。开训前必须：

```
python scripts/05_check_recipe.py     # 退 0 才允许开训
```

它检查的是"是否仍在被实证过的区间内"，不是"是否等于某个值"：`alpha==2r`、目标模块属于该版本白名单、学习率/LoRA+ 倍数在区间内、等效 batch 2–8、`corpus.slice ⊂ 训练时长窗`、seed 已固定、2.5 必须声明与 2.0 不兼容。篡改一个采样率就会退 1。

版本隔离是硬约束：`plan.model_version` 锁定版本，take 记录 `model_ver`，**跨版本 take 不进同一排序**——2.0 与 2.5 的词表、采样率、音色表现都不同，混比没有意义。

### 5.6 旁白参数只有一份事实（`config/narration.yaml`）

切分、停顿、拼接、响度、漂移五组参数集中一处，`profile.yaml` 只引用不重写。自洽性由 `scripts/06_check_narration.py` 卡死：字数上限必须能由「语速 × 段时长」反算、`pause` 不得进指纹、拼接交叉淡化必须在 50–200 ms（**600 ms 是 DSP 分块参数，不是段落拼接**）、`profile` 与 `narration.yaml` 的段长/淡化/响度必须逐项相等。详细出处见 `docs/LONGFORM.md`。

---

## 6. CLI

```
vls init ryo
vls corpus import ./raw
vls corpus check
vls plan ep01.txt -o ep01.plan.json
vls run ep01.plan.json --takes 4 --engine zeroshot
vls score / vls pick / vls render / vls eval / vls doctor
```

约束：命令幂等；`run` 支持断点续跑；全部支持 `--dry-run`。

---

## 7. 目录

```
voice-ryo/
├── config/{default,select,corpus}.yaml
├── characters/ryo/{profile.yaml,prompts/,adapters/}
├── corpus/{raw,slices,rejected}/
├── plans/                  # 编译产物，进 git
├── store/                  # 内容寻址 takes，不进 git
├── out/ eval/
└── src/{assets,compile,engine,select,render,store,cli}.py
```

`plans/` 进版本控制，`store/` 不进——意图可审、产物可弃。

---

## 8. 反面清单

| 不做 | 原因 |
|---|---|
| 多引擎 | 依赖地狱 |
| Web UI（M1–M2） | 单人项目，CLI 更快 |
| 20 个采样参数全暴露 | 没人知道该调哪个 |
| LLM 全自动定情绪 | 误判无法局部修 |
| 一开始就微调 | 档案没调到位就是浪费 |
| 全局统一语速 | 长文本像机器念经 |

---

## 9. 里程碑映射

| 里程碑 | 范围 |
|---|---|
| M1 | `compile.py` + `engine/zeroshot` + `store.py` + `cli.py` |
| M2 | `assets.py` + `select.py` + `render.py` + 表结构全量 |
| M3 | `engine/lora` + 锚点漂移 + `eval` 对比 |

---

## 10. 开放问题

1. 日语标点 → 停顿时长是否按实测重标？（`、` 与 `。` 的停顿时长在日语里与中文不同）
2. anchor 用哪一句？（建议常态最"无聊"的一句，训练与评测都不用）
3. plan 是否需要"预期时长"字段？
4. ~~take 全留还是只留 top-2 + accepted？~~ → **已定：全留**。内容寻址后单条 take 只有几百 KB，删了就没法重算分数；`accepted` 之外的 take 只在磁盘告急时才清，且先清无分数的。
5. **新**：Einzieg 的 60 字符行上限是给中文定的。日语 60 字假名读出来约 15–20 秒，可能顶到 `max_mel_tokens: 800`；日语行上限是否该收紧到 40？（**2026-12-06 更新**：本机 2.5 权重的 `max_mel_tokens: 1815`，容量不构成约束；60 vs 72 的矛盾只剩行级管理一个理由，待定案。**又及**：M1 实测 8 GB 卡上引擎 low-VRAM 模式会对 >40 字符的行自行再切（compile 切到 59 字的行被引擎切成 40+19 两段，段间自动插 200ms 静音）——若长期在本机跑，40 不仅是韵律问题而是硬行为，倾向收紧；换大显存机器后此项失效，定案时须注明硬件前提）

