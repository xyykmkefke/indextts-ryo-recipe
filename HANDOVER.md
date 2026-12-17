# 交接文件 v2 · 山田凉单角色语音工坊（voice-ryo）

> 更新：2026-12-06 深夜（v2）。目的：任何新会话/新执行者从零接手时，读完这一份即可安全操作全部系统。
> 必读三件套：**本文件 = 现状与操作手册**；`voice-ryo\PROJECT.md` = 宗旨（§0 方法论六原则）与决策表（§11）；`voice-ryo\STATUS.md` = 逐日日志（21+ 条，所有踩坑原文）。
> 铁律：**不确定的事先读这三个文件再动手；不要凭记忆或文档假设操作。**

---

## 0. 会话启动引导（每次接手先执行）

```powershell
Set-Location '<RYO_ROOT>'
$env:INDEX_TTS_ROOT = '<INDEX_TTS_ROOT>'   # 训练/推理脚本定位引擎
$env:PYTHONIOENCODING = 'utf-8'                            # 中文输出防乱码
$env:PIP_USER = '0'                                        # venv 内 pip 必需（工具链全局有 PIP_USER=1）
$ITP = '<INDEX_TTS_ROOT>\.venv\Scripts\python.exe'   # 引擎 venv（合成/训练/score）
$GVP = '.\.venv\Scripts\python.exe'                        # 工坊 venv（ASR/pipeline）
$UVP = '.\.venv-uvr\Scripts\python.exe'                    # 分离 venv（audio-separator）
```

**健康自检（30 秒）**：
1. `gpt.pth` 大小 ≈ 4999 MB = 微调 v1 在位（3109 MB = 原版，说明被回滚过）
2. `voice-ryo\corpus\ryo_confirmed\confirmed.tsv` 存在且 36 行（50 - 14 行终审精修后为 36？→ 以实际为准，见 §5）
3. `characters\ryo\prompts\timbre_deadpan.wav` 存在（655 KB，中位组合）
4. `nvidia-smi` 无残留占用进程
5. 读 `STATUS.md` 最后 3 条，确认无在途任务

**★ 立即在途任务（接手第一件事）**：`corpus\ryo_round5\quote_review.wav`（4.1 min，67 条台词表归属新候选）**等待用户终审**。听后报不合格编号 → 从 `quote_new.tsv` 剔除 → 走 §4.4 扩池重训。

---

## 1. 项目一句话与状态快照

用 IndexTTS 2.5 做**只服务山田凉（《孤独摇滚！》）一个角色**的私人语音工具。M1/M2/M3 全部贯通：

| 里程碑 | 状态 | 结果 |
|---|---|---|
| M1 合成链 | ✅ | cli plan/synth/run/render + 内容寻址缓存 + seed 复现 + 多 take |
| M2 语料管线 | ✅ | 12 集 TV + 总集篇 → UVR(7_HP2) → 切片/QC → BD 日字对齐 → 三轮盲听 → **36 条 / 1.9 min** |
| M3 微调 | ✅ | hxyinan LoRA + 三补丁（tiktoken 分词 / bf16 / 存盘修复），**音色用户验收 ✓** |
| 语速校准 | ✅ | profile speed 0.82，实测 6.7–7.4 cps（用户调音：v1 太快 v2 太慢 → v4 定档） |
| deadpan 参考 | ✅ | 中位 F0 组合（021+032，6.7s）——v4 低沉 / v5 太亮 A/B 后定版 |
| 扩池 | 🔶 | 台词表归属路线打通，67 条新候选（4.1 min）**待终审**；合并重训脚本就绪 |

---

## 2. 目录地图

```
<RYO_ROOT>\      ← 工坊根（本文件所在；根目录本身不在 git）
├─ voice-ryo\                        ★ 项目主仓库（git）
│  ├─ src\                           M1 引擎(engine/cli/serve/store) + M2 桥(corpus) +
│  │                                 评分(score: CAMPPlus/F0/LUFS) + 渲染(render) + 编译(compile)
│  ├─ config\train\m3_finetune.yaml  M3 配置（epochs 8 / lr 5e-5 / loraplus 1.0）
│  ├─ characters\ryo\profile.yaml    档位表：speed 0.75–0.82、情绪档位（overrides 已缩放）
│  ├─ characters\ryo\prompts\        timbre_deadpan.wav(定版) + _bright.wav(亮色备选)
│  ├─ corpus\
│  │  ├─ ryo_confirmed\              确认集 wav + confirmed.tsv（列：idx/file/verdict/dur/sim/
│  │  │                               src_tag/slice/orig_dur/text/clip）
│  │  ├─ ryo_train_v0\               manifest.tsv(无表头: 确认集相对名\t文本) + review_passed.wav
│  │  │                               + train_ledger.tsv + clips\ + clips.zip
│  │  ├─ ryo_round5\                 扩池：mine_candidates.tsv(粗筛82) / quote_clips.tsv(76匹配) /
│  │  │                               quote_new.tsv(净新增67) / quote_review.wav / quote_clips_new.zip
│  │  │                               / nofit_clips.tsv(0条，见 §7 #16)
│  │  ├─ anchors\ryo\                8 条首轮声纹锚点
│  │  ├─ candidates.tsv              全量台账 2105 行（f0_med/f0_std/cluster/text_src/turn_sim）
│  │  └─ manifest.tsv                旧契约（corpus/slices 路径版；v0 用 ryo_train_v0 的）
│  ├─ train\m3\                      audio_list.tsv(绝对路径\t文本) / processed_data\audio_list\
│  │                                 / train_v25_m3.py(补丁版训练脚本) / speed_calib\
│  ├─ eval\                          m3_samples\(基线+v0/v1/v2/v4验收音) / m3_10s.txt+plan
│  ├─ out\                           render 输出（m3_10s.plan.wav 14.4s 分句换气版）
│  ├─ tools_snapshot\                ★ 工坊 tools\ 的 git 快照（25 脚本，原位置不在 git）
│  ├─ db.sqlite                      take 指纹库（键 = text+params+engine+profile_ver+seed，不含权重版本！）
│  ├─ store\<2位>\<sha>.wav          合成音频内容寻址库
│  ├─ docs\SOURCES.md DESIGN.md      规范
│  ├─ PROJECT.md STATUS.md           宗旨+决策表 / 逐日日志
│  └─ scripts\01-04*.deprecated.py   旧管线（弃用）
├─ tools\                            ★ 工坊级脚本 25 个（不在 git！快照见 voice-ryo\tools_snapshot\）
│    pipeline.py(权威入库: slice/qc/pitch/asr) subs_align.py(字幕对齐)
│    ryo_anchors/apply_verdicts/apply_clip_verdicts(裁定→确认集)
│    ryo_rank/round2/train_v0/clips_zip/dedupe_sfx/calib_speed/make_deadpan(参考/训练)
│    ryo_quote_match/quote_package/mine_subtitles/nofit_manual(台词表扩池)
│    spk_probe/spk_turn_check(声纹实验) separate/ab_check(分离质检)
├─ work\
│  ├─ uvr_in\   TV 12 集立体声母带    uvr_out\  12 集分离人声 S01E??_vocals.wav（★切片音频源）
│  ├─ slices\<stem>\               wav + segments/qc/pitch/turn/subs.csv
│  └─ asr\<slice>.jsonl            faster-whisper 转写（含 logprob/cps）
├─ 参考\ぼっち・ざ・ろっく\字幕\kitsunekko\
│  ├─ acg_bluray_ja\                ★ BD 对齐日字 12 集（权威文本源，quote 匹配用）
│  ├─ Kitauji 总集篇中日 ASS / primevideo_s01_ja\（官方日字备用）
└─ .venv\                           工坊 venv（faster-whisper）

<INDEX_TTS_ROOT>\    ★ IndexTTS 2.5 引擎（合成+训练唯一运行时）
├─ indextts\  .venv\                引擎代码 + venv（torch 2.8.0+cu128, peft 0.22, loguru）
└─ checkpoints\
   ├─ gpt.pth                       ★ 当前 = M3 v1 微调权重（4999MB fp32，已合并 LoRA）
   ├─ gpt_base_backup.pth           ★ 原版备份（3109MB fp16）——回滚用
   ├─ checkpoints\best_model.pth    微调产物源（与 gpt.pth 同内容）+ train_*.txt 训练日志
   └─ codec.pth / config.yaml / hf_cache\(w2v-bert-2.0, campplus, bigvgan)
$MKV_DIR\                           ★ 源 MKV（只读不搬；由环境变量 MKV_DIR 指定）
```

---

## 3. 三套 Python 环境（★ 绝不混用）

| venv | 用途 | 判别 |
|---|---|---|
| `index-tts\.venv`（$ITP） | 合成推理 + M3 训练 + 一切 torch/indextts + score.py | 碰 `indextts`/`torch`/训练 |
| `工坊\.venv`（$GVP） | faster-whisper ASR、pipeline.py 切片/QC/FFmpeg | 碰 `faster_whisper`/`pipeline.py` |
| `.venv-uvr`（$UVP） | audio-separator 人声分离 | 碰 `audio_separator` |

pip 陷阱：全局 `PIP_USER=1`，venv 内安装一律 `--no-user` + `$env:PIP_USER='0'`；索引源降级链 tuna→**aliyun**→官方（tuna 会 403/限速）。

---

## 4. 核心流程与命令

### 4.1 合成（日常主用法）

```powershell
Set-Location '<RYO_ROOT>\voice-ryo'
& $ITP src\cli.py synth '台词' --emotion neutral --spk 'characters\ryo\prompts\timbre_deadpan.wav' --takes 1
# 多句生产（推荐：分句+换气+响度归一）
& $ITP src\cli.py plan eval\xxx.txt -o plans\xxx.plan.json
& $ITP src\cli.py run plans\xxx.plan.json --takes 1 --spk 'characters\ryo\prompts\timbre_deadpan.wav'
& $ITP src\cli.py render plans\xxx.plan.json --auto     # → out\xxx.plan.wav
```
- 语速 = profile.yaml `identity.speed` 与档位 overrides（duration_factor = 1/speed）；**线性关系 ≈ cps ∝ speed**（v4 实测 0.82 → 6.7-7.4 cps）。
- **缓存陷阱**：db.sqlite 缓存键不含权重版本。换 gpt.pth 后重合成同句 → 换 spk 路径（复制 deadpan 为 _tmpN.wav）或改参数绕缓存。
- 已知听感：长句连读 ~8.9 cps、分句版整体 ~6.7 cps（停顿+分句放慢），用户接受。

### 4.2 语料管线（源 MKV 在 $MKV_DIR 不搬动）

```powershell
& $UVP audio-separator.exe work\uvr_in\S01E01.wav -m 7_HP2-UVR.pth --output_dir work\uvr_out --output_format WAV --single_stem Vocals
& $GVP tools\pipeline.py slice work\uvr_out\S01E01_vocals.wav   # → qc → pitch → asr 同目录依次
& $ITP tools\subs_align.py <stem> <acg日srt>                    # 字幕对齐（sub_text 权威）
Set-Location voice-ryo; & $ITP src\corpus.py --force             # 入库桥（重建 candidates.tsv + corpus/）
```

### 4.3 训练（M3，一轮约 1.2 min @ bf16）

```powershell
$env:INDEX_TTS_ROOT='<INDEX_TTS_ROOT>'
& $ITP 参考\hxyinan-lora\index-tts25-lora-finetune-master\extract_codec_v25.py --audio_list voice-ryo\train\m3\audio_list.tsv --out voice-ryo\train\m3\processed_data
& $ITP voice-ryo\train\m3\train_v25_m3.py --config voice-ryo\config\train\m3_finetune.yaml
# 训练日志（真日志在 loguru 文件，stdout 会缓冲）：
Get-Content <INDEX_TTS_ROOT>\checkpoints\checkpoints\train_*.txt -Tail 10
# 换权重（原版备份已存在，勿覆盖 gpt_base_backup.pth）
Copy-Item checkpoints\checkpoints\best_model.pth checkpoints\gpt.pth -Force
```

### 4.4 扩池一条龙（quote 终审通过后执行）

```
1. 用户终审 quote_review.wav → 不合格编号 → 从 quote_new.tsv 删除对应行 + 删 quote_clips/ 对应 wav
2. 合并：确认集 36 条 + quote_new 剩余条目 → 新 confirmed 批次
   ★ 注意：train_v0 的 ep_key 只认 e01-e12/recap 命名——quote 条目名是 q_e05_xxxx.wav，
     合并前需扩展 ryo_train_v0.py 的 ep_key 或统一改名
3. 重生成 audio_list.tsv（绝对路径 = corpus\ryo_confirmed\ + 文件名）
4. extract → train → 换 gpt.pth（§4.3）
5. 验收：同 3 句测试文本（eval\m3_test.txt）+ 用户盲听
```

---

## 5. 资产版本状态（细）

| 资产 | 版本/状态 |
|---|---|
| gpt.pth | M3 v1：lr 5e-5、无 loraplus 倍率、8 epochs；val_mel 8.04；音色用户验收 ✓；节奏一致（7-8 cps@speed1.0） |
| gpt_base_backup.pth | 原版 fp16（3109MB）；微调版是 fp32（4999MB），大小差异正常 |
| timbre_deadpan.wav | 中位组合：021 ひとりがヤジられたら(241Hz) + 032 文化祭出るかも(234Hz)；A/B 史：v4 低版(210Hz)太沙哑低沉 → v5 亮版(278-299Hz)太亮 → v6 中位定版 |
| profile.yaml | speed 0.82 基准；overrides（档位）已同步缩放 0.82/1.00/0.91/1.04 |
| 确认集 | 36 条 / 1.9 min；confirmed.tsv 有 clip 列（终审编号，保持稳定不复位） |
| 语速实测 | 分句版 6.7 cps、单段长句 8.9 cps（分句+停顿放慢），用户 OK |
| 声纹结论 | CAMPPlus 能分男角/少女声，**分不清凉与喜多/虹夏** → 声纹只作粗筛（spk_probe 实测） |
| quote 匹配 | 76/86 句命中（ratio 0.45-1.00）；**quote_new.tsv ratio < 0.6 的条目优先核对**；10 句 NOFIT 见 §7 #16 |

---

## 6. 文件格式附录

| 文件 | 格式 |
|---|---|
| ryo_train_v0/manifest.tsv | **无表头**：`确认集相对名\t文本` |
| train/m3/audio_list.tsv | **无表头**：`绝对路径\t文本`（utf8NoBOM） |
| confirmed.tsv | 表头 `idx/file/verdict/dur/sim/src_tag/slice/orig_dur/text/clip`，\t 分隔，utf-8 |
| quote_new.tsv | `ep/start/end/dur/ratio/file/quote/sub_text`（ratio<0.6 优先核对） |
| candidates.tsv | 表头含 `file/slice/start/dur/f0_med/f0_std/cluster/text_src/turn_sim/text/note` |
| work/slices/<stem>/ | segments.csv / qc.csv(verdict,codes,snr_db) / pitch.csv(f0_med,f0_std,cluster) / turn.csv(turn_sim) / subs.csv(sub_text,prev_ctx,next_ctx) |

---

## 7. 已踩坑与对策（★ 新会话最易重蹈）

| # | 坑 | 对策 |
|---|---|---|
| 1 | pip 被全局 PIP_USER=1 干扰 | `--no-user` + `$env:PIP_USER='0'` |
| 2 | PowerShell 通配符吃 `[D34F52CB]` | `-LiteralPath` / `glob.escape()` |
| 3 | PowerShell 内联 python 多行字符串引号必炸 | **一律写 .py 脚本文件执行**（本项目踩了 4 次） |
| 4 | store 缓存键不含权重版本 | 换权重后换 spk 路径绕缓存 |
| 5 | 逐轮 merge_and_unload 存盘卸载 LoRA → 训练冻结（grad=0、val loss 恒定） | 只在结束时保存一次合并权重 |
| 6 | 2.5 分词器 = tiktoken（get_tokenizer multilingual），bpe.model 是 1.x 遗产且本机不存在 | 训练文本编码走推理同款 + `<|ja|> ` 前缀 + lower |
| 7 | 训练无混合精度 | 补丁版 bf16 autocast（1.2 min/8 epochs） |
| 8 | corpus.py --force 重建使 corpus/slices 文件名移位 | 裁定/裁剪以工作切片名为唯一标识；audio_list 重新生成 |
| 9 | extract 输出目录 = --out/<清单 stem> | 实际 processed_data\audio_list\ |
| 10 | 盲听清单 idx 经 exclude 后与排序行号错位 | 裁定按 slice 名映射 |
| 11 | 字幕行 ≠ 句（语气词/短语/两角色合并） | PAD 0.15s + 边界人耳终审 |
| 12 | fp32 微调权重 4999MB > fp16 原版 3109MB | 正常，非损坏 |
| 13 | 清华源 403/限速、GitHub 直连超时 | 降级链：aliyun / ghfast.top（zip 用 master 分支） |
| 14 | stdout 缓冲导致后台日志为空 | 真日志在 loguru 文件（checkpoints\checkpoints\train_*.txt） |
| 15 | tools\ 不在 git | 已快照到 voice-ryo\tools_snapshot\；**tools\ 有改动后重新快照** |
| 16 | 台词站是改写非原文 → 逐字 grep 字幕 0/9 命中（NOFIT 实验） | 匹配必须走 difflib 模糊滑窗；或人工听原片对位 |
| 17 | `gpt.pth` 是推理格式（带 `inference_model.*` 前缀），train 的 `strict=True` 加载报 unexpected keys | 训练起点用原始格式 `gpt_base_backup.pth`；v1 推理权重备份在 `gpt_v1_backup.pth` |
| 18 | 扩池 quote 文本（半条字幕）≠ 音频、且 UVR 分离音质沙哑/卡痰 → 微调后生成崩坏 / 音色毁 | **先 ASR 对齐清洗（CER≤0.3）+ 审音质（高频/SNR/ab_check），音质不达标则不重训**；详见 `docs/KNOWLEDGE.md` 附录 C |

---

## 8. 待办（按优先级）

1. **★ quote_review.wav 终审（用户，4.1 min）** → 报不合格编号
2. **扩池重训**（§4.4，全程 <10 min）→ v2 权重 A/B（重音/语气/换气预期改善）
3. 扩池二期：10 句 NOFIT 的模糊对位（§7 #16 方法）或换其他台词源
4. 情绪档位参考制作（multi_spk 归档里挑，profile 档位表留位）
5. roformer 重分离升级（沙哑感需再降时）
6. 旧规范项：ja 行长 60 vs 72 未定；SOURCES §3.2 F0 std 18Hz 标注合成口径

## 9. 回滚措施

| 场景 | 措施 |
|---|---|
| 微调权重问题 | `Copy-Item checkpoints\gpt_base_backup.pth checkpoints\gpt.pth -Force` |
| 语速 | profile speed 线性可调 |
| 音色太亮/太低 | deadpan 换组合重拼（make_deadpan --skip/--require） |
| 语料库损坏 | corpus.py --force 全量重建（源在 work/ + ryo_confirmed/ 永不丢） |
| 引擎损坏 | 重装 IndexTTS 2.5 同版本 + gpt_base_backup.pth 恢复 |

## 10. 行为约定（新会话执行者）

- 长后台任务**每 1 分钟检查进度**，发现问题当场处置（用户明确要求）。
- 交付物必须实际 `deliver_file`，只给路径不算交付。
- 提交信息 `feat(M1)/docs(M2)...` 中文主题；每完成可验证单元即写 STATUS.md。
- **P4 原则**：机器只排序/筛选/合成，采用永远由用户耳朵决定。
- §0 方法论六原则（PROJECT.md）是处理一切新瓶颈的检查单。
