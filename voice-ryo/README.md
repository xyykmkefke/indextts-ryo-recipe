# voice-ryo

## 用途

用 IndexTTS 给**单个角色（山田凉）**做稳定、可复现的语音产出：输入带标签的台词，输出可直接用于视频/播客旁白的音频。不做多角色、不做多引擎、不做 Web UI。

## 状态

规划中（M0 已立项，M1 未开工）。详见 [STATUS.md](STATUS.md)。

## 依赖与运行环境

| 项 | 要求 |
|---|---|
| Python | 3.10+（本机 3.13） |
| 依赖 | `pyyaml`；切片/抽取需要 `ffmpeg`+`ffprobe`；转写可选 `faster-whisper` |
| GPU | 跑 IndexTTS 推理需 NVIDIA ≥16 GB 显存（本项目不做训练，M3 才考虑 LoRA） |
| 系统 | Windows / Linux 均可，脚本为跨平台 Python |

本机当前未安装 `ffmpeg`，语料脚本需先装并加入 PATH。

## 运行方式

```powershell
# 1. 抽对白音轨（5.1 自动取中置声道）
python scripts/01_extract_audio.py ep01.mkv --out corpus/raw

# 2. 按静音切句（3–10 秒）
python scripts/02_slice.py corpus/raw/ep01_dialog.wav --out corpus/slices --char ryo --ep ep01

# 3. 质检（不合格移到 corpus/rejected/）
python scripts/03_qc.py corpus/slices --apply

# 4. 转写：优先用字幕对齐
python scripts/04_transcribe.py corpus/slices --ass ep01.ass --lang ja

# 5. 训练配方校验（M3 开训前的门禁，篡改数值会退 1）
python scripts/05_check_recipe.py

# 6. 旁白参数自洽校验（字数上限/停顿/拼接/响度，冲突即退 1）
python scripts/06_check_narration.py
```

脚本全部读 `config/corpus.yaml`，阈值改配置不改代码。

## 目录

```
PROJECT.md          立项书（目标 G1–G7、范围、里程碑、风险）
STATUS.md           项目状态
docs/DESIGN.md      设计稿（分层、数据模型、关键机制）
docs/ABSORB.md      经验吸收（同赛道项目读到的真实参数、落点、不采纳项）
docs/LONGFORM.md    旁白长文本规范（切分四步、停顿、拼接、响度，全部带出处）
docs/SOURCES.md     素材采集规范（选什么片段、质检清单）
characters/ryo/     角色档案与参考音频
config/             参数与阈值（train/ 下是 LoRA 配方，narration.yaml 是旁白口径）
scripts/            语料管线 + 配方门禁
corpus/             素材（raw / slices / rejected，不入库）
out/ eval/ plans/ store/   运行时产物
```

## 参考来源

本主题 `参考/` 下：

- `../参考/先行项目调研-2026-12-05.md` — 15 个 IndexTTS 相关仓库的横评，说明借鉴点（LoRA 微调、行级参数、Best-of-N、内容寻址）与许可证风险。
- `docs/ABSORB.md` — 2026-12-05 拉 5 个仓库源码逐行核对后的吸收结论：可复现的训练配方、数据规模实证、被推翻的四个假设。

本仓库**不引入任何第三方仓库源码**；核对参数时下载过源码包，只取数值与结构写入 `config/`，代码未进入本仓库，也不作为依赖。

## 日期

创建 2026-12-05，最后更新 2026-12-05。
