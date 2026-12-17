# 本地处理站（Windows / RTX 4060）

MKV 留在本地，全部处理在本机完成；云主机不再参与。

## 已装好的东西

| 组件 | 版本 | 位置 |
|---|---|---|
| ffmpeg / ffprobe | 9.1 essentials | `$FFMPEG_DIR`（安装目录，已写入用户 PATH；脚本读 `FFMPEG`/`FFMPEG_DIR`） |
| Python venv | 3.11.4 | `角色语音工坊\.venv` |
| faster-whisper | 1.2.1（CTranslate2 4.9.2） | venv 内 |
| CUDA 运行库 | cublas 12.9 / cudnn 9.29 | venv 内 `nvidia\*\bin`，脚本启动时自动加 DLL 目录 |
| whisper 模型 | small 460 MB / medium 1.46 GB | `$WHISPER_DIR`、`$WHISPER_DIR\medium` |

GPU 识别正常：`ctranslate2 cuda devices: 1`，RTX 4060 Laptop 8 GB。

IndexTTS 2.5 用的是另一个 venv（`<INDEX_TTS_ROOT>\.venv`，torch 2.8.0+cu128），
不要混用；本流水线只做切片、质检、转写，不加载 TTS。

## 怎么用

```powershell
$b = "<RYO_ROOT>"
$py = "$b\.venv\Scripts\python.exe"

# 一条龙（inbox 里所有 MKV）
& $py "$b\tools\pipeline.py" run

# 只跑一集
& $py "$b\tools\pipeline.py" run "path\to\video.mkv" --model medium

# 源目录直读（不搬进 inbox；源可留在其他盘）
& $py "$b\tools\pipeline.py" probe "$env:MKV_DIR"

# 单步
& $py "$b\tools\pipeline.py" probe | extract | subs | slice | qc | pitch | asr
```

产物：

```
参考\ぼっち・ざ・ろっく\{probe,audio,subs}\
work\slices\<stem>\{*.wav, segments.csv, qc.csv, pitch.csv}
work\asr\<clip>.jsonl
manifest.csv
```

## 实测记录（本机）

- 5.1 合成样本（六声道各不同频率）：探针判 `READY_5.1`，抽出后**主导 500 Hz、峰值 −7.96 dBFS**，其余声道不可闻
- 同上切片：30 秒切出 4 段，3.08–6.58 s，与云主机结果一致
- 真实语音（8.8 s 日文女声）：切片 3 段全部 QC PASS；F0 聚类 224 / 270 Hz
- GPU 转写：small 加载 6.1 s；medium 加载 6.4–7.9 s
- **medium 对比（同一段 8.8 s 日文）**：GPU 1.69 s / CER 7.7%；云主机 CPU 8.0 s / CER 7.7%，即**同精度下快 4.7 倍**
- **initial_prompt 的作用**：同一模型裸跑 CER 15.4%（把「山田リョウ」写成「山田良」），加角色词典后降到 7.7%

## 已知问题

- **HF 直连被墙**：模型下载必须设 `HF_ENDPOINT=https://hf-mirror.com`，脚本里已默认设置
- **ffmpeg 9.1 较新**：`astats` 输出格式与 4.x 略有差异，脚本按 `] ` 前缀切分已兼容
- medium 已落盘在 `$WHISPER_DIR\medium`（或 `WHISPER_MODEL` 指向的目录），`pipeline.py` 会自动优先用这个本地目录，不去联网
- 纯音合成样本会被 QC 判 `SILENT/LOWSNR`（没有动态对比），这是预期，不是 bug
