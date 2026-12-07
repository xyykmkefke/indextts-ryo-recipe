# -*- coding: utf-8 -*-
"""ryo_quote_match_roformer.py · 在 roformer 重分离的人声源上，用台词表(86句=凉)↔官方字幕
精确截取凉台词切片（替代旧 UVR-HP2 源，音质更好）。

与 ryo_quote_match.py 唯一区别：VOC 源 = work/roformer_out（roformer 人声），OUT=corpus/ryo_roformer。
产物：corpus/ryo_roformer/quote_clips.tsv + quote_clips/<q_eXX_XXXX.wav>。
前置：先跑 tools/separate_roformer.py 生成 work/roformer_out/S01Exx_vocals.wav。

用法：.venv-uvr\\Scripts\\python.exe tools\\ryo_quote_match_roformer.py
"""
from __future__ import annotations

import csv
import difflib
import re
import sys
from pathlib import Path

import soundfile as sf
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
SRT = ROOT / "参考" / "ぼっち・ざ・ろっく" / "字幕" / "kitsunekko" / "acg_bluray_ja"
VOC = ROOT / "work" / "roformer_out"          # ★ roformer 人声源（原为 uvr_out）
OUT = RYO / "corpus" / "ryo_roformer"

# 台词表（animemanga33 按 1-12 话整理的凉台词），与 ryo_quote_match.py 保持一致
QUOTES = {
    1: ["うれしくないし♡", "大丈夫。ひとりが野次られたら私がベースでポムッってするから",
        "ロックだから"],
    2: ["待って！　もうちょっと見てたい",
        "フロントマンまでしたら、私のワンマンになってバンドを潰してしまう"],
    3: ["スタジオ代もノルマも４分割"],
    4: ["昔ながらの店が、どんどん消えていく",
        "バンドマンのお手本たる存在こと、私の表情をマネしてみて",
        "有識者が言っていた", "オープニングでジャンプするアニメは神アニメと",
        "つまりアー写でジャンプすれば、神バンドになるのでは？",
        "言ったっけ？　私、昔は別のバンドにいたんだ",
        "そのバンドの、青臭いけど真っ直ぐな歌詞が好きだったんだ",
        "でも売れるために必死になって、どんどん歌詞を売れ線にして",
        "それが嫌になったから辞めたんだ",
        "個性捨てたら死んでるの一緒だよ",
        "だから、いろいろ考えてつまんない歌詞書かないでいいから",
        "ぼっちの好きなように書いてよ",
        "でもそれ、リア充っ子に歌わせたら面白くない？",
        "バラバラな個性が集まって、１つの音楽になって",
        "それが結束バンドの色になるんだから",
        "確かに暗いね", "でもぼっちらしい",
        "少ないかもしれないけど、誰かに深く刺さるんじゃないかな"],
    5: ["飲酒・喫煙・女遊び", "そして髪型をきのこヘア", "それがバンドマン",
        "虹夏には目が半分隠れてうざったい感じの、斜め前髪枠が空いてるから",
        "大丈夫。下北沢のヴィレヴァン前でギター背負ってけだるそうにしとけば",
        "多分誰か寄ってくるから",
        "でも成長って目に見えないし、判断基準ぼんやりしてるし"],
    6: ["気持ち分かる", "私も何度圧をかけられたことか", "ぼっち、面白いのに"],
    8: ["ここはライブの様子を配信して、初めから無観客ライブだったということに",
        "私、よくライブ行ってました", "観客に酒吹きかけたり",
        "泥酔しながらのライブ最高です！", "なんか弱ってるの新鮮で面白い"],
    9: ["それ、いつも通りのぼっち", "学校でぼっちなのが不思議", "こんなに面白いのに",
        "アイスは無限に食べれる", "鳥にまでナメられてる"],
    10: ["私もある", "マイナーな曲弾いて会場お通夜にしてやった",
         "とはいえ、ぼっちの迷う気持ちも分かる",
         "下手したら…というか絶対ここより多い人数の前で演奏するわけだし",
         "だからそんなに焦って決めることでもないよ",
         "正直、お通夜状態だったライブ、たまに夢に見る", "音を聴け、音を",
         "ホント？　じゃあ明日、アルバム全部持ってくる",
         "初心者は２枚目から聴くのがベスト", "もう絶対、人にお金借りません",
         "セトリなら決めてある", "文化祭出るかもって言われてから、ずっと考えてた",
         "２曲目にはぼっちのギターソロ入れる", "ぼっちの見せ場",
         "郁代とぼっち、２人の文化祭でしょ", "スベっても４人いるし、痛みは四等分"],
    11: ["おお～郁代みたいなのがウジャウジャいる", "ぼっち、もてなせ",
         "どこ？　メイド服ぼっちちゃんは？", "ナチュラルに鬼畜だな",
         "本当にナメクジのいそうな場所にいた", "違う", "あれは立ったまま気絶してるだけ",
         "ふむふむ", "ビジュアル方面で売り出すのもありか",
         "ぼっちはダイヤの原石だったのか～", "MVはぼっちを水着にしよう",
         "今のバンドは動画サイトの再生数こそ正義", "再生数稼ぎには多少の犠牲も必要",
         "面白いバンドのMCなんかない", "ファンが空気読んで、愛想笑いしてくれてるだけ",
         "人気が出れば、そのうちクソMCでも大爆笑になる", "安心して",
         "このバンドドラムだけ異常にうるさいな", "暑苦しい"],
    12: ["お前は、伝説のロックスターだ！", "このベースって試奏できたりしますか？",
         "別に。ちょっと気になるから軽く弾きたいだけ", "スラップしていいですか？",
         "適当に弾いた…だけだけど", "凄い、いいベース", "ギターは何本あっても困らない"],
}
STRIP = re.compile(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~♪♡“”\"'&\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def norm(s: str) -> str:
    return STRIP.sub("", s).lower()


def parse_srt(p: Path):
    out = []
    for block in open(p, encoding="utf-8-sig").read().replace("\r", "").split("\n\n"):
        m = re.match(r"(\d+)\n(\d\d:\d\d:\d\d[,.]\d\d\d) --> (\d\d:\d\d:\d\d[,.]\d\d\d)\n(.+)",
                     block.strip())
        if m:
            def t(s):
                h, mm, rest = s.replace(",", ".").split(":")
                return int(h) * 3600 + int(mm) * 60 + float(rest)
            txt = m.group(4).replace("\n", " ").strip()
            if txt:
                out.append((t(m.group(2)), t(m.group(3)), txt))
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(exist_ok=True)
    clips_dir = OUT / "quote_clips"
    clips_dir.mkdir(exist_ok=True)
    rows, n_match = [], 0
    for ep, quotes in QUOTES.items():
        voc = VOC / f"S01E{ep:02d}_vocals.wav"
        if not voc.exists():
            print(f"[skip] e{ep:02d} 缺少 roformer 源 {voc.name}")
            continue
        subs = parse_srt(SRT / f"Bocchi the Rock S01E{ep:02d}-[1080p][BDRIP][x265.FLAC].ja[cc].srt")
        nsub = len(subs)
        y, sr = sf.read(voc, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        for q in quotes:
            qn = norm(q)
            best = None
            for w in range(1, 7):
                for i in range(0, nsub - w + 1):
                    join = norm("".join(x[2] for x in subs[i:i + w]))
                    if not join:
                        continue
                    ratio = difflib.SequenceMatcher(None, qn, join).ratio()
                    if best is None or ratio > best[0]:
                        best = (ratio, i, w)
            ratio, i, w = best
            if ratio < 0.45:
                continue
            a = subs[i][0] - 0.2
            b = subs[i + w - 1][1] + 0.3
            cut = y[int(a * sr):int(b * sr)]
            if len(cut) < sr * 1.0:
                continue
            n_match += 1
            text = " | ".join(x[2] for x in subs[i:i + w])
            fn = f"q_e{ep:02d}_{int(a):04d}.wav"
            sf.write(clips_dir / fn, cut, sr)
            rows.append({"ep": f"e{ep:02d}", "start": round(a, 2), "end": round(b, 2),
                         "dur": round(len(cut) / sr, 2), "ratio": round(ratio, 3),
                         "file": fn, "quote": q, "sub_text": text})
    if rows:
        with open(OUT / "quote_clips.tsv", "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
            wr.writeheader(); wr.writerows(rows)
    total = sum(r["dur"] for r in rows)
    print(f"roformer 源匹配 {n_match}/{sum(len(v) for v in QUOTES.values())}，合计 {total/60:.1f} min -> {clips_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())