import os, glob, time, re, unicodedata
base = r"<RYO_ROOT>\.venv"
for d in glob.glob(os.path.join(base, "Lib", "site-packages", "nvidia", "*", "bin")):
    os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel
t = time.time()
m = WhisperModel(os.environ.get("WHISPER_MODEL", "medium"), device="cuda", compute_type="float16")
print(f"load {time.time()-t:.1f}s")

prompt = ("以下是アニメ「ぼっち・ざ・ろっく！」の台詞です。登場人物は後藤ひとり、伊地知虹夏、"
          "山田リョウ、喜多郁代。バンド名は結束バンド。場所は下北沢。山田リョウは淡々と低い声で話します。")
wav = r"<RYO_ROOT>\work\testaudio\ja_test.wav"
for use_prompt in (False, True):
    t = time.time()
    segs, info = m.transcribe(wav, language="ja", vad_filter=True, beam_size=5,
                              condition_on_previous_text=False,
                              initial_prompt=prompt if use_prompt else None)
    txt = "".join(s.text.strip() for s in segs)
    el = time.time() - t
    ref = "あたし、山田リョウ。お金がないから、今日はもう帰る。別に、ギターは弾かないわけじゃないけど。"
    def norm(s):
        s = unicodedata.normalize("NFKC", s)
        return re.sub(r"[\s、。,.!?！？「」・…ー]", "", s)
    r_, h_ = norm(ref), norm(txt)
    d = [[0]*(len(h_)+1) for _ in range(len(r_)+1)]
    for i in range(len(r_)+1): d[i][0] = i
    for j in range(len(h_)+1): d[0][j] = j
    for i in range(1, len(r_)+1):
        for j in range(1, len(h_)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1] + (r_[i-1] != h_[j-1]))
    cer = d[len(r_)][len(h_)] / len(r_)
    print(f"prompt={use_prompt} {el:.2f}s CER={cer*100:.1f}%")
    print("  ", txt)
