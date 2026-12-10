# -*- coding: utf-8 -*-
"""render 选行回归测试：plan 有 line_id 时按 line_id 取 take；旧 plan 回退 text+register。

不依赖 ffmpeg / torch / soundfile / 真实音频：
  - 临时 sqlite 复用 store._SCHEMA，渲染时把 store.DB 指向临时库；
  - soundfile 以最小的内存模块替换，_load_mono 与响度测量直接 mock。
"""
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import render as R  # noqa: E402
import store as S  # noqa: E402

TEXT = "今日はいい天気だね。"
REGISTER = "neutral"


class _FakeSoundFile(types.ModuleType):
    def read(self, path, **kwargs):
        import numpy as np

        return np.zeros(100, dtype=np.float32), 22050

    def write(self, path, data, samplerate, subtype=None):
        Path(path).write_bytes(b"RIFF-fake")

    def info(self, path):
        return types.SimpleNamespace(frames=22050, samplerate=22050)


class RenderLineIdTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._tmp.name)
        self._conns = []
        self.db = self.tmp / "db.sqlite"
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row
        conn.executescript(S._SCHEMA)
        # 同一 text+register，不同 spk/speed => 两条 line（模拟同句在不同参数下重复合成）
        self.line_a = self._add_line(conn, spk="spk_a", speed=0.82)
        self.sha_a = "a1" * 32
        self._add_take(conn, self.line_a, self.sha_a)
        self.line_b = self._add_line(conn, spk="spk_b", speed=1.00)
        self.sha_b = "b2" * 32
        self._add_take(conn, self.line_b, self.sha_b)
        conn.commit()
        conn.close()

    def tearDown(self):
        for conn in self._conns:
            conn.close()
        self._tmp.cleanup()

    def _add_line(self, conn, *, spk, speed):
        cur = conn.execute(
            "INSERT INTO lines(text, register, lang, params_json, created_at)"
            " VALUES(?,?,?,?,?)",
            (TEXT, REGISTER, "ja",
             json.dumps({"spk": spk, "speed": speed}, sort_keys=True),
             "2026-12-10 00:00:00"))
        return int(cur.lastrowid)

    def _add_take(self, conn, line_id, sha):
        conn.execute(
            "INSERT INTO takes(line_id, sha256, path, engine, model_ver, profile_ver,"
            " seed, take_idx, dur_sec, gen_sec, created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (line_id, sha, str(self.tmp / f"{sha}.wav"), "zeroshot-inproc", "2.5",
             "profilev", 42, 0, 1.0, 0.1, "2026-12-10 00:00:00"))
        take_id = conn.execute(
            "SELECT id FROM takes WHERE sha256=?", (sha,)).fetchone()[0]
        conn.execute(
            "INSERT INTO accepts(line_id, take_id, accepted_by, accepted_at, note)"
            " VALUES(?,?,?,?,?)",
            (line_id, take_id, "test", "2026-12-10 00:00:00", ""))

    def _render(self, extra: dict) -> dict:
        import numpy as np

        line = {"idx": 1, "text": TEXT, "register": REGISTER, "pause_after_ms": 0}
        line.update(extra)
        plan = {"lang": "ja", "max_chars": 72, "issues": [], "lines": [line]}
        plan_path = self.tmp / "plan.json"
        plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        out_wav = self.tmp / "out.wav"
        fake_sf = _FakeSoundFile("soundfile")
        real_connect = S.connect

        def _tracked_connect():
            conn = real_connect()
            self._conns.append(conn)
            return conn

        with mock.patch.object(S, "DB", self.db), \
                mock.patch.object(S, "connect", _tracked_connect), \
                mock.patch.dict(sys.modules, {"soundfile": fake_sf}), \
                mock.patch.object(R, "_load_mono",
                                  return_value=np.zeros(22050, dtype=np.float32)), \
                mock.patch.object(R.SC, "measure_lufs", return_value=(None, None)), \
                mock.patch.object(R.shutil, "which", return_value=None):
            R.render_plan(plan_path, out_wav, auto=False)
        return json.loads(
            out_wav.with_suffix(".report.json").read_text(encoding="utf-8"))

    def test_line_id_selects_correct_take(self):
        """plan 带 line_id 时，必须取该 line 的 take（而非同文本最新 line）。"""
        report = self._render({"line_id": self.line_a})
        self.assertEqual(report["lines"][0]["take"], self.sha_a[:12])

    def test_legacy_plan_without_line_id_falls_back(self):
        """旧 plan 无 line_id：回退原有 text+register 查询，仍能选出 take。"""
        report = self._render({})
        self.assertEqual(report["lines"][0]["take"], self.sha_b[:12])

    def test_do_synthesize_backfills_line_id(self):
        """run 合成落库后，plan 行应被回填精确 line_id。"""
        import cli as C

        class _FakeEngine:
            name = "fake-engine"

            def synth(self, *, text, lang, out_path, spk_prompt, seed, params):
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_bytes(b"RIFF-fake")
                return 0.01

        items = [{"text": TEXT, "register": REGISTER}]
        prof = {"emotion_pool": {REGISTER: {}}, "identity": {"speed": 1.0}}
        real_connect = S.connect

        def _tracked_connect():
            conn = real_connect()
            self._conns.append(conn)
            return conn

        with mock.patch.object(S, "DB", self.db), \
                mock.patch.object(S, "connect", _tracked_connect), \
                mock.patch.object(S, "take_path",
                                  lambda sha: self.tmp / f"{sha}.wav"):
            C.do_synthesize(items, lang="ja", takes=1, seed_base=42,
                            spk=self.tmp / "spk.wav", prof=prof, profile_ver="v",
                            eng=_FakeEngine(), plan_id="test")
        conn = sqlite3.connect(self.db)
        try:
            newest = conn.execute(
                "SELECT MAX(id) FROM lines WHERE text=? AND register=?",
                (TEXT, REGISTER)).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(items[0].get("line_id"), newest)


if __name__ == "__main__":
    unittest.main()