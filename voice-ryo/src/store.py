# -*- coding: utf-8 -*-
"""voice-ryo 内容寻址存储（M1 骨架）。

DESIGN §4.2 / P5：
  - take 以 sha256(text + synth_params + engine + profile_ver + seed) 命名
  - 音频落 store/<前两位>/<hash>.wav，不进 git；SQLite 只做索引
  - 幂等：hash 命中且文件存在则跳过合成（缓存复用，分数可随时重算）

表结构（M1 子集，scores/accepts/runs 等 M2 补）：
  lines(id, text, register, lang, params_json, created_at)
  takes(id, line_id, sha256 UNIQUE, path, engine, model_ver, profile_ver,
        seed, take_idx, dur_sec, gen_sec, created_at)
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "store"
DB = ROOT / "db.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS lines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    register TEXT NOT NULL,
    lang TEXT NOT NULL,
    params_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS takes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    line_id INTEGER NOT NULL REFERENCES lines(id),
    sha256 TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL,
    engine TEXT NOT NULL,
    model_ver TEXT NOT NULL,
    profile_ver TEXT NOT NULL,
    seed INTEGER NOT NULL,
    take_idx INTEGER NOT NULL,
    dur_sec REAL,
    gen_sec REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scores (
    take_id INTEGER NOT NULL UNIQUE REFERENCES takes(id),
    cer REAL, spk_sim REAL, f0_std REAL, f0_mean REAL, lufs REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS accepts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    line_id INTEGER NOT NULL REFERENCES lines(id),
    take_id INTEGER NOT NULL REFERENCES takes(id),
    accepted_by TEXT NOT NULL,
    accepted_at TEXT NOT NULL,
    note TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    engine TEXT NOT NULL,
    ok INTEGER,
    cost_sec REAL,
    n_lines INTEGER,
    n_new INTEGER,
    n_hit INTEGER
);
"""


def connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def take_path(sha: str) -> Path:
    return STORE / sha[:2] / f"{sha}.wav"


def get_line(conn: sqlite3.Connection, text: str, register: str, lang: str,
             params_json: str) -> int:
    row = conn.execute(
        "SELECT id FROM lines WHERE text=? AND register=? AND lang=? AND params_json=?",
        (text, register, lang, params_json)).fetchone()
    if row:
        return int(row["id"])
    cur = conn.execute(
        "INSERT INTO lines(text, register, lang, params_json, created_at) VALUES(?,?,?,?,?)",
        (text, register, lang, params_json, time.strftime("%Y-%m-%d %H:%M:%S")))
    return int(cur.lastrowid)


def find_take(conn: sqlite3.Connection, sha: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM takes WHERE sha256=?", (sha,)).fetchone()


def record_take(conn: sqlite3.Connection, *, line_id: int, sha: str, path: str,
                engine: str, model_ver: str, profile_ver: str, seed: int,
                take_idx: int, dur_sec: float | None, gen_sec: float | None) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO takes(line_id, sha256, path, engine, model_ver,"
        " profile_ver, seed, take_idx, dur_sec, gen_sec, created_at)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (line_id, sha, path, engine, model_ver, profile_ver, seed, take_idx,
         dur_sec, gen_sec, time.strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()


def wav_duration(path: Path) -> float | None:
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return round(float(info.frames) / float(info.samplerate), 2)
    except Exception:  # noqa: BLE001
        return None


# ---------------- runs / accepts / scores（M1 骨架，打分填充属 M2） ----------------

def start_run(conn: sqlite3.Connection, plan_id: str, engine: str) -> int:
    cur = conn.execute(
        "INSERT INTO runs(plan_id, started_at, engine) VALUES(?,?,?)",
        (plan_id, time.strftime("%Y-%m-%d %H:%M:%S"), engine))
    conn.commit()
    return int(cur.lastrowid)


def finish_run(conn: sqlite3.Connection, run_id: int, *, ok: bool,
               cost_sec: float, n_lines: int, n_new: int, n_hit: int) -> None:
    conn.execute(
        "UPDATE runs SET finished_at=?, ok=?, cost_sec=?, n_lines=?, n_new=?, n_hit=?"
        " WHERE id=?",
        (time.strftime("%Y-%m-%d %H:%M:%S"), int(ok), round(cost_sec, 1),
         n_lines, n_new, n_hit, run_id))
    conn.commit()


def find_take_by_prefix(conn: sqlite3.Connection, sha_prefix: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM takes WHERE sha256 LIKE ?",
                       (sha_prefix + "%",)).fetchone()
    if row is None:
        raise SystemExit(f"[FAIL] 找不到 take {sha_prefix!r}")
    return row


def record_accept(conn: sqlite3.Connection, *, take_row: sqlite3.Row,
                  accepted_by: str, note: str) -> None:
    conn.execute(
        "INSERT INTO accepts(line_id, take_id, accepted_by, accepted_at, note)"
        " VALUES(?,?,?,?,?)",
        (int(take_row["line_id"]), int(take_row["id"]), accepted_by,
         time.strftime("%Y-%m-%d %H:%M:%S"), note))
    conn.commit()


def latest_accepts(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT a.id, l.text, t.sha256, t.take_idx, a.accepted_at, a.note"
        " FROM accepts a JOIN takes t ON t.id=a.take_id JOIN lines l ON l.id=a.line_id"
        " ORDER BY a.id DESC LIMIT ?", (limit,)).fetchall()
