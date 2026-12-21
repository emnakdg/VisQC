"""Muayene kayıtlarını SQLite veritabanında tutar (parça başına tek satır)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .decision import PartResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id              TEXT PRIMARY KEY,   -- muayene kimliği, ör. P20261208-0001
    ts              TEXT NOT NULL,      -- ISO zaman damgası
    verdict         TEXT NOT NULL CHECK (verdict IN ('OK', 'NOK')),
    n_frames        INTEGER NOT NULL,
    n_defect_frames INTEGER NOT NULL,
    max_conf        REAL NOT NULL,
    defects_json    TEXT NOT NULL,      -- {"scratches": 0.81, ...}
    defect_classes  TEXT NOT NULL,      -- "scratches,patches" (filtreleme için)
    image_path      TEXT,
    source          TEXT,               -- kamera / dosya
    lighting        TEXT,               -- aydınlatma koşulu etiketi
    model           TEXT,
    latency_ms      REAL,               -- parça başına ortalama çıkarım süresi
    note            TEXT
);
CREATE INDEX IF NOT EXISTS idx_inspections_ts ON inspections (ts);
"""


class InspectionStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute("PRAGMA journal_mode=WAL")  # panel okurken uygulama yazabilsin
            con.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        """Bağlantıyı açar; blok sonunda işlemi onaylar (hata olursa geri alır) ve kapatır."""
        con = sqlite3.connect(self.db_path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            with con:
                yield con
        finally:
            con.close()

    def add(
        self,
        result: PartResult,
        *,
        image_path: str | None = None,
        source: str | None = None,
        lighting: str | None = None,
        model: str | None = None,
        latency_ms: float | None = None,
        note: str | None = None,
        ts: datetime | None = None,
    ) -> str:
        """Bir parçanın sonucunu kaydeder ve muayene kimliğini döndürür."""
        ts = ts or datetime.now()
        prefix = f"P{ts:%Y%m%d}-"
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")  # aynı anda iki yazıcı aynı kimliği alamasın
            row = con.execute(
                "SELECT id FROM inspections WHERE id LIKE ? ORDER BY id DESC LIMIT 1",
                (prefix + "%",),
            ).fetchone()
            seq = int(row["id"].rsplit("-", 1)[1]) + 1 if row else 1
            insp_id = f"{prefix}{seq:04d}"
            con.execute(
                "INSERT INTO inspections VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    insp_id,
                    ts.isoformat(timespec="seconds"),
                    result.verdict,
                    result.n_frames,
                    result.n_defect_frames,
                    result.max_conf,
                    json.dumps(result.defects, ensure_ascii=False),
                    ",".join(result.defects),
                    image_path,
                    source,
                    lighting,
                    model,
                    latency_ms,
                    note,
                ),
            )
        return insp_id

    def set_image_path(self, insp_id: str, image_path: str) -> None:
        with self._connect() as con:
            con.execute("UPDATE inspections SET image_path=? WHERE id=?", (image_path, insp_id))

    def count(self) -> int:
        with self._connect() as con:
            return con.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]

    def all(self) -> list[dict]:
        with self._connect() as con:
            rows = con.execute("SELECT * FROM inspections ORDER BY ts, id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["defects"] = json.loads(d.pop("defects_json"))
            out.append(d)
        return out
