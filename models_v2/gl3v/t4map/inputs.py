"""Р11-MAP, гейт G1: входы листа (пути и sha256, первые 16 знаков, из задания `docs/zadaniya/2026-12-01_gl3v_k11_map.md`, разд. «Входы»).

Только чтение. Запрещённые данные (≥ 2026-03-02, `data/fwd*`, `test_locked/`, `.env`) в список не входят и не читаются.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from ..common.data import ROOT

LOCK = pd.Timestamp("2026-03-02")
DEV_END = pd.Timestamp("2021-12-31")
G = "data/regen/gl3v"
T4 = "docs/otchety/gl3v/T4"

INPUTS = {
    "docs/otchety/gl3v/FIX/arhiv/FIX_h5_ac7437be.json": "8fcb7adedf57e223",    # манифест R12 из архива (был: живой FIX_h5.json с тем же sha до R13)
    "docs/otchety/gl3v/FIX/arhiv/FIX_h22_ac7437be.json": "e1a39fa1f78a1a4d",
    f"{G}/T4/T4C9H5.F.full_h5.parquet": "f62377f3d9fa550e",
    f"{G}/T4/T4C9H22.F.full_h22.parquet": "02d5d0d6d0682428",
    f"{G}/T1/T1c10.E1.KL1.dev.h5.parquet": "b727e84a33b3d942",
    f"{G}/T1/T1c10.E1.KL1.full.h5.parquet": "afaa2f2bd60f0dcc",
    f"{G}/U/T2S2/D1_h5_s42.parquet": "6827a4ac49770794",
    f"{G}/U/T2S2/D1_h5_s43.parquet": "172c7a5968dfb7ac",
    f"{G}/U/T2S2/D1_h5_s44.parquet": "f4629cc546ad827e",
    f"{G}/T3/T3S2.R2.h5.s42.parquet": "b006d06170ef7af2",
    f"{G}/T3/T3S2.R2.h5.s43.parquet": "cd748d8cf0769fea",
    f"{G}/T3/T3S2.R2.h5.s44.parquet": "53baaece1b88663b",
    f"{G}/T3/T3S2.R2.full.h5.s42.parquet": "2f12adce830fd5a0",
    f"{G}/T3/T3S2.R2.full.h5.s43.parquet": "3293bc2ac482b8c6",
    f"{G}/T3/T3S2.R2.full.h5.s44.parquet": "c032cf7d0c5cbd74",
    f"{G}/KAL/KAL.HARC.KL1.dev.h5.parquet": "0d506428ed1443a5",
    f"{G}/KAL/KAL.HARC.KL1.full.h5.parquet": "095667fc930eb564",
    f"{G}/UPR8/UPR8.HJ22.N1_dev.parquet": "8d6dd0052642469a",
    f"{G}/UPR8/UPR8.HJ22.N1_full.parquet": "ebf2563f7dce21ce",
    f"{G}/U/T2S4/Kc_h22_s42.parquet": "a66a8becd0f23ad6",
    f"{G}/T3/T3c3.F3.h22.s0.parquet": "4718216733c75200",
    f"{G}/T3/T3c3.F3.full.h22.s0.parquet": "5204cca832e8ff7d",
    f"{G}/KAL/KAL.GRU.KL1.dev.h5.parquet": "9135a1fdc29a1edc",
    f"{G}/KAL/KAL.GRU.KL1.full.h5.parquet": "4be19a26f08be38e",
    f"{G}/KAL/KAL.GRU.KL1.dev.h22.parquet": "4d465a5b14e7913f",
    f"{G}/KAL/KAL.GRU.KL1.full.h22.parquet": "e4cf7d1f21df2971",
    f"{G}/T1/T1c9.HARC22.full.h22.parquet": "698208ddd3bccefd",
    "docs/otchety/gl3v/T1/C9/harc_dev.csv": "0b0fb9caafd21c51",
    "moex_volatility/data/features/features_all.parquet": "e8ce91413d0a808d",
    f"{T4}/C13/ARH13.md": "075774da26b5bb80",
    f"{T4}/C13/diag/c13_common.py": "1d3781cff0b9185f",
    f"{T4}/K3/ARH_K3.md": "7408d9162ad2e917",
    f"{T4}/K3/diag/k3_common.py": "c75b0b062cb7c4c2",
    f"{T4}/MOSHCHNOST.md": "02e869b47529416f",
    "models_v2/gl3v/stat/series.py": "0cb5a0e5c48cfb52",
    "models_v2/gl3v/common/m17.py": "04518500143f1b66",
}


def sha16(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def sha_problems(root: Path = ROOT, table: dict | None = None) -> list:
    """Расхождения: нет файла или sha не совпал с таблицей (пусто — всё совпало)."""
    bad = []
    for rel, want in (INPUTS if table is None else table).items():
        p = root / rel
        if not p.exists():
            bad.append(f"нет файла {rel}")
        elif sha16(p) != want:
            bad.append(f"sha {rel}: {sha16(p)} ≠ {want}")
    return bad


def forbidden(rel: str) -> bool:
    """Запрещённые места: `data/fwd*`, `data/dre_fwd/`, `test_locked/`, `.env` (в любом звене пути)."""
    parts = Path(rel).parts
    return any(x.startswith("fwd") or x in ("dre_fwd", "test_locked", ".env") for x in parts)


def lock_problems(dev: dict) -> list:
    """Кадры dev: ни даты, ни t⁺ позже 2021-12-31 (и тем более ≥ 2026-03-02)."""
    bad = []
    for name, d in dev.items():
        for c in ("date", "tp"):
            if c in d and len(d) and pd.to_datetime(d[c]).max() > DEV_END:
                bad.append(f"{name}: {c} max {pd.to_datetime(d[c]).max().date()} > {DEV_END.date()}")
    return bad
