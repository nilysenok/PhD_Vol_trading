"""Входы листа Р5-XGB: версии FIX (по снимку, класс № 178), кадры сохранённых рядов, sha файлов. Только чтение; строки позже 2025 не читаются."""
from __future__ import annotations

import hashlib
import json

from ..common.data import ROOT
from ..stat import series as S

OUT = ROOT / "docs/otchety/gl3v/T2/USTOJCH"
SNAP = OUT / "USTOJCH_SNAP.json"
NI_FIX = ROOT / "docs/otchety/gl3v/STAT/NI_FIX.csv"  # живой файл: только источник копии при создании снимка
NI_COPY = OUT / "USTOJCH_NI_FIX.csv"  # Р5-FIXV2 (класс № 178): копия входа в снимке; `--check` читает её, а не живой NI_FIX (его переписывает `stat.ni_fix --write`)
HS = (1, 5, 22)
MODELS = (("xgb", "XGBoost"), ("har", "HAR-J"), ("lgb", "LightGBM"))
TARGET = {1: 0.390, 5: 0.930, 22: 1.100}  # цели М17 full (блок п. 6.3, строка задания)


# в FIX_h22.json у T3c3.F3 перечислен только dev-файл; full-файл той же версии (как `stat/tek_rows.py`, VERIFY_T3H) — отдельно
OVERRIDE = {(22, "lgb"): ROOT / "data/regen/gl3v/T3/T3c3.F3.full.h22.s0.parquet"}


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pick(h: int, model: str) -> dict:
    """Рекомендованная версия модели на горизонте (одна; иначе отказ — выбор версии не угадывается)."""
    got = [v for v in S.fix_versions(h) if v["model"] == model and v.get("recommended")]
    if len(got) != 1:
        raise S.NoSeries(f"FIX_h{h}: рекомендованных версий {model}: {len(got)}")
    return got[0]


def versions() -> dict:
    """{(ключ модели, h): версия} по активному снимку или живому манифесту."""
    return {(k, h): pick(h, m) for h in HS for k, m in MODELS}


def series_paths(vers: dict) -> list:
    """Файлы рядов всех использованных версий (по `series` манифеста; файлы зёрен)."""
    own = {ROOT / p for (k, h), v in vers.items() for p in v["series"] if "/KAL/" not in p and (h, k) not in OVERRIDE}
    return sorted(own | set(OVERRIDE.values()))


def make_snapshot() -> dict:
    """Снимок входов: версии FIX (sha манифестов), sha NI_FIX и файлов рядов. Пишется один раз генератором `--write`."""
    snap = S.take_snapshot()
    NI_COPY.write_bytes(NI_FIX.read_bytes())
    with S.use_snapshot(snap):
        paths = series_paths(versions())
    nums = {}
    for h in HS:
        for v in S._live(h)["versions"]:
            if v["model"] in dict((m, 0) for _, m in MODELS) and v.get("recommended"):
                nums[f"{h}|{v['model']}"] = {"series_id": v["series_id"], "kl": v["kl"], "m17_full": v["numbers"]["m17_full"], "m17_dev": v["numbers"]["m17_dev"]}
    return {"fix": snap, "fix_numbers": nums, "ni_fix_sha": sha(NI_COPY), "series_sha": {str(p.relative_to(ROOT)): sha(p) for p in paths}}


def load_snapshot() -> dict:
    return json.loads(SNAP.read_text(encoding="utf-8"))


def verify_snapshot(snap: dict) -> list:
    """Расхождения снимка с живыми файлами рядов и NI_FIX; пусто — входы те же."""
    bad = [f"{p}: sha {'нет файла' if not (ROOT / p).exists() else 'изменился'}" for p, s in snap["series_sha"].items()
           if not (ROOT / p).exists() or sha(ROOT / p) != s]
    return bad + ([] if NI_COPY.exists() and sha(NI_COPY) == snap["ni_fix_sha"] else ["NI_FIX (копия в снимке): sha изменился или нет файла"])
