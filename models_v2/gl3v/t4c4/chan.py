"""Р4-T4C4: каналы цикла 4 — наиболее точные версии моделей горизонта по М17 dev (толкование (57); не поле «рекомендованная»).

Версия модели — запись `versions` манифеста `FIX_h<h>.json` (переиздан Р4-FIX, коммит `c16f76d8`); её М17 dev — `numbers.m17_dev` (шкала О, ключи FIX). Для каждой роли (H — HAR-J и HAR-C, X — XGBoost,
L — LightGBM) объявлен id версии с минимальным М17 dev; `check_versions` пересчитывает минимум по FIX и отказывает при расхождении (мутант «рекомендованная вместо точной» не проходит);
sha файлов ряда сверяются с FIX по id и пути. Каналы: h1 — `T1-FULL-FINAL`+КЛ1, `T2-FULL`+КЛ2, `T3c5.F2f` (в `CHANNELS_h1.json` стоят простые версии); h5 — HAR-C+КЛ1, `T2U.Kv.r2`+КЛ1, `US.L4`+КЛ1
(в C3 стоял `T3c5.U5`: на dev 0,37657 против 0,37415); h22 — как в C3.
"""
from __future__ import annotations

import json
from pathlib import Path

from models_v2.gl3v.t4c2 import chan, hchan

ROOT = chan.ROOT
ROLE_OF = {"HAR-J": "H", "HAR-C": "H", "XGBoost": "X", "LightGBM": "L"}
DECLARED = {1: {"H": "T1-FULL-FINAL", "X": "T2-FULL", "L": "T3c5.F2f"},
            5: {"H": "T1-C3B-HARC-F", "X": "T2U.Kv.r2", "L": "US.L4"},
            22: {"H": "T1-FULL-FINAL", "X": "T2U.Kv", "L": "T3c3.F3"}}
KAL, REG = "data/regen/gl3v/KAL/", "data/regen/gl3v/"
L4_KL1 = REG + "T4/T4c4.US.L4k.KL1.h5.parquet"  # производный ряд: US.L4 + КЛ1 по зёрнам (`l4.py`), только новый файл
# (h, роль) -> (файл full, столбец прогноза ряда без зёрен или None — столбцы `f_s*`); остальные роли читает `t4c3.frame.read_role` по манифесту
SPEC4 = {(1, "H"): (KAL + "KAL.HARJ.KL1.full.h1.parquet", None), (1, "X"): (KAL + "KAL.XGB.KL2.full.h1.parquet", None),
         (1, "L"): (REG + "T3/T3c5.F2f.full.h1.s0.parquet", "f"), (5, "L"): (L4_KL1, None)}
# роль -> файлы ряда в FIX (sha обязан совпасть)
SERIES = {1: {"H": [SPEC4[1, "H"][0]], "X": [SPEC4[1, "X"][0]], "L": [SPEC4[1, "L"][0]]},
          5: {"H": [KAL + "KAL.HARC.KL1.full.h5.parquet"], "X": [KAL + "KAL.XGBU.KL1.full.h5.parquet"], "L": [REG + f"U/Us.L4.h5.s{s}.parquet" for s in (42, 43, 44)]},
          22: {"H": [REG + "T1/T1-FULL-FINAL_h22.parquet"], "X": [REG + f"U/T2U.Kv_h22_s{s}.parquet" for s in (42, 43, 44)], "L": []}}  # h22 L: файл full манифеста (`T3c3.F3.full.h22.s0`) в FIX не перечислен — sha сверяет `hchan.load_manifest`
MANIFEST_ROLES = {1: (), 5: ("H", "X"), 22: ("H", "X", "L")}


class VersionMismatch(Exception):
    """Объявленная версия канала — не наиболее точная по М17 dev или sha ряда не совпал с FIX."""


def most_accurate(versions: list) -> dict:
    """{роль: series_id} — версия с минимальным М17 dev (`numbers.m17_dev`); версии без числа dev не участвуют."""
    best = {}
    for v in versions:
        m = (v.get("numbers") or {}).get("m17_dev")
        r = ROLE_OF.get(v["model"])
        if m is None or r is None:
            continue
        if r not in best or m < best[r][0]:
            best[r] = (float(m), v["series_id"])
    return {r: sid for r, (_, sid) in best.items()}


def fix_path(h: int) -> Path:
    return ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json"


def fix_of(h: int) -> dict:
    return json.loads(fix_path(h).read_text(encoding="utf-8"))


def check_versions(h: int, fix: dict | None = None, sha: bool = True) -> dict:
    """Объявленные id == наиболее точные по FIX; sha файлов ряда == sha в FIX. -> {роль: {id, m17_dev}}."""
    fix = fix or fix_of(h)
    best, out = most_accurate(fix["versions"]), {}
    for role, sid in DECLARED[h].items():
        if best.get(role) != sid:
            raise VersionMismatch(f"h{h} {role}: объявлено {sid}, наиболее точная по М17 dev — {best.get(role)}")
        v = min((x for x in fix["versions"] if x["series_id"] == sid and ROLE_OF.get(x["model"]) == role and (x.get("numbers") or {}).get("m17_dev") is not None),
                key=lambda x: x["numbers"]["m17_dev"])
        out[role] = {"id": sid, "m17_dev": v["numbers"]["m17_dev"]}
        for rel in SERIES[h][role] if sha else ():
            if v["series"].get(rel) != chan.sha_file(ROOT / rel):
                raise VersionMismatch(f"h{h} {role}: sha {rel} не совпал с FIX_h{h}.json")
    return out


def channel_files(h: int) -> list:
    """Файлы, чей sha входит в params_sha: файлы каналов своего чтения (SPEC4, ряд L h5), файлы манифестов."""
    own = [ROOT / SPEC4[h, r][0] for r in ("H", "X", "L") if (h, r) in SPEC4]
    if h == 5:
        own += [ROOT / SERIES[5][r][0] for r in ("H", "X")]
    return own + ([chan.manifest_path(5)] if h == 5 else [hchan.manifest_path(22)] if h == 22 else [])


def check_manifest_ids(h: int) -> None:
    """Роли, читаемые по манифесту цикла 3: id ряда манифеста == объявленному наиболее точному."""
    if not MANIFEST_ROLES[h]:
        return
    m = json.loads(Path(chan.manifest_path(5) if h == 5 else hchan.manifest_path(22)).read_text(encoding="utf-8"))["channels"]
    for role in MANIFEST_ROLES[h]:
        if m[role].get("series_id") != DECLARED[h][role]:
            raise VersionMismatch(f"h{h} {role}: манифест {m[role].get('series_id')}, объявлено {DECLARED[h][role]}")
