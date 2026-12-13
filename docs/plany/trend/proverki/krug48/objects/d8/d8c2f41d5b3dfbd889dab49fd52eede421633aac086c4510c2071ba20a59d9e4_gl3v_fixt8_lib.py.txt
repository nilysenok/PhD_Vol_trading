"""Р7-T8: общие функции проверок выпуска FIX, не привязанные к R7 (не тесты; имя без `test_`). Ожидания читаются из текущего манифеста `FIX_h*.json` (блок `hybrid`, роли),
из архива `FIX/arhiv/` (имя — коммит действующего манифеста, правило `test_gl3v_fixt_lib.prev`) и из `FIX_R4_SPEC.csv`; id канала гибрида в тестах константой не пишется (класс № 224 (г)).
Числа канала сверяются своим пересчётом М17 (`gl3v_fixt7_indep.m17_of`): модули `common.m17` / `stat.*` не вызываются.

Схемы рядов канала: R7 — столбцы `rv`, `f` (гибрид), `f_B0` (резерв); R8 (цикл C8) — `y`, `lnf` = ln прогноза гибрида, резерв B0 — `lb0` (h1, h22) или `lf0` (h5). Функция `frame` приводит обе к (date, ticker, tp, rv, f).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import test_gl3v_fixt_lib as FL
from gl3v_fixt7_indep import m17_of

ROOT, FIX, ARH, HS = FL.ROOT, FL.FIX, FL.ARH, FL.HS
OT = ROOT / "docs/otchety/gl3v"
TOL = 1e-9
RESERVE_COLS = ("f_B0", "lb0", "lanc")  # столбец B0 в схемах R7 (f_B0 = HAR-C на h5) и R8 (lb0 на h1, h22; lanc на h5: B0 цикла 8 = канал C7 ANC, `lf0` — ядро HAR-C)


def release(h: int, d: dict | None = None) -> int:
    return int((d or FL.load(h)).get("release") or 0)


def hybrid(h: int, d: dict | None = None) -> dict | None:
    return (d or FL.load(h)).get("hybrid")


def parquet_of(block: dict) -> str:
    ps = [p for p in block["series"] if p.endswith(".parquet")]
    ps = ps if len(ps) == 1 else [p for p in ps if ".F." in p]  # у блока R8 могут быть ещё ряды контролей (LIN): канал — `….F.full_h<h>.parquet`
    assert len(ps) == 1, f"в блоке {block.get('id')} ровно один parquet-ряд канала, найдено {ps}"
    return ps[0]


def frame(path: Path | str, col: str = "channel") -> pd.DataFrame:
    """(date, ticker, tp, rv, f): col = «channel» — прогноз гибрида, «reserve» — резерв B0. Незнакомая схема — исключение с перечнем столбцов."""
    d = pd.read_parquet(path)
    rv = d["rv"] if "rv" in d else d["y"] if "y" in d else None
    if rv is None:
        raise AssertionError(f"{path}: нет столбца rv / y ({list(d.columns)})")
    if col == "channel":
        f = d["f"] if "f" in d else np.exp(d["lnf"]) if "lnf" in d else None
    else:
        c = next((c for c in RESERVE_COLS if c in d), None)
        f = None if c is None else d[c] if c == "f_B0" else np.exp(d[c])
    if f is None:
        raise AssertionError(f"{path}: нет столбца прогноза ({col}): {list(d.columns)}")
    out = pd.DataFrame({"date": d["date"], "ticker": d["ticker"], "rv": rv.to_numpy(), "f": np.asarray(f, float)})
    if "tp" in d:
        out["tp"] = d["tp"]
    return out


def m17(path: Path | str, window: str, col: str = "channel") -> float:
    return m17_of(frame(path, col), "f", window)


C8_FRAME = {  # R8: блок называет ряд и столбцы сам (`frame`, `fix_h_hyb.frame_spec`): ожидание по горизонту — из задания, не из кода
    1: {"stage": "HH½", "base": "lb0", "ref": None}, 5: {"stage": "P5½", "base": "lanc", "ref": "lf0"}, 22: {"stage": "M22", "base": "lb0", "ref": None}}


def frame_of_block(b: dict, which: str = "f", root: Path = ROOT, last: int = 2025) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f) по описанию `b["frame"]` — своя реализация (не `fix_h_hyb.frame`): which = f | base | ref; f = exp(ln F), если `log`."""
    fr = b["frame"]
    col = fr["forecast"] if which == "f" else fr[which]["col"]
    d = pd.read_parquet(root / fr["file"])
    d = d[pd.to_datetime(d["date"]).dt.year <= last]
    out = pd.DataFrame({"date": d["date"].to_numpy(), "ticker": d["ticker"].to_numpy(), "rv": d[fr["target"]].to_numpy(), "f": np.exp(d[col].to_numpy()) if fr["log"] else d[col].to_numpy()})
    if "tp" in d:  # окно dev (t⁺ ≤ 2021) нужно независимому М17
        out["tp"] = d["tp"].to_numpy()
    return out


def frame_problems(h: int, b: dict, root: Path = ROOT) -> list:
    """Описание `frame` блока R8: файл — ряд из `series`, столбцы существуют, прогноз ≠ B0 ≠ ref, числа блока = пересчёт через `frame` (dev, full, b0)."""
    fr = b.get("frame")
    if not fr:
        return [f"h{h}: нет описания канала `frame`"]
    bad = [f"h{h}: frame без ключа {k}" for k in ("file", "target", "forecast", "log", "base") if k not in fr]
    if bad:
        return bad
    if fr["file"] not in b["series"]:
        bad.append(f"h{h}: frame.file {fr['file']} не в series")
    if "col" not in fr["base"] or fr["base"]["col"] == fr["forecast"] or not fr["base"].get("label"):
        bad.append(f"h{h}: frame.base без столбца/подписи или совпадает с прогнозом")
    cols = set(pd.read_parquet(root / fr["file"], columns=None).columns) if (root / fr["file"]).exists() else set()
    for c in (fr["target"], fr["forecast"], fr["base"].get("col"), (fr.get("ref") or {}).get("col")):
        if c and c not in cols:
            bad.append(f"h{h}: столбца {c} нет в {fr['file']}")
    if bad:
        return bad
    for w in ("dev", "full"):
        for key, which in ((f"m17_{w}", "f"), (f"m17_{w}_b0", "base")):
            if key in b["numbers"] and abs(b["numbers"][key] - m17_of(frame_of_block(b, which, root), "f", w)) > TOL:
                bad.append(f"h{h}: {key} манифеста ≠ пересчёт по frame ({which})")
    return bad


def block_problems(h: int, b: dict | None, root: Path = ROOT, versions: list | None = None) -> list:
    """Нарушения блока `hybrid` горизонта h: поля, роль, sha рядов против файлов, числа блока против независимого пересчёта из parquet (dev, full, резерв B0),
    id/реестр называют горизонт, канал — не версия самостоятельной модели."""
    if b is None:
        return [f"h{h}: нет блока hybrid"]
    bad = [f"h{h}: нет поля {k}" for k in ("id", "role", "series", "numbers", "registry", "verify") if k not in b]
    if bad:
        return bad
    if b["role"] != "hybrid" or b.get("h", h) != h:
        bad.append(f"h{h}: роль {b['role']!r}, h {b.get('h')}")
    if versions is not None and any(v["role"] == "hybrid" or v["series_id"] == b["id"] for v in versions):
        bad.append(f"h{h}: гибрид попал в versions")
    if not any(f"H{h}" in r for r in b["registry"] + [b["id"]]):
        bad.append(f"h{h}: ни id, ни реестр блока не называют горизонт: {b['id']} {b['registry']}")
    for f, s in b["series"].items():
        if not (root / f).exists():
            bad.append(f"{f}: нет файла")
        elif FL.sha(root / f) != s:
            bad.append(f"{f}: sha изменён")
    if bad:
        return bad
    try:
        p = root / parquet_of(b)
    except AssertionError as e:
        return [f"h{h}: {e}"]
    for w in ("dev", "full"):
        for key, col in ((f"m17_{w}", "channel"), (f"m17_{w}_b0", "reserve")):
            if key in b["numbers"] and abs(b["numbers"][key] - m17(p, w, col)) > TOL:
                bad.append(f"h{h}: {key} манифеста {b['numbers'][key]:.10f} ≠ пересчёт {m17(p, w, col):.10f}")
        if f"m17_{w}" not in b["numbers"]:
            bad.append(f"h{h}: нет числа m17_{w}")
    if "m17_full_b0" in b["numbers"] and abs(b["numbers"]["m17_full"] - b["numbers"]["m17_full_b0"]) < 1e-12:
        bad.append(f"h{h}: число канала равно резерву (канал указывает на резерв B0)")
    return bad


def block_from_series(h: int, pq: str, bid: str) -> dict:
    """Синтетический честный блок для известного ряда parquet (для мутантов): числа — пересчёт из ряда, sha — файла."""
    p = ROOT / pq
    nums = {f"m17_{w}": m17(p, w) for w in ("dev", "full")} | {f"m17_{w}_b0": m17(p, w, "reserve") for w in ("dev", "full")}
    out = {"id": bid, "h": h, "role": "hybrid", "model": "Гибрид", "series": {pq: FL.sha(p)}, "numbers": nums, "registry": [bid, f"{bid}.full"],
           "verify": {"status": "ждёт проверки (106)", "refs": []}}
    if "lnf" in pd.read_parquet(p, columns=None).columns:  # схема C8: блок R8 несёт dev-единицу, ступень и описание канала `frame` (как `fix_h_hyb.block`)
        unit = f"data/regen/gl3v/T4/T4C8H{h}.unit_h{h}_O.pkl"
        out["series"][unit] = FL.sha(ROOT / unit)
        out["stage"] = C8_FRAME[h]["stage"]
        out["frame"] = {"file": pq, "target": "y", "forecast": "lnf", "log": True, "base": {"col": C8_FRAME[h]["base"], "label": "B0"}}
        if C8_FRAME[h]["ref"]:
            out["frame"]["ref"] = {"col": C8_FRAME[h]["ref"], "label": "справочный ряд"}
    return out


def report_m17(h: int, cycle: int = 8) -> float:
    """Число М17 full гибрида из итога цикла `cycle` (`T4/C<n>/C<n>_FULL.md`, раздел «h = N», «М17 full шкалы О **x**»); по умолчанию C8 (R8)."""
    text = (OT / f"T4/C{cycle}/C{cycle}_FULL.md").read_text(encoding="utf-8")
    sec = re.split(r"^## h = ", text, flags=re.M)
    body = next(s for s in sec[1:] if s.startswith(f"{h}\n"))
    return float(re.search(r"М17 full шкалы О \*\*([\d.]+)\*\*", body).group(1))


# ---- роли по FIX_R4_SPEC.csv ----
def spec_rows(path: Path | None = None) -> list:
    with open(path or FIX / "FIX_R4_SPEC.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def spec_problems(rows: list, docs: dict) -> list:
    """Строка спецификации против манифеста: версия есть; role (exact / simple / extra:…), КЛ, рекомендованность и ссылка на решение совпадают; лишних версий нет."""
    bad = []
    for h in HS:
        mine = [r for r in rows if int(r["h"]) == h]
        vs = {FL.key(v): v for v in docs[h]["versions"]}
        for r in mine:
            v = vs.get((r["team"], r["series_id"], r["kl"]))
            if v is None:
                bad.append(f"h{h} {r['series_id']} {r['kl']}: строки спецификации нет в манифесте")
                continue
            if v["role"] != r["role"]:
                bad.append(f"h{h} {r['series_id']}: роль манифеста {v['role']!r} ≠ спецификации {r['role']!r}")
            if v["recommended"] != (r["rec"] == "да"):
                bad.append(f"h{h} {r['series_id']}: рекомендованность манифеста {v['recommended']} ≠ спецификации {r['rec']!r}")
            if v["r4"]["decision"] != r["decision"]:
                bad.append(f"h{h} {r['series_id']}: решение манифеста ≠ спецификации")
        bad += [f"h{h} {k[1]} {k[2]}: версия манифеста без строки спецификации" for k in vs if k not in {(r["team"], r["series_id"], r["kl"]) for r in mine}]
    return bad


def holders(vs: list, model: str, role: str) -> list:
    return [v["series_id"] for v in vs if v["model"] == model and role in v["r4"]["roles"]]


# ---- проверка «воспроизведено» только при существующей проверке: отчёт `VERIFY*.md` или строка реестра вердиктов (определения — в `test_gl3v_fixt_lib`) ----
backed = FL.backed
decision_problems = FL.decision_problems


def registry_status_of(sids: list, reg: dict) -> str:
    """Ожидание статуса манифеста по реестру вердиктов — своё чтение (`FL.registry_latest`): объекты, чей id совпал, их последние строки; худший вердикт; нет объектов — «ждёт проверки (R8)»."""
    words = []
    for o, w in reg.items():
        if any(FL.id_in(o, s) for s in sids):
            words.append("не воспроизведено" if w.startswith("не ") else "с замечаниями" if ("замечани" in w or "оговор" in w) else "воспроизведено" if FL.verdict_ok(w) else None)
    words = [x for x in words if x]
    if not words:
        return "ждёт проверки (R8)"
    return "не воспроизведено" if "не воспроизведено" in words else "с замечаниями" if "с замечаниями" in words else "воспроизведено"


def hybrid_registry_objects(h: int, reg: dict, cycle: int = 8) -> dict:
    """Строки реестра канала цикла `cycle` горизонта h: ряд full `T4C<цикл>H<h>.F.full_h<h>` и dev-единица `T4C<цикл>H<h>.unit_h<h>_O` (последние строки)."""
    pat = re.compile(rf"^T4C{cycle}H{h}\.(F\.full_h{h}|unit_h{h}_O)\b")
    return {o: w for o, w in reg.items() if pat.match(o)}


def cycle_of(b: dict) -> int:
    """Номер цикла гибрида из id блока (`T4C<цикл>H<h>.F`): R8 — `T4C8H<h>`, R9 — h1 `T4C8H1`, h5 и h22 `T4C9H<h>`."""
    m = re.match(r"T4C(\d+)H\d+\.", b["id"])
    assert m, b["id"]
    return int(m.group(1))


def hybrid_verified_by_registry(h: int, reg: dict | None = None, d: dict | None = None) -> bool:
    """Канал гибрида h (по блоку манифеста `d`, по умолчанию действующего) проверен независимо (106): в реестре обе строки (ряд full и dev-единица) и обе — подтверждающие (`воспроизведено` / `с замечаниями`)."""
    objs = hybrid_registry_objects(h, FL.registry_latest() if reg is None else reg, cycle_of(hybrid(h, d)))
    return len(objs) == 2 and all(FL.verdict_ok(w) for w in objs.values())


def backed_block(b: dict, root: Path = OT) -> bool:
    """Блок `hybrid`: ссылки проверки — строки реестра вердиктов, чьи объекты называют семейство канала (`T4C8H1` у `T4C8H1.F`: ряд full и dev-единица), и последняя строка реестра каждого — подтверждающий вердикт."""
    return FL.backed_refs(b["verify"]["refs"], b["id"].split(".")[0], root)


R8_ROLES = [  # (h, модель, id, роли, рекомендована) — состав R8 из задания Р7-T8 / толкований (116), (119), (120)
    (1, "HAR-J", "T1S5.h1.Z.K1E1", {"simplest", "recommended"}),
    (1, "XGBoost", "T2S3.S1", {"exact", "simplest", "recommended"}),
    (22, "XGBoost", "T2S4.Kc", {"exact", "simplest", "recommended"}),
    (5, "LightGBM", "T3S3.h5.S1", {"simplest", "recommended"}),
    (5, "LightGBM", "T3S2.R2", {"exact"}),  # точная LightGBM h5 остаётся прежней
]
C8_SERIES = {h: f"data/regen/gl3v/T4/T4C8H{h}.F.full_h{h}.parquet" for h in HS}


def goal(m: str, h: int) -> float:
    """Цель Ж-312 модели m на горизонте h — независимое чтение `SVOD/TSELI.csv`."""
    with open(OT / "SVOD/TSELI.csv", encoding="utf-8", newline="") as f:
        return float(next(r for r in csv.DictReader(f) if r["модель"] == m and int(r["h"]) == h)["цель Ж-312"])


def rec_value(m: str, h: int) -> float:
    """М17 full с принятой калибровкой рекомендованной версии модели m (самостоятельной: HAR-C — другая модель) по действующему FIX (68) — чтение манифеста."""
    got = [v for v in FL.load(h)["versions"] if v["model"] == m and v["recommended"]]
    assert len(got) == 1, (m, h)
    return got[0]["m17_full_cal"]


def reached(m: str, h: int) -> bool:
    """Цель достигнута: значение рекомендованной версии ≤ цели (из манифеста и `TSELI.csv`, не из `cov`); число достигнутых из девяти самостоятельных ячеек зависит от выпуска."""
    return rec_value(m, h) <= goal(m, h)


MODELS3 = ("HAR-J", "XGBoost", "LightGBM")


def reached_count() -> int:
    return sum(reached(m, h) for m in MODELS3 for h in HS)


R9_ROLES = [  # состав R9 из `FIX/IZMENENO_R9.md` («Что в R9») и толкования (125) Б1: только новые и перенесённые версии; прежние держатели ролей — `extra:`
    (1, "XGBoost", "T2S5.S1", {"exact", "simplest", "recommended"}),
    (5, "HAR-J", "T1-FULL-FINAL", {"exact"}),  # (125) Б1: точная HAR-J h5 остаётся FINAL + КЛ1 (исключение (92) п. 3)
    (5, "HAR-J", "T1S7.h5.Z.E2P6", {"simplest", "recommended"}),
    (5, "XGBoost", "T2S5.K2", {"simplest", "recommended"}),
    (5, "XGBoost", "T2U.Kv.r2", {"exact"}),
    (5, "LightGBM", "T3S4.h5.S1", {"simplest", "recommended"}),
    (5, "LightGBM", "T3S2.R2", {"exact"}),
    (22, "HAR-J", "T1c10.J1b", {"exact", "simplest", "recommended"}),  # (125) Б1: точная = простая = рекомендованная; FINAL — «прежняя точная»
]
R10_ROLES = [  # состав R10 (толкование (126): точная h5 строго по dev, исключение (92) п. 3 снято): новые и перенесённые держатели ролей; прежние точные h5 — `extra:прежняя точная` без ролей
    (1, "XGBoost", "T2S5.S1", {"exact", "simplest", "recommended"}),
    (5, "HAR-J", "T1c10.E1", {"exact"}),
    (5, "HAR-J", "T1S7.h5.Z.E2P6", {"simplest", "recommended"}),
    (5, "XGBoost", "T2S2.D1", {"exact"}),
    (5, "XGBoost", "T2S5.K2", {"simplest", "recommended"}),
    (5, "LightGBM", "T3S4.h5.S1", {"simplest", "recommended"}),
    (5, "LightGBM", "T3S2.R2", {"exact"}),
    (22, "HAR-J", "T1c10.J1b", {"exact", "simplest", "recommended"}),
]
# канал гибрида по выпускам: цикл по горизонту, ступень, столбец B0, справочный ряд (задание Р7-T8 / `IZMENENO_R9.md`; у каналов R9 справочной строки «против ANC» нет — (125) Б3)
CHANNELS = {8: {1: (8, "HH½", "lb0", None), 5: (8, "P5½", "lanc", "lf0"), 22: (8, "M22", "lb0", None)},
            9: {1: (8, "HH½", "lb0", None), 5: (9, "F5c", "lb0", None), 22: (9, "HS22", "lb0", None)},
            10: {1: (10, "HG", "lb0", None), 5: (9, "F5c", "lb0", None), 22: (9, "HS22", "lb0", None)}}  # R10: h1 — HG цикла 10 (`T4C10H1.F`), h5 и h22 — цикл 9, как в R9


def r8_role_problems(docs: dict, prevs: dict, roles_list: list | None = None) -> list:
    """Роли выпуска в манифестах (по умолчанию R8): у новых версий и у сохранившейся точной — ровно свои роли; роли непротиворечивы (`FL.role_problems`); потерявшие роль — `extra:` без рекомендации."""
    bad = []
    for h, model, sid, roles in (R8_ROLES if roles_list is None else roles_list):
        v = next((x for x in docs[h]["versions"] if x["series_id"] == sid), None)
        if v is None:
            bad.append(f"h{h}: нет версии {sid}")
        elif set(v["r4"]["roles"]) != roles or v["model"] != model or v["recommended"] != ("recommended" in roles):
            bad.append(f"h{h} {sid}: роли {v['r4']['roles']}, рекомендована {v['recommended']}, модель {v['model']}")
    for h in HS:
        bad += [f"h{h}: {x}" for x in FL.role_problems(docs[h]["versions"], prevs[h]["versions"]) + FL.moved_out_problems(prevs[h]["versions"], docs[h]["versions"])]
        bad += [f"h{h}: контроль {v['series_id']} несёт роль" for v in docs[h]["versions"] if FL.is_control(v) and (v["r4"]["roles"] or v["recommended"])]
    return bad


def hybrid_problems(h: int, d: dict, release: int = 8) -> list:
    """Блок гибрида выпуска `release` (8 или 9) горизонта h: чист (`block_problems`), называет `T4C<цикл>H<h>` по таблице `CHANNELS`, число full = итог цикла (4 знака), ряд канала — ряд цикла горизонта,
    описание `frame` (`lnf`, `y`, log), столбец B0 и справочный ряд — по таблице."""
    b = hybrid(h, d)
    bad = block_problems(h, b, versions=d["versions"])
    if bad:
        return bad
    cyc, stage, base, ref = CHANNELS[release][h]
    fam, series = f"T4C{cyc}H{h}", f"data/regen/gl3v/T4/T4C{cyc}H{h}.F.full_h{h}.parquet"
    bad = [] if d.get("release") == release else [f"h{h}: release {d.get('release')} ≠ {release}"]
    bad += [] if fam in b["id"] and any(fam in r for r in b["registry"]) else [f"h{h}: id/реестр блока не {fam}: {b['id']} {b['registry']}"]
    bad += [] if round(b["numbers"]["m17_full"], 4) == report_m17(h, cyc) else [f"h{h}: m17_full {b['numbers']['m17_full']:.6f} ≠ итог C{cyc} {report_m17(h, cyc)}"]
    bad += [] if series in b["series"] else [f"h{h}: ряд канала не {series}"]
    bad += [] if any(p.endswith(f"{fam}.unit_h{h}_O.pkl") for p in b["series"]) else [f"h{h}: в series нет dev-единицы {fam}.unit_h{h}_O.pkl"]
    bad += [] if b.get("id") == f"{fam}.F" and b.get("stage") == stage else [f"h{h}: id/ступень {b.get('id')}/{b.get('stage')} ≠ {fam}.F/{stage}"]
    bad += frame_problems(h, b)
    fr = b.get("frame") or {}
    if fr:
        bad += [] if fr["file"] == series and fr["forecast"] == "lnf" and fr["target"] == "y" and fr["log"] is True else [f"h{h}: frame не ряд цикла {cyc} (lnf, y, log): {fr}"]
        bad += [] if fr["base"]["col"] == base else [f"h{h}: B0 в столбце {fr['base']['col']}, ожидался {base}"]
        bad += [] if (fr.get("ref") or {}).get("col") == ref else [f"h{h}: справочный ряд {(fr.get('ref') or {}).get('col')}, ожидался {ref}"]
    return bad


def r8_hybrid_problems(h: int, d: dict) -> list:
    """Блок гибрида C8 горизонта h (выпуск R8): см. `hybrid_problems`."""
    return hybrid_problems(h, d, 8)


def is_r7_const(text: str, consts: tuple) -> list:
    """Литералы канала гибрида R7 в тексте теста (для сканера «константа вместо манифеста»)."""
    return [c for c in consts if c in text]


def skip_unless_block(h: int):
    if hybrid(h) is None:
        pytest.skip(f"h{h}: блока hybrid нет в манифесте (резерв (47))")
