"""Таблица 2 (Ж-318 п. 5): HAR-J после исправления подмены HAR-RV; абляция S3."""

from __future__ import annotations

import re

from .render import Doc, Section
from .src import DASH, P, OtdError, Src, fmt, md_row, need

OLD = "5f5e6188"  # архивный выпуск FIX до исправления подмены (архив FIX/arhiv/FIX_h{h}_5f5e6188.json)
HS = (1, 5)
COLS = ["Версия", "Горизонт", "Фаза", "Роль в FIX", "Компонента скачков", "Признаков", "Параметров модели (без слоя КЛ)",
        "М17 dev", "М17 full", "Что убрано", "М17 dev точной", "Потеря на dev, %", "Граница 90 %, %", "Принято по (42)", "Источник"]
SPEC, V2 = P + "T1/S4/SPEC_MIN.md", P + "STAT/SLOZHNOST_V2.csv"  # закрытая таблица сложности (R6): одно определение признаков и параметров; версии R8 — из решения S5 (S5_DEC)
S5_DEC = P + "T1/S5/decision.json"  # шаги S5 (h = 1): `slopes` — признаков, `params` − (`components` − 1) — параметров модели без слоя КЛ (как в SLOZHNOST_V2: R1 → 4 и 5)
S3_DEC, S3_MD, S4_DEC, S4_MD = P + "T1/S3/decision.json", P + "T1/S3/S3_DEV.md", P + "T1/S4/decision.json", P + "T1/S4/S4_DEV.md"
ABL = ("Ad", "Aw", "Am")  # абляция S3: дневной, недельный, месячный член
F_ARCH, F_FIX = P + "FIX/arhiv/FIX_h{h}_" + OLD + ".json", P + "FIX/FIX_h{h}.json"


def harrv_ids(spec: str) -> set:
    """Идентификаторы HAR-RV (без скачков) — строка SPEC_MIN «HAR-RV (`…`, `…`)»."""
    m = re.search(r"HAR-RV \(([^)]*)\)", spec)
    ids = set(re.findall(r"`([^`]+)`", m.group(1))) if m else set()
    if not ids:
        raise OtdError("SPEC_MIN.md: нет списка идентификаторов HAR-RV")
    return ids


def _role(v: dict, old: bool) -> str:
    r = v["role"]
    if r.startswith("extra:"):
        return r[6:]
    base = {"exact": "точная (сильнейшая)", "simple": "простая"}.get(r, r)
    return base + (" и рекомендованная" if v["recommended"] and r != "exact" else "")


def _nums(v: dict) -> tuple:
    n = v.get("numbers") or {}
    dev = n.get("m17_dev", v.get("m17_dev"))
    return dev, v["m17_full_cal"]


def build(src: Src) -> Doc:
    with src.scope() as used:
        spec = src.text(SPEC)
        harrv = harrv_ids(spec)
        v2, s5 = src.csv(V2), src.json(S5_DEC)
        rows = []
        for h in HS:
            old, cur = src.json(F_ARCH.format(h=h)), src.json(F_FIX.format(h=h))
            hj_old = [v for v in old["versions"] if v["model"] == "HAR-J"]
            hj_cur = [v for v in cur["versions"] if v["model"] == "HAR-J"]
            ex_o, ex_c = [v for v in hj_old if v["role"] == "exact"], [v for v in hj_cur if v["role"] == "exact"]
            if len(ex_o) != 1 or len(ex_c) != 1 or ex_o[0]["series_id"] != ex_c[0]["series_id"]:
                raise OtdError(f"h={h}: точная версия HAR-J в архиве и в текущем FIX не совпадает")
            phases = [(v, f"до исправления (архив FIX {OLD})", True, F_ARCH) for v in hj_old if v["role"] != "exact"]
            phases += [(v, "после исправления: промежуточная (выпуск R7), вытеснена в R8", False, F_FIX) for v in hj_cur if v["role"].startswith("extra:прежняя простая")]
            phases += [(v, "после исправления (текущий FIX R8)", False, F_FIX) for v in hj_cur if v["role"] == "simple"]
            phases += [(ex_c[0], "точная (оба выпуска)", False, F_FIX)]
            for v, ph, old_f, f in phases:
                rows.append(_ver_row(v, h, ph, old_f, f, harrv, v2, s5))
        for h in HS:
            rows += _abl(src, h)
    lint(rows, harrv, {s["id"]: bool(s["jump"]) for g in s5.values() for s in g["steps"]})
    notes = [
        "До исправления «простая» и «рекомендованная» версии HAR-J на деле были HAR-RV (без компоненты скачков): `T1S.S1`, `T1S2.R1` (h = 1), `T1-U5-K6x0` (h = 5). Идентификаторы — архивный выпуск `FIX/arhiv/FIX_h{1,5}_" + OLD + ".json`; список HAR-RV — `T1/S4/SPEC_MIN.md`.",
        "После исправления: в выпуске R7 — `T1S4.h1.R1`, `T1S4.h5.Cjfe` (HAR-J со скачком ln J); в текущем выпуске R8 простая и рекомендованная h = 1 — `T1S5.h1.Z.K1E1` ((116); `T1S4.h1.R1` вытеснена), h = 5 — `T1S4.h5.Cjfe`; точная `T1-FULL-FINAL` (пять столбцов скачков). Версии HAR-RV остались контролем, не заменой (101). Все М17 — с калибровкой КЛ1 (М17 dev — шкала О, окно dev 2017–2021; М17 full — 2017–2025, просмотр).",
        "Признаков и параметров — `STAT/SLOZHNOST_V2.csv`, версии выпуска R8 — `T1/S5/decision.json` (параметры модели; слой калибровки — ещё один параметр). Спецификации — `T1/S4/SPEC_MIN.md`, `S4_DEV.md`; абляция — `T1/S3/S3_DEV.md`, `decision.json`; h = 22: подмены не было, все роли HAR-J — `T1-FULL-FINAL` (со скачками).",
    ]
    ver = [r for r in rows if r[0] and r[9] == DASH]
    abl = [r for r in rows if r[9] != DASH]
    sa = Section("Версии HAR-J до и после исправления (h = 1 и h = 5)", COLS, ver, hide=("Что убрано", "М17 dev точной", "Потеря на dev, %", "Граница 90 %, %", "Принято по (42)"), key=2, tag="версии")
    sb = Section("Абляция S3 и калибровка: потеря на dev против точной (FINAL + КЛ1)", COLS, abl,
                 hide=("Роль в FIX", "Компонента скачков", "Признаков", "Параметров модели (без слоя КЛ)", "М17 full", "Фаза"), key=2, tag="абляция")
    return Doc("OTD_HARJ", "Таблица 2 — HAR-J после исправления подмены HAR-RV (Ж-318 п. 5)", notes, [sa, sb], used)


def _fp(sid: str, h: int, v2: list, s5: dict) -> tuple:
    """(признаков, параметров, источник): строка SLOZHNOST_V2, а для версий выпуска R8 — шаг S5 `decision.json` (одно определение: без слоя КЛ)."""
    got = [r for r in v2 if r["model"] == "HAR-J" and r["h"] == str(h) and r["version"] == sid]
    if got and any((r["features"], r["params"]) != (got[0]["features"], got[0]["params"]) for r in got):
        raise OtdError(f"SLOZHNOST_V2.csv: неоднозначная строка HAR-J h={h} {sid}")
    if got:
        return got[0]["features"], got[0]["params"], V2
    st = [s for s in s5.get(f"h{h}", {}).get("steps", []) if s["id"] == sid]
    if len(st) != 1:
        raise OtdError(f"нет однозначной строки HAR-J h={h} {sid}: ни в SLOZHNOST_V2.csv, ни в T1/S5/decision.json")
    return str(st[0]["slopes"]), str(st[0]["params"] - (st[0]["components"] - 1)), S5_DEC


def _ver_row(v: dict, h: int, ph: str, old: bool, f: str, harrv: set, v2: list, s5: dict) -> list:
    sid = v["series_id"]
    feat, par, srcf = _fp(sid, h, v2, s5)
    dev, full = _nums(v)
    return [sid, str(h), ph, _role(v, old), "нет (HAR-RV)" if sid in harrv else "да", feat, par,
            fmt(dev), fmt(full), DASH, DASH, DASH, DASH, DASH, f"{f.format(h=h)}; {srcf}; {SPEC}"]


def _label(text: str, cand: str, start: int = 0) -> str:
    r = md_row(text, cand, start)
    if r is None:
        raise OtdError(f"нет строки {cand} в таблице кандидатов")
    return r[1]


def _abl(src: Src, h: int) -> list:
    rows = []
    steps = {s["cand"]: s for s in src.json(S3_DEC)["h1"]["steps"]} if h == 1 else {}
    s3 = src.text(S3_MD)
    for c in ABL if h == 1 else ():
        s = steps.get(c)
        if s is None:
            raise OtdError(f"S3/decision.json: нет кандидата {c}")
        rows.append(_abl_row(f"{c} (S3)", h, _label(s3, c), s, f"{S3_DEC}; {S3_MD}"))
    s4 = src.text(S4_MD)
    st = {s["cand"]: s for s in src.json(S4_DEC)[f"h{h}"]["steps"]}
    if "C1" not in st:
        raise OtdError(f"S4/decision.json h{h}: нет кандидата C1 (без калибровки)")
    at = next(i for i, ln in enumerate(s4.split("\n")) if re.match(rf"### h = {h}\b", ln))
    rows.append(_abl_row(f"C1 (S4)", h, _label(s4, "C1", at), st["C1"], f"{S4_DEC}; {S4_MD}"))
    return rows


def _abl_row(name: str, h: int, what: str, s: dict, source: str) -> list:
    return [name, str(h), DASH, DASH, DASH, DASH, DASH, fmt(s["m17_simple"]), DASH, what, fmt(s["m17_exact"]),
            fmt(s["loss_pct"], 2), fmt(s["upper90_pct"], 2), "да" if s["passed"] else "нет", source]


def lint(rows: list, harrv: set, s5jump: dict) -> None:
    """HAR-RV не подписана HAR-J: «скачки: да» только у версий вне списка HAR-RV, и признаков больше трёх."""
    for r in rows:
        if r[9] != DASH:
            continue
        sid, jump, feat = r[0], r[4], int(r[5])
        if sid in s5jump:  # выпуск R8: у T1S5.h1.Z.K1E1 три признака (d, w+m, ln J) — скачок независимо отмечен в `T1/S5/decision.json` (`jump`)
            if (jump == "да") != s5jump[sid] or (sid in harrv) == s5jump[sid]:
                raise OtdError(f"{sid} h={r[1]}: компонента скачков ({jump}) не согласована с S5/decision.json (jump = {s5jump[sid]}) и списком HAR-RV")
            continue
        if (sid in harrv) != (jump != "да") or (jump == "да") != (feat > 3):
            raise OtdError(f"{sid} h={r[1]}: компонента скачков ({jump}, признаков {feat}) не согласована со списком HAR-RV")
