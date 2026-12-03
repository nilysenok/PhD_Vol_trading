"""Таблица 2 (Ж-318 п. 5): HAR-J после исправления подмены HAR-RV; абляция S3."""

from __future__ import annotations

import re

from .render import Doc, Section
from .src import DASH, P, OtdError, Src, fmt, md_row, need, release

OLD = "5f5e6188"  # архивный выпуск FIX до исправления подмены (архив FIX/arhiv/FIX_h{h}_5f5e6188.json)
HS = (1, 5, 22)
COLS = ["Версия", "Горизонт", "Фаза", "Роль в FIX", "Компонента скачков", "Признаков", "Параметров модели (без слоя КЛ)",
        "М17 dev", "М17 full", "Что убрано", "М17 dev точной", "Потеря на dev, %", "Граница 90 %, %", "Принято по (42)", "Источник"]
SPEC, V2 = P + "T1/S4/SPEC_MIN.md", P + "STAT/SLOZHNOST_V2.csv"  # закрытая таблица сложности (R6): одно определение признаков и параметров; версии R8 — из решения S5 (S5_DEC)
S5_DEC = P + "T1/S5/decision.json"  # шаги S5 (h = 1): `slopes` — признаков, `params` − (`components` − 1) — параметров модели без слоя КЛ (как в SLOZHNOST_V2: R1 → 4 и 5)
S7_DEC, C10_DEC, C10_INP = P + "T1/S7/decision.json", P + "T1/C10/decision.json", P + "T1/C10/dev_inputs.csv"  # R9: решения листов S7 (h5) и C10 (h5, h22)
S3_DEC, S3_MD, S4_DEC, S4_MD =P + "T1/S3/decision.json", P + "T1/S3/S3_DEV.md", P + "T1/S4/decision.json", P + "T1/S4/S4_DEV.md"
ABL = ("Ad", "Aw", "Am")  # абляция S3: дневной, недельный, месячный член
F_ARCH, F_FIX = P + "FIX/arhiv/FIX_h{h}_" + OLD + ".json", P + "FIX/FIX_h{h}.json"


UPR8_MD, UPR8_DIR = P + "UPR8/UPR8.md", P + "UPR8/decisions_{cell}.json"


def upr8_steps(src: Src) -> dict:
    """Ступени UPR8 из `UPR8/decisions_<клетка>.json` (клетки — коды `###`-заголовков `UPR8.md`): id -> шаг со сложностью `cx` (признаки, параметры, время)."""
    cells = re.findall(r"^### .+? \(`(\w+)`\)\s*$", src.text(UPR8_MD), flags=re.M)
    if not cells:
        raise OtdError("UPR8.md: нет клеток")
    out = {}
    for c in cells:
        for st in src.json(UPR8_DIR.format(cell=c))["steps"]:
            out[st["id"]] = st
    return out


UPR11_DIR = P + "UPR11/decisions_HJ{h}.json"


def upr11_steps(src: Src) -> dict:
    """R13: ступени UPR11 (простая и рекомендованная HAR-J h = 1, 5) из `UPR11/decisions_HJ<h>.json`: id -> шаг (`cfg.jump`, `cx`)."""
    out = {}
    for h in (1, 5):
        for st in src.json(UPR11_DIR.format(h=h))["steps"]:
            out[st["id"]] = st
    return out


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
    return base + (" и рекомендованная" if v["recommended"] else "")


def _nums(v: dict) -> tuple:
    n = v.get("numbers") or {}
    dev = n.get("m17_dev", v.get("m17_dev"))
    return dev, v["m17_full_cal"]


def decisions(src: Src) -> tuple:
    """Единственный источник состава `dec` для `_fp`: (S5, S7, C10, число бумаг, UPR8 лениво, S4, UPR11 лениво). Версии UPR8/UPR11 читаются только по требованию."""
    return (src.json(S5_DEC), src.json(S7_DEC), src.json(C10_DEC), int(src.csv(C10_INP)[0]["n_tickers"]),
            lambda: upr8_steps(src), src.json(S4_DEC), lambda: upr11_steps(src))


def build(src: Src) -> Doc:
    with src.scope() as used:
        spec = src.text(SPEC)
        harrv = harrv_ids(spec)
        v2 = src.csv(V2)
        dec = decisions(src)
        s5, s7, c10, upr = dec[0], dec[1], dec[2], dec[4]
        rel = release(src)  # номер текущего выпуска — из манифеста, не литералом
        rows = []
        for h in HS:
            old, cur = src.json(F_ARCH.format(h=h)), src.json(F_FIX.format(h=h))
            hj_old = [v for v in old["versions"] if v["model"] == "HAR-J"]
            hj_cur = [v for v in cur["versions"] if v["model"] == "HAR-J"]
            ex_o, ex_c = [v for v in hj_old if v["role"] == "exact"], [v for v in hj_cur if v["role"] == "exact"]
            same = len(ex_o) == 1 and len(ex_c) == 1 and ex_o[0]["series_id"] == ex_c[0]["series_id"]
            prev = [] if same else [v for v in hj_cur if len(ex_o) == 1 and v["series_id"] == ex_o[0]["series_id"] and v["role"].startswith("extra:прежняя точная")]  # R9, h = 22 ((125) Б1): прежняя точная — отдельной строкой
            if len(ex_o) != 1 or len(ex_c) != 1 or (not same and len(prev) != 1):
                raise OtdError(f"h={h}: точная версия HAR-J в архиве и в текущем FIX не совпадает и прежняя точная не сохранена отдельной строкой")
            phases = [(v, f"до исправления (архив FIX {OLD})", True, F_ARCH) for v in hj_old if v["role"] != "exact"]
            phases += [(v, "после исправления: прежняя простая (выпуск R7), вытеснена", False, F_FIX) for v in hj_cur if v["role"].startswith("extra:прежняя простая")]
            phases += [(v, "после исправления: прежняя рекомендованная, вытеснена", False, F_FIX) for v in hj_cur if v["role"].startswith("extra:прежняя рекомендованная")]
            phases += [(v, "после исправления: справочно (выпуск R9)", False, F_FIX) for v in hj_cur if v["role"].startswith("extra:справочно")]
            phases += [(v, "после исправления: прежняя точная и простая (выпуски R9–R11), вытеснена в R12 по (126)", False, F_FIX) for v in hj_cur if v["role"].startswith("extra:прежняя точная и простая")]
            phases += [(v, f"после исправления (текущий FIX R{rel})", False, F_FIX) for v in hj_cur if v["role"] == "simple"]
            phases += [(v, f"после исправления: минимальная версия UPR11 (текущий FIX R{rel}), не заменяет рекомендованную", False, F_FIX) for v in hj_cur if v["role"].startswith("extra:минимальная, коэффициенты фиксированы")]
            phases += [(v, "после исправления: прежняя точная (выпуски R4–R8), вытеснена в R9", False, F_FIX) for v in prev]
            phases += [(ex_c[0], "точная (оба выпуска)" if same else f"точная (текущий FIX R{rel})", False, F_FIX)]
            for v, ph, old_f, f in phases:
                rows.append(_ver_row(v, h, ph, old_f, f, harrv, v2, dec))
        for h in (1, 5):
            rows += _abl(src, h)
    jumps = {s["id"]: bool(s["jump"]) for g in (s5, s7) for k, x in g.items() if k in ("h1", "h5") for s in x["steps"]}
    jumps |= {f"T1c10.{s['cand']}": True for k in ("j1", "h5") for s in c10[k]["steps"] if s["cand"] in ("J1a", "J1b", "E1")}  # блок скачков есть у всех версий C10 (замена пяти столбцов одним или общий коэффициент w+m)
    if any(r[0].startswith("UPR8.HJ") for r in rows):  # R12: блок скачков версии UPR8 — `cfg.jump` решения клетки (N1: доля скачка при трёх признаках)
        jumps |= {sid: bool(st["cfg"]["jump"]) for sid, st in upr().items() if sid.startswith("UPR8.HJ")}
    if any(r[0].startswith("UPR11.HJ") for r in rows):  # R13: блок скачков версии UPR11 — `cfg.jump` решения клетки; версия не найдена — отказ, не молчание
        up11 = upr11_steps(src)
        for r in rows:
            if r[0].startswith("UPR11.HJ"):
                if r[0] not in up11:
                    raise OtdError(f"{r[0]}: нет в UPR11/decisions_HJ*.json")
                jumps[r[0]] = bool(up11[r[0]]["cfg"]["jump"])
    lint(rows, harrv, jumps)
    notes = [
        "До исправления «простая» и «рекомендованная» версии HAR-J на деле были HAR-RV (без компоненты скачков): `T1S.S1`, `T1S2.R1` (h = 1), `T1-U5-K6x0` (h = 5). Идентификаторы — архивный выпуск `FIX/arhiv/FIX_h{1,5}_" + OLD + ".json`; список HAR-RV — `T1/S4/SPEC_MIN.md`.",
        "После исправления: в выпуске R7 — `T1S4.h1.R1`, `T1S4.h5.Cjfe` (HAR-J со скачком ln J); в выпуске R8 простая и рекомендованная h = 1 — `T1S5.h1.Z.K1E1` ((116); `T1S4.h1.R1` вытеснена); в выпусках R9 и R10 (версии HAR-J в R10 те же, что в R9) h = 1 без изменений, простая и рекомендованная h = 5 — `T1S7.h5.Z.E2P6` ((123); прежние `T1c10.E1` и `T1S4.h5.Cjfe` — отдельными строками), h = 22 — `T1c10.J1b` ((122): блок скачков — одна доля скачка за месяц; `T1c10.J1a` — справочно) и она же точная, простая и рекомендованная ((125) Б1: наименьший М17 dev среди проверенных версий); `T1-FULL-FINAL` (пять столбцов скачков) на h = 22 — прежняя точная отдельной строкой, на h = 1 и h = 5 остаётся точной (Ж-317 п. 2). Версии HAR-RV остались контролем, не заменой (101). Все М17 — по ряду версии с её КЛ (М17 dev — шкала О, окно dev 2017–2021; М17 full — 2017–2025, просмотр).",
        "Признаков и параметров — `STAT/SLOZHNOST_V2.csv`; версии выпусков R8 и R9 — решения листов (`T1/S5/decision.json`, `T1/S7/decision.json`, `T1/C10/decision.json`): параметры модели без слоя калибровки; наклоны версий C10 = параметры − (компонент − 1) − число бумаг (`T1/C10/dev_inputs.csv`). Спецификации — `T1/S4/SPEC_MIN.md`, `S4_DEV.md`, `T1/S7/S7_CARD.md`, `T1/C10/CARD.md`; абляция — `T1/S3/S3_DEV.md`, `decision.json`; h = 22: подмены не было, до R9 все роли HAR-J — `T1-FULL-FINAL` (со скачками).",
        "Выпуск R12 ((134), (135)): h = 22 — `UPR8.HJ22.N1` (без дневного члена: ln RV^w и ln RV^m раздельно плюс доля скачка) — точная и простая по (126), `T1c10.J1b` — прежняя точная и простая отдельной строкой; признаки и параметры версий UPR8 — из `UPR8/decisions_<клетка>.json` (сложность выбранной ступени, параметры без слоя КЛ), описание — `UPR8/UPR8.md`.",
    ]
    ver = [r for r in rows if r[0] and r[9] == DASH]
    abl = [r for r in rows if r[9] != DASH]
    sa = Section("Версии HAR-J до и после исправления (h = 1 и h = 5)", COLS, ver, hide=("Что убрано", "М17 dev точной", "Потеря на dev, %", "Граница 90 %, %", "Принято по (42)"), key=2, tag="версии")
    sb = Section("Абляция S3 и калибровка: потеря на dev против точной (FINAL + КЛ1)", COLS, abl,
                 hide=("Роль в FIX", "Компонента скачков", "Признаков", "Параметров модели (без слоя КЛ)", "М17 full", "Фаза"), key=2, tag="абляция")
    return Doc("OTD_HARJ", "Таблица 2 — HAR-J после исправления подмены HAR-RV (Ж-318 п. 5)", notes, [sa, sb], used)


def _fp(sid: str, h: int, v2: list, dec: tuple, n_inputs=None) -> tuple:
    """(признаков, параметров, источник): строка SLOZHNOST_V2, а для версий выпусков R8–R9 — шаг решения листа (S5, S7, C10; одно определение: параметры без слоя КЛ)."""
    s5, s7, c10, ntick, upr = dec[:5]
    s4 = dec[5] if len(dec) > 5 else {}  # R13: версии R7 (T1S4.h5.Cjfe) вытеснены из SLOZHNOST_V2 — берутся из решения листа S4
    got = [r for r in v2 if r["model"] == "HAR-J" and r["h"] == str(h) and r["version"] == sid]
    if got and any((r["features"], r["params"]) != (got[0]["features"], got[0]["params"]) for r in got):
        raise OtdError(f"SLOZHNOST_V2.csv: неоднозначная строка HAR-J h={h} {sid}")
    if got:
        return got[0]["features"], got[0]["params"], V2
    if sid.startswith("UPR8."):  # R12: версии UPR8 — сложность из решения клетки (параметры без слоя КЛ)
        cx = (upr().get(sid) or {}).get("cx") or {}
        if cx.get("params") is not None:
            return str(int(cx["features"])), str(int(cx["params"])), UPR8_DIR.format(cell=sid.split(".")[1])
    for d, srcf in ((s5, S5_DEC), (s7, S7_DEC)):
        st = [s for s in d.get(f"h{h}", {}).get("steps", []) if s["id"] == sid]
        if len(st) == 1:
            return str(st[0]["slopes"]), str(st[0]["params"] - (st[0]["components"] - 1)), srcf
    st = [s for s in c10.get("j1" if h == 22 else f"h{h}", {}).get("steps", []) if f"T1c10.{s['cand']}" == sid and s.get("components") is not None]
    if len(st) == 1 and h in (5, 22):
        par = st[0]["params"] - (st[0]["components"] - 1)
        return str(par - ntick), str(par), C10_DEC
    if sid.startswith("UPR11.HJ"):  # (143): версия UPR11 вне SLOZHNOST_V2 (C1 h5) — сложность из решения клетки; признаки = наклоны + сигма, параметры сверены с входами манифеста
        cx = (dec[6]().get(sid) or {}).get("cx") or {}
        if cx.get("params") is not None and (n_inputs is None or int(cx["params"]) == int(n_inputs)):
            return str(int(cx["slopes"]) + int(cx["sig"])), str(int(cx["params"])), UPR11_DIR.format(h=h)
    if n_inputs is not None:  # R13: версии прежних выпусков вне SLOZHNOST_V2 — параметры = входы манифеста (определение V2); признаки — решение S4 или та же версия V2 на другом горизонте
        st = [s for s in s4.get(f"h{h}", {}).get("steps", []) if f"T1S4.h{h}.{s['cand']}" == sid]
        if len(st) == 1:
            return str(st[0]["slopes"]), str(int(n_inputs)), S4_DEC
        oth = {(r["features"], r["params"]) for r in v2 if r["model"] == "HAR-J" and r["version"] == sid}
        if len(oth) == 1 and next(iter(oth))[1] == str(int(n_inputs)):
            return next(iter(oth))[0], str(int(n_inputs)), V2
    raise OtdError(f"нет однозначной строки HAR-J h={h} {sid}: ни в SLOZHNOST_V2.csv, ни в решениях T1/S4, T1/S5, T1/S7, T1/C10")


def _ver_row(v: dict, h: int, ph: str, old: bool, f: str, harrv: set, v2: list, s5: dict) -> list:
    sid = v["series_id"]
    feat, par, srcf = _fp(sid, h, v2, s5, v.get("n_inputs"))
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
