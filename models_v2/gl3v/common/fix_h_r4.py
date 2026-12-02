"""Р4-FIX: переиздание манифестов заморозки по (42), (49), (55). Надстройка над планом `fix_h.plan`.

Состав версий и роли берутся из `docs/otchety/gl3v/FIX/FIX_R4_SPEC.csv` (нет файла — план не меняется): версия «old» — строка прежнего плана
(по id ряда и КЛ), «new» — новая версия T1S.S1 / US.L4, числа пересчитаны из сохранённых рядов (обучения нет). Рекомендованная простая версия
обязана иметь принятое решение (42): строка `STAT/NI_FIX.csv` «принята простая (а и б)», шаг `T1/S/decision.json` или строка `U/S/S_DEV.md`.
Три версии по решению владельца: точная / простейшая / рекомендованная; если версия одна — роли у одной строки, искусственных конфигураций нет.
"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

from ..m7z import frz
from . import fix_h_s2 as S2
from . import fix_h_s4 as S4
from . import fix_h_s8 as S8
from . import fix_h_s9 as S9
from . import fix_h_s12 as S12
from . import fix_h_s13 as S13
from . import fix_h_s14 as S14
from . import fix_h_s15 as S15
from . import fix_h_src as S

SPEC = "FIX/FIX_R4_SPEC.csv"
KEYS = ["date", "ticker", "rv", "f"]
PENDING = {"status": "ждёт проверки (Р4-V)", "refs": ["независимой проверки новой версии на момент заморозки нет (лист Р4-V идёт параллельно); числа — отчёты команды"]}


def _read(p: Path) -> list:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def accepted_42(docs: Path, h: int, sid: str, kl: str) -> bool:
    """Решение (42) о принятии простой версии: NI_FIX.csv, шаг лестницы T1S или строка таблицы US; версии S2 — отчёты листов S2 (`fix_h_s2.accepted`)."""
    if sid.startswith(("T1S2.", "T2S2.", "T3S2.")):
        return S2.accepted(docs, h, sid)
    if sid.startswith("T1S4."):
        return S4.accepted(docs, h, sid)
    if sid.startswith(("T1S5.", "T2S3.", "T2S4.", "T3S3.")):  # R8: решения листов S5, S3, S4, L5
        return S8.accepted(docs, h, sid)
    if sid.startswith(("T1c10.", "T1S7.", "T2S5.", "T3S4.")):  # R9: решения листов C10, S7, S5, S4
        return S9.accepted(docs, h, sid)
    if sid.startswith("UPR8."):  # R12: упрощения UPR8 (решения клеток `UPR8/decisions_*.json`)
        return S12.accepted(docs, h, sid)
    if sid.startswith("UPR10."):  # R13: упрощение UPR10 (решение клетки `UPR10/decisions_LG22.json`)
        return S13.accepted(docs, h, sid)
    if sid.startswith("UPR11."):  # R13: упрощение HAR-J h1 и h5 (решения клеток `UPR11/decisions_*.json`)
        return S14.accepted(docs, h, sid)
    ni =docs / "STAT/NI_FIX.csv"
    if ni.exists() and any(r["h"] == str(h) and r["simple_id"] == sid and r["simple_kl"] == kl and r["accepted"] == "да" for r in _read(ni)):
        return True
    if sid.startswith("T1S.") and (docs / "T1/S/decision.json").exists():
        steps = json.loads((docs / "T1/S/decision.json").read_text(encoding="utf-8")).get(f"h{h}", {}).get("steps", [])
        return any(s.get("cand") == sid.split(".")[1] and s.get("passed") is True for s in steps)
    if sid.startswith("US.") and (docs / "U/S/S_DEV.md").exists():
        return any(ln.startswith(f"| {sid} |") and "принята (а и б)" in ln for ln in (docs / "U/S/S_DEV.md").read_text(encoding="utf-8").splitlines())
    return False


def _t1s_s1(h: int):
    """T1S.S1 + КЛ1 (только h = 1: ряд full есть). Сырой ряд full = f / c (c — множитель КЛ1 в файле ряда)."""
    import pandas as pd  # noqa: PLC0415

    from ..kal import evalu  # noqa: PLC0415
    from ..t1s import s_spec as T  # noqa: PLC0415

    files = [T.series_path("S1", "KL0", "dev", h), T.series_path("S1", "KL1", "dev", h), T.series_path("S1", "KL1", "full", h)]
    cal = pd.read_parquet(files[2])
    L = evalu.pair_L([cal.assign(f=cal["f"] / cal["c"])[KEYS]], [cal[KEYS]])
    return {w: evalu.check(L, h, w) for w in ("dev", "full")}, files, 4, "пересчёт из ряда T1s.S1.KL1.full.h1 (сырой f = f / c)"


def _us_l4(h: int):
    """US.L4 + КЛ1: три зерна h = 5, КЛ1 — `kal.calc` на закрытых парах (как `us.sel`)."""
    from ..us import sel, spec as U  # noqa: PLC0415

    return {w: sel.m17_pair("L4", "KL1", w) for w in ("dev", "full")}, U.paths("L4"), 23, "пересчёт из рядов Us.L4.h5.s42-44 (КЛ1 по закрытым парам, kal.calc)"


NEW = {("T1S.S1", 1): _t1s_s1, ("US.L4", 5): _us_l4} | S2.NEW | S4.NEW | S8.NEW | S9.NEW | S12.NEW | S13.NEW | S14.NEW  # S14.NEW — UPR11 (R13, HAR-J h1 и h5); S13.NEW — UPR10 (R13); S2.NEW — версии упрощения S2 (Р5-FIXV), S4.NEW — HAR-J со скачками (Р5-FIXR6), S8.NEW — упрощения R8, S9.NEW — версии R9 (HAR-J C10 и S7, XGBoost S5, LightGBM S4), S12.NEW — упрощения UPR8 (R12); результат 5 элементов: ..., n, src, extra
RELEASE = 14  # номер выпуска FIX (R14 — простая / рекомендованная HAR-J h5 `UPR11.HJ5.S1` вместо C1 по (141), C1 — отдельная строка «минимальная, коэффициенты фиксированы», остальное как в R13; R13 — простая / рекомендованная LightGBM h22 `UPR10.LG22.T400` по (136), роли и версии остальных как в R12, `t2019` в цепочке выпуска; R12 — простые / рекомендованные версии самостоятельных моделей из UPR8 и простая версия гибрида `hybrid.simple` у всех h по правилу (134) из абляции T4/ABL, точные и канал гибрида как в R11; R11 — канал гибрида h1 = HGT цикла 12, простые версии гибрида h5 = F5s и h22 = HS22ss в блоке `hybrid.simple`, остальное как в R10, (131); R10 — канал гибрида h1 = HG цикла 10, самостоятельные версии как в R9, (125); R9 — HAR-J J1b h22 и E2P6 h5, XGBoost S5, LightGBM S4, канал гибрида C9 на h5 и h22; R4 — первое переиздание Р4-FIX, R4B, R5 — Р5-FIXV, R6 — HAR-J со скачками, R7 — канал гибрида h5 = C7 ANC, R8 — упрощения S5, S3, S4, L5 и канал гибрида C8 на трёх h); пишется в манифест, от него суффикс id T2019 (105)


def build_new(team: str, h: int, r: dict) -> dict | None:
    fn = NEW.get((r["series_id"], h))
    if fn is None:
        return None
    d, files, n, src, *ex = fn(h)
    ex = ex[0] if ex else {}
    nm = {}
    for w in ("dev", "full"):
        nm |= {f"m17_{w}_raw": d[w]["M17_KL0"], f"d1_{w}_raw": d[w]["D1_KL0"], f"m17_{w}": d[w]["M17"], f"d1_{w}": d[w]["D1"]}
    pr = [f"нет файла ряда {frz.rel(p)}" for p in files if not Path(p).exists()]
    return {"team": team, "model": r["model"], "h": h, "role": r["role"], "series_id": r["series_id"], "n_inputs": float(n), "kl": r["kl"],
            "m17_full_raw": nm["m17_full_raw"], "m17_full_cal": nm["m17_full"], "m17_dev": nm["m17_dev"], "d1_dev": nm["d1_dev"], "d1_full": nm["d1_full"],
            "recommended": False, "numbers": nm, "numbers_source": src, "series": {frz.rel(p): frz.sha_of(p) for p in files if Path(p).exists()},
            "verify": S2.verify(r["series_id"]) if r["series_id"] in S2.VERIFIED else S4.verify(r["series_id"]) if r["series_id"].startswith("T1S4.") else S8.verify(r["series_id"]) if r["series_id"] in S8.IDS else S9.verify(r["series_id"]) if r["series_id"] in S9.IDS else S12.verify(r["series_id"]) if r["series_id"] in S12.IDS else S13.verify(r["series_id"]) if r["series_id"] in S13.IDS else S14.verify(r["series_id"]) if r["series_id"] in S14.IDS else {"raw": PENDING, "kl": PENDING, "required": PENDING},
            "problems": pr} | ex


def _roles(vs: list) -> None:
    """Роли по решению владельца: точная / простейшая / рекомендованная; без отдельной простой версии простейшая — точная."""
    for v in vs:
        simple_exists = any(x["role"] == "simple" and x["model"] == v["model"] for x in vs)
        r = []
        if v["role"] == "exact":
            r = ["exact"] + ([] if simple_exists else ["simplest"])
        elif v["role"] == "simple":
            r = ["simplest"]
        v["r4"]["roles"] = r + (["recommended"] if r and v["recommended"] else [])


def _most_accurate_gate(team: str, h: int, vs: list) -> list:
    """(59), (92) п. 1, (126): роль «точная» — у версии с наименьшим М17 dev среди версий той же модели (HAR-C — отдельная модель); версия без числа dev не сравнивается.
    Исключений нет: метка «(92) п. 3» снята в выпуске R10, прежняя точная идёт отдельной строкой «extra:прежняя точная».
    Исходная полная, если она не наиболее точная, обязана идти справочной строкой («extra:справочно: исходная полная»)."""
    bl = []
    for m in sorted({v["model"] for v in vs}):
        mine = [v for v in vs if v["model"] == m and (v.get("numbers") or {}).get("m17_dev") is not None]
        exact = [v for v in mine if v["role"] == "exact"]
        if not mine or not exact:
            continue
        best = min(mine, key=lambda v: v["numbers"]["m17_dev"])
        if exact[0]["numbers"]["m17_dev"] > best["numbers"]["m17_dev"] + 1e-12:
            bl.append(f"{team}: {m} h{h}: роль «точная» у {exact[0]['series_id']} + {exact[0]['kl']} (М17 dev {exact[0]['numbers']['m17_dev']:.6f}), "
                      f"наиболее точная — {best['series_id']} + {best['kl']} ({best['numbers']['m17_dev']:.6f}) (59)")
    return bl


def _validate(team: str, h: int, vs: list, docs: Path) -> list:
    bl = []
    for m in sorted({v["model"] for v in vs}):
        recs = [v for v in vs if v["model"] == m and v["recommended"]]
        if len(recs) != 1:
            bl.append(f"{team}: {m} h{h}: рекомендованных версий {len(recs)}, нужна одна")
    bl += _most_accurate_gate(team, h, vs)
    for v in vs:
        if v["recommended"] and v["role"] == "simple" and not accepted_42(docs, h, v["series_id"], v["kl"]):
            bl.append(f"{team}: рекомендованная простая {v['series_id']} + {v['kl']} h{h}: нет принятого решения (42) (NI_FIX / S_DEV)")
        if v["recommended"]:
            bl += [f"{team}: рекомендованная {v['series_id']} + {v['kl']}: {x}" for x in v["problems"]]
            st = ((v.get("verify") or {}).get("required") or {}).get("status")
            if v["series_id"] in S9.IDS + S12.IDS + S13.IDS + S14.IDS and st not in ("воспроизведено", "с замечаниями"):  # R9 (Р7-R9): без вердикта проверки в реестре версия не включается
                bl.append(f"{team}: рекомендованная {v['series_id']} + {v['kl']} h{h}: нет вердикта «воспроизведено» / «с замечаниями» в реестре ({st})")
    return bl


def apply(h: int, pl: dict, docs: Path | None = None) -> dict:
    docs = Path(docs) if docs else S.DOCS
    p = docs / SPEC
    rows = [r for r in S15.overlay(S13.overlay(S12.overlay(_read(p), docs), docs), docs) if int(r["h"]) == h] if p.exists() else []  # R12: наложение FIX_R12_SPEC.csv (роли упрощений UPR8, (134)); R13: FIX_R13_SPEC.csv (UPR10, (136))
    for team, tp in pl["teams"].items():
        mine = [r for r in rows if r["team"] == team]
        if not mine:
            continue
        vs, bl = [], []
        for r in mine:
            old = next((v for v in tp["versions"] if (v["series_id"], v["kl"]) == (r["series_id"], r["kl"])), None) if r["source"] == "old" else build_new(team, h, r)
            if old is None:
                bl.append(f"{team}: {r['series_id']} + {r['kl']} h{h}: версии из FIX_R4_SPEC нет в источниках")
                continue
            vs.append(copy.deepcopy(old) | {"role": r["role"], "model": r["model"], "recommended": r["rec"] == "да", "r4": {"decision": r["decision"]}})
        S2.extend_series(h, vs)
        _roles(vs)
        tp["versions"], tp["blockers"] = vs, bl + _validate(team, h, vs, docs)
    return pl
