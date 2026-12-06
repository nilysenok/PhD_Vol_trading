"""HARJ-ITOG2: сведения об отборе для текстов пакетов версий — только чтение файлов `docs/plany/harj/CENTR/` (пакет `harj_centr` и каталог `CENTR/` не правятся и не импортируются): роль версии, соседи, счётчики кругов, число клеток с D ≤ 1,5 %.
Роль версии (кандидат по правилу, вторая клетка) — константа ниже со ссылкой на карточки кругов; неизвестная версия получает общую пометку «не базовая». Числа текстов берутся из файлов, не вписываются руками."""
from __future__ import annotations

import json
import re

import pandas as pd

from models_v2.gl3v.harj_pod import pd_metr as PM

from . import i2_spec as S

CENTR = S.ROOT / "docs/plany/harj/CENTR"
BASE_CELL = "K12.L6250.J1-5.W66.U100"  # K11.Jl15 в нумерации кругов центрирования (`CENTR/K12/KARTOCHKA.md`)
SELECTION_ROUNDS = (12, 13, 14)  # круги отбора: карточки `CENTR/K12…K14/KARTOCHKA.md`, раздел «Правило»
NEIGHBOUR_ROUNDS = (15, 16)  # круги «соседи, без выбора»: карточки `CENTR/K15/`, `K16/KARTOCHKA.md`, раздел «Правило»
BASE = "K14.L6250.J5-6-8-10-12.W62.U125"  # базовая с 06.12.2026 22:31 (решение владельца, блок 11); короткое имя в текстах — K14.W62
CANDIDATE = BASE  # прежнее имя константы (до решения владельца версия называлась кандидатом)
OLD_BASE = S.SEL_ID  # K11.Jl15 — прежняя базовая (до 06.12.2026), строка сравнения
SECOND = "K15.L6250.J1-5-6-8-10-12.W62.U125"
BASE_SHORT = "K14.W62"
ROLES = {BASE: ("базовая", "SOSEDI_KANDIDAT"), SECOND: ("вторая клетка", "SOSEDI_KANDIDAT2"), OLD_BASE: ("прежняя базовая", "SOSEDI_BAZOVAYA")}
BASELINE_NEIGHBOURS = "SOSEDI_BAZOVAYA"
BASE_DECISION = "решение владельца 06.12.2026, блок 11"
BASE_STATUS = f"базовая ({BASE_DECISION})"


def role(vid: str):
    """'базовая' (K14, с 06.12.2026) | 'прежняя базовая' (K11.Jl15, строка сравнения) | 'вторая клетка' | 'версия' (роль не названа)."""
    return ROLES.get(vid, ("версия", None))[0]


def round_of(vid: str):
    m = re.match(r"K(\d+)\.", vid)
    return int(m[1]) if m else None


def read_csv(rel: str):
    """CSV из `CENTR/` (строки с `#` — шапка); нет файла — None."""
    p = CENTR / rel
    return pd.read_csv(p, comment="#") if p.exists() else None


def stupeni(vid: str):
    """Строка клетки в `CENTR/K{круг}/STUPENI.csv` (dict) или None."""
    n = round_of(vid)
    d = read_csv(f"K{n}/STUPENI.csv") if n else None
    if d is None or not (d["id"] == vid).any():
        return None
    return d[d["id"] == vid].iloc[0].to_dict()


def period_b(vid: str):
    """Строки клетки в `CENTR/K{круг}/PERIOD_B.csv` (кадр, три горизонта) или None."""
    n = round_of(vid)
    d = read_csv(f"K{n}/PERIOD_B.csv") if n else None
    return d[d["id"] == vid].reset_index(drop=True) if d is not None and (d["id"] == vid).any() else None


def neighbours(name: str):
    """{'n': число соседей, 'poschitano': сколько посчитано, 'v2': в ±2 %, 'v3': в ±3 %} по `CENTR/{name}.csv` (строка 0 — сама клетка, не сосед); нет файла — None."""
    d = read_csv(f"{name}.csv")
    if d is None:
        return None
    nb = d[d["nomer"] > 0]
    ok = nb[nb["poschitano"].astype(bool)]
    return {"n": int(len(nb)), "poschitano": int(len(ok)), "v2": int(ok["v_2"].astype(bool).sum()), "v3": int(ok["v_3"].astype(bool).sum())}


def neighbours_of(vid: str):
    name = ROLES.get(vid, (None, None))[1]
    return neighbours(name) if name else None


def counters() -> dict:
    """Счётчики из `CENTR/SCHET.json`: клеток кругов отбора, кругов всего (11 + круги 12 и далее), просмотров full и актов теста 2019 после круга 14 и итогом, из них без новой информации; клеток с D ≤ 1,5 % в кругах отбора."""
    p = CENTR / "SCHET.json"
    if not p.exists():
        return {}
    k = json.loads(p.read_text(encoding="utf-8"))["krugi"]
    sel, last = [str(r) for r in SELECTION_ROUNDS], str(max(int(x) for x in k))
    out = {"cells_selection": sum(k[r]["full_v_kruge"] // len(S.HORIZONS) for r in sel), "rounds": S.KRUG + len(k), "full_14": k[sel[-1]]["full_nakopl"], "t2019_14": k[sel[-1]]["t2019_nakopl"],
           "full": k[last]["full_nakopl"], "t2019": k[last]["t2019_nakopl"], "t2019_no_info": k[last]["t2019_bez_novoj_informacii_nakopl"]}
    d = [read_csv(f"K{r}/STUPENI.csv") for r in SELECTION_ROUNDS]
    if all(x is not None for x in d):
        out["le_1_5"] = int(sum((x["D_%"] <= 1.5 + PM.EPS_BAND).sum() for x in d))
        out["cells_in_files"] = int(sum(len(x) for x in d))
    return out


def pc(x: float, n: int = 2) -> str:
    """Процент с запятой (текст для владельца): 1.4282 → «1,43»."""
    return f"{x:.{n}f}".replace(".", ",")


def share(nb) -> str:
    """«2 из 15 в ±2 %, 4 из 15 в ±3 %» или «соседи не посчитаны»."""
    if not nb:
        return "доли соседей не посчитаны (файла соседей нет)"
    return f"в ±2 % — {nb['v2']} из {nb['poschitano']}, в ±3 % — {nb['v3']} из {nb['poschitano']}"
