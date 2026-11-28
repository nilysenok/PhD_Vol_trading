"""Р5-SIMPLGB: кандидаты упрощения LightGBM h5 — состав, спецификации, ключи, регистрация.

Карточка `docs/otchety/gl3v/T3/S2/S2_CARD.md` (до регистрации и счёта). Состав групп признаков зафиксирован в карточке по смыслу;
код читает его из карточки (`groups_from_card`), а не из данных. Закрытые `t3/*`, `t3c5/*`, `us/*`, `kal/*` только импортируются.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from models_v2.gl3v.common import reestr

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/S2", ROOT / "data/regen/gl3v/T3"
CARD, DECISIONS = DOC / "S2_CARD.md", DOC / "S2_DECISIONS.json"
H, SEEDS, GOAL = 5, (42, 43, 44), 0.800
DEV_YEARS, FULL_ADD_YEARS = tuple(range(2017, 2022)), tuple(range(2022, 2026))
VARIANTS = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # КЛ5 нет (карточка §4)
BASE_ID, BASE_KL = "L4", "KL1"  # US.L4 + КЛ1 — наиболее точная корректная на момент карточки (59)
# (id, измерение, значение): порядок = порядок проверки (карточка §3); значение — то, что меняется поверх накопленного состояния
CHAIN = (("KL0", "cal", None), ("F12", "feat", "G12"), ("F8", "feat", "G8"), ("F5", "feat", "G5"), ("T100", "trees", 100), ("T50", "trees", 50),
         ("M250", "mcs", 250), ("M1000", "mcs", 1000), ("H1", "hp", "common"), ("R2", "retr", 2), ("R4", "retr", 4))
DIMS = ("cal", "feat", "trees", "mcs", "hp", "retr")
START = {"feat": None, "trees": None, "mcs": None, "hp": None, "retr": 1}  # состояние L4: 23 признака, HP по годам, переобучение каждый год


def groups_from_card() -> dict:
    """{'G5': [...], 'G8': [...], 'G12': [...]} из строк карточки вида «`G8 = a, b, c`»."""
    out = {}
    for m in re.finditer(r"^`(G\d+) = ([a-z0-9_, ]+)`$", CARD.read_text(), re.M):
        out[m.group(1)] = [x.strip() for x in m.group(2).split(",")]
    return out


def sha_files(files) -> str:
    return hashlib.sha256(b"".join(Path(f).name.encode() + Path(f).read_bytes() for f in sorted(files))).hexdigest()


def code_sha() -> str:
    from models_v2.gl3v.t3 import eng
    me = Path(__file__).parent
    return hashlib.sha256((sha_files([me / "spec.py", me / "fit.py"]) + eng.code_sha(eng.__file__)).encode()).hexdigest()


def series_id(k: str, stage: str = "dev") -> str:
    return "US.L4" if k == BASE_ID else (f"T3S2.{k}" if stage == "dev" else f"T3S2.{k}.full")


def paths(k: str, stage: str) -> list:
    """Файлы ряда по зёрнам: dev — шаги 2017–2021, full — шаги 2022–2025 (добавка); для базы — готовые ряды `Us.L4` (все годы)."""
    if k == BASE_ID:
        return [ROOT / f"data/regen/gl3v/U/Us.L4.h5.s{s}.parquet" for s in SEEDS]
    return [OUT / f"{series_id(k, stage)}.h{H}.s{s}.parquet" for s in SEEDS]


def spec_of(state: dict) -> tuple:
    """(спецификация LightGBM, имена признаков | None = 23, расписание переобучения R) для состояния; L4 = START."""
    from models_v2.gl3v.us import lgbc
    spec = json.loads(json.dumps(lgbc.spec_of("L4")))
    hy = spec["hp_by_year"]
    if state["hp"] == "common":
        common = json.loads(json.dumps(hy["2022"]))
        spec["hp_by_year"] = hy = {str(y): json.loads(json.dumps(common)) for y in range(2017, 2027)}
    if state["mcs"]:
        spec["hp"]["min_child_samples"] = int(state["mcs"])
        for e in hy.values():
            e["min_child_samples"] = int(state["mcs"])
    if state["trees"]:
        spec["hp"]["n_estimators"] = int(state["trees"])
    names = groups_from_card()[state["feat"]] if state["feat"] else None
    return spec, names, int(state["retr"])


def params_sha(k: str, state: dict, stage: str) -> str:
    spec, names, retr = spec_of(state)
    body = {"id": k, "stage": stage, "spec": spec, "names": names, "retrain": retr, "h": H, "seeds": SEEDS, "base": f"{BASE_ID}+{BASE_KL}", "card": sha_files([CARD])}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return hashlib.sha256((kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")) + sha_files([Path(__file__).parent / "spec.py", Path(__file__).parent / "sel.py"])).encode()).hexdigest()


def cal_params_sha(k: str, v: str, state: dict) -> str:
    return hashlib.sha256(json.dumps({"series": series_id(k), "variant": v, "rule": "(24)", "h": H, "card": sha_files([CARD]), "params": params_sha(k, state, "dev")}, sort_keys=True).encode()).hexdigest()


def state_dict(extra: dict | None = None) -> dict:
    return {**START, **(extra or {})}


def pairs_of(k: str, state: dict, stage: str) -> list:
    """Пары регистрации: dev — ряд и шесть калибровок (для KL0 — одна строка оценки); full — ряд добавки."""
    if k == "KL0":
        return [("T3S2.KL0", "dev", code_sha(), params_sha("KL0", state, "dev"), "оценка ряда US.L4 без калибровки против US.L4 + КЛ1; нового ряда нет")]
    if stage == "full":
        return [(f"T3S2.{k}.full", "full", code_sha(), params_sha(k, state, "full"), f"шаги 2022–2025 принятого кандидата {k}")]
    out = [(f"T3S2.{k}", "dev", code_sha(), params_sha(k, state, "dev"), f"кандидат {k}; ряд dev 2017–2021, 3 зерна")]
    return out + [(f"T3S2.{k}.{v}", "dev", cal_code_sha(), cal_params_sha(k, v, state), f"калибровка {v} на собственном ряде {series_id(k)} (37)") for v in VARIANTS]


def register(k: str, state: dict, stage: str = "dev") -> int:
    """Регистрация до счёта; повтор — не ошибка. Карточка регистрируется первой. Возвращает число новых строк."""
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    card = sha_files([CARD])
    todo = [] if ("T3S2.CARD", str(H)) in have else [("T3S2.CARD", "dev", card, card, "карточка упрощения LightGBM h5 (Ж-316); не конфигурация")]
    n = 0
    for i, sc, c, p, note in todo + pairs_of(k, state, stage):
        if (i, str(H)) not in have:
            reestr.register(i, "T3", "S2", sc, c, p, note, h=H)
            n += 1
    return n


def registered(k: str, state: dict, stage: str) -> None:
    """Расчёт ряда разрешён только по зарегистрированной паре с тем же ключом и кодом."""
    i = series_id(k, stage)
    r = [x for x in reestr.read() if x["kind"] == "reg" and x["id"] == i and x["h"] == str(H)]
    if not r or r[0]["params_sha"] != params_sha(k, state, stage) or r[0]["code_sha"] != code_sha():
        raise SystemExit(f"{i}: не зарегистрирован, ключ или код не совпал — расчёт не начат")
