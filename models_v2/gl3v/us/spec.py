"""Р4-T23S, часть 1: проверка простоты h5 (XGBoost, LightGBM). Перечень кандидатов, пути рядов, регистрация и ключи.

Карточка `docs/otchety/gl3v/U/S/S_CARD.md` (до регистрации и счёта). Цепочка идёт от простого к более простому до первого не прошедшего (50).
Закрытые `t2/*`, `t3/*`, `t3c5/*`, `t3c6/*`, `kal/*`, `stat/*` только импортируются.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import reestr

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT = ROOT / "docs/otchety/gl3v/U/S", ROOT / "data/regen/gl3v/U"
CARD, H, SEEDS = DOC / "S_CARD.md", 5, (42, 43, 44)
YEARS = tuple(range(2017, 2026))  # 2026 не оценивается
CHAIN = {"LGB": ("L1", "L2", "L3", "L4", "L5"), "XGB": ("X1", "X2", "X3", "X4")}  # L4, L5 — продление `S_CARD_ADD1.md` (28.11, до счёта L4)
BASE = {"LGB": "U5", "XGB": "Kv"}  # рекомендованная простая сейчас (КЛ1 задана выбором KAL3)
VARIANTS = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # КЛ5 нет (карточка §2)
# id -> (семья, пояснение, деление листьев | (потолок деревьев, глубина))
CAND = {"L1": ("LGB", "листьев вдвое меньше (цикл 6, `T3c6.U5s`)", 2), "L2": ("LGB", "листьев вчетверо меньше", 4),
        "L3": ("LGB", "листьев в восемь раз меньше", 8), "L4": ("LGB", "листьев в 16 раз меньше", 16), "L5": ("LGB", "два листа (пни)", 64), "X1": ("XGB", "потолок деревьев 50", (50, 6)),
        "X2": ("XGB", "X1 + глубина 3", (50, 3)), "X3": ("XGB", "X2 + глубина 2", (50, 2)), "X4": ("XGB", "X3 + глубина 1", (50, 1))}
PATHS = {"U5": ROOT / "data/regen/gl3v/T3/T3c5.U5.full.h5.s{s}.parquet", "L1": ROOT / "data/regen/gl3v/T3/T3c6.U5s.full.h5.s{s}.parquet",
         "Kv": OUT / "T2U.Kv.r2_h5_s{s}.parquet"}
EXACT = {"LGB": ("T3-FULL", "KL4"), "XGB": ("T2-FULL.r2", "KL4")}  # справочно: исходная точная версия
LABEL = {"U5": "T3c5.U5", "Kv": "T2U.Kv.r2", "L1": "T3c6.U5s"}
GOAL = {"LGB": 0.800, "XGB": 0.930}


def series_id(k: str) -> str:
    return LABEL.get(k, f"US.{k}")


def paths(k: str) -> list:
    t = PATHS.get(k, OUT / f"Us.{k}.h5.s{{s}}.parquet")
    return [Path(str(t).format(s=s)) for s in SEEDS]


def sha_files(files) -> str:
    return hashlib.sha256(b"".join(Path(f).name.encode() + Path(f).read_bytes() for f in sorted(files))).hexdigest()


def code_sha(fam: str) -> str:
    """sha кода расчёта ряда: модули us и движок семьи (steps / eng)."""
    me = Path(__file__).parent
    mods = [me / "spec.py", me / ("xgbc.py" if fam == "XGB" else "lgbc.py")]
    if fam == "XGB":
        from models_v2.gl3v.t2 import steps
        return hashlib.sha256((sha_files(mods) + steps.code_sha()).encode()).hexdigest()
    from models_v2.gl3v.t3 import eng
    return hashlib.sha256((sha_files(mods) + eng.code_sha(eng.__file__)).encode()).hexdigest()


def params_sha(k: str) -> str:
    return hashlib.sha256(json.dumps({"id": k, "cand": CAND[k], "h": H, "seeds": SEEDS, "years": YEARS, "base": BASE[CAND[k][0]]},
                                     sort_keys=True, default=str).encode()).hexdigest()


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    me = Path(__file__).parent
    return hashlib.sha256((kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")) + sha_files([me / "spec.py", me / "sel.py"])).encode()).hexdigest()


def cal_params_sha(k: str, v: str) -> str:
    return hashlib.sha256(json.dumps({"series": series_id(k), "variant": v, "rule": "(24)", "h": H, "card": sha_files([CARD])}, sort_keys=True).encode()).hexdigest()


def pairs_of(k: str) -> list:
    """Пары регистрации кандидата: ряд (кроме L1 — он зарегистрирован циклом 6) и шесть вариантов калибровки."""
    fam = CAND[k][0]
    out = [] if k == "L1" else [(f"US.{k}", "full", code_sha(fam), params_sha(k), f"{CAND[k][1]}; ряд кандидата, h5, 3 зерна, 2017–2025")]
    return out + [(f"US.{k}.{v}", "full", cal_code_sha(), cal_params_sha(k, v), f"калибровка {v} на собственном ряде {series_id(k)} (37)") for v in VARIANTS]


def register(k: str) -> int:
    """Регистрация до счёта; повтор — не ошибка. Возвращает число новых строк."""
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    todo = ([("US.CARD", "dev", sha_files([CARD]), sha_files([CARD]), "карточка проверки простоты h5; не конфигурация")] if ("US.CARD", "5") not in have else [])
    n = 0
    for i, sc, c, p, note in todo + pairs_of(k):
        if (i, str(H)) not in have:
            reestr.register(i, "T2" if CAND[k][0] == "XGB" else "T3", "S", sc, c, p, note, h=H)
            n += 1
    return n


def registered(k: str) -> None:
    """Расчёт ряда k разрешён только по зарегистрированной паре с тем же ключом и кодом (L1 — зарегистрирован циклом 6)."""
    r = [x for x in reestr.read() if x["kind"] == "reg" and x["id"] == f"US.{k}" and x["h"] == str(H)]
    if not r or r[0]["params_sha"] != params_sha(k) or r[0]["code_sha"] != code_sha(CAND[k][0]):
        raise SystemExit(f"US.{k}: не зарегистрирован, ключ или код не совпал — расчёт не начат")
