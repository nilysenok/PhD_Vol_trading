"""Р5-SIMPXGB: перечень ступеней упрощения XGBoost h5 и h22, пути рядов, ключи и регистрация (карточка `T2/S2/S2_CARD.md`).

Лестницы по измерениям (50), комбинация (карточка §3). Закрытые `t2/*`, `kal/*`, `stat/*` только импортируются.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from models_v2.gl3v.common import data, reestr

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT, SRC = ROOT / "docs/otchety/gl3v/T2/S2", ROOT / "data/regen/gl3v/U/T2S2", ROOT / "data/regen/gl3v/U"
CARD, HS, SEEDS, YEARS = DOC / "S2_CARD.md", (5, 22), (42, 43, 44), tuple(range(2017, 2026))
VARIANTS = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # КЛ5 нет (карточка §1)
GOAL = {5: 0.930, 22: 1.100}
BASE_KL = {5: "KL1", 22: "KL0"}  # выбор КЛ базы — `STAT/NI_FIX.csv`
BASE_LABEL = {5: "T2U.Kv.r2", 22: "T2U.Kv"}
BASE_PATH = {5: str(SRC / "T2U.Kv.r2_h5_s{s}.parquet"), 22: str(SRC / "T2U.Kv_h22_s{s}.parquet")}
DIMS = ("FEAT", "DEPTH", "TREES", "GP", "REFIT")  # порядок — при равенстве потерь в комбинации (карточка §3)
J = data.JUMP_COLS
COLS = {"F8": data.HARJ_D0, "F7": [c for c in data.HARJ_D0 if c != "jump_annualized"], "F4": ["rv_d0", "rv_w0", "rv_m0", "jump"], "F3": ["rv_d0", "rv_w0", "rv_m0"], "F1": ["rv_m0"]}  # F1 — продление `S2_CARD_ADD1.md`


@dataclass(frozen=True)
class Cfg:
    """Спецификация модели: входы, глубина, потолок деревьев ES, фиксированное число деревьев (без ES), период переобучения в годах."""
    h: int
    cols: str = "F8"
    depth: int = 6
    cap: int = 1000
    fixed: int | None = None
    refit: int = 1


BASE = {5: Cfg(5), 22: Cfg(22, depth=12, cap=51)}
# h -> id -> (измерение, пояснение, изменения относительно базы); порядок ключей внутри измерения = лестница
CAND = {5: {"F7": ("FEAT", "7 входов: без `jump_annualized` (дубль скачка в годовых единицах)", {"cols": "F7"}),
            "F4": ("FEAT", "4 входа: RV дня, недели, месяца и скачок дня", {"cols": "F4"}),
            "F3": ("FEAT", "3 входа: RV дня, недели, месяца (HAR-RV)", {"cols": "F3"}),
            "D4": ("DEPTH", "глубина 4", {"depth": 4}), "D3": ("DEPTH", "глубина 3", {"depth": 3}), "D2": ("DEPTH", "глубина 2", {"depth": 2}),
            "D1": ("DEPTH", "глубина 1 (аддитивные пни; продление ADD1)", {"depth": 1}),
            "T80": ("TREES", "потолок ES 80 деревьев", {"cap": 80}), "T65": ("TREES", "потолок ES 65 деревьев", {"cap": 65}),
            "G100": ("GP", "100 деревьев для всех лет, без ES, обучение на всех закрытых парах", {"fixed": 100}),
            "R2": ("REFIT", "переобучение раз в 2 года", {"refit": 2}), "R3": ("REFIT", "переобучение раз в 3 года", {"refit": 3})},
        22: {"F7": ("FEAT", "7 входов: без `jump_annualized`", {"cols": "F7"}), "F4": ("FEAT", "4 входа: RV дня, недели, месяца и скачок дня", {"cols": "F4"}),
             "F3": ("FEAT", "3 входа: HAR-RV", {"cols": "F3"}),
             "F1": ("FEAT", "1 вход: `rv_m0` — RV окна 22 дня (продление ADD1)", {"cols": "F1"}),
             "D6": ("DEPTH", "глубина 6 вместо 12", {"depth": 6}), "D4": ("DEPTH", "глубина 4", {"depth": 4}), "D3": ("DEPTH", "глубина 3", {"depth": 3}),
             "T40": ("TREES", "потолок ES 40 деревьев", {"cap": 40}), "T30": ("TREES", "потолок ES 30 деревьев", {"cap": 30}),
             "G51": ("GP", "51 дерево для всех лет, без ES, обучение на всех закрытых парах", {"fixed": 51}),
             "R2": ("REFIT", "переобучение раз в 2 года", {"refit": 2}), "R3": ("REFIT", "переобучение раз в 3 года (продление ADD1)", {"refit": 3})}}


def ladder(h: int, dim: str) -> list:
    return [k for k, v in CAND[h].items() if v[0] == dim]


def cfg_of(h: int, k: str) -> Cfg:
    return replace(BASE[h], **CAND[h][k][2])


def combo_cfg(h: int, tips: dict) -> Cfg:
    """Комбинация вершин лестниц (карточка §3); `tips`: измерение → id вершины. GP отключает ES: деревьев = потолок TREES, иначе значение GP."""
    ch = {}
    for d, k in tips.items():
        ch.update(CAND[h][k][2])
    if "GP" in tips:
        ch["fixed"] = ch["cap"] if "TREES" in tips else CAND[h][tips["GP"]][2]["fixed"]
        ch.pop("cap", None)
    return replace(BASE[h], **ch)


def series_id(k: str, h: int) -> str:
    return BASE_LABEL[h] if k == "B" else f"T2S2.{k}"


def paths(k: str, h: int) -> list:
    t = BASE_PATH[h] if k == "B" else str(OUT / f"{k}_h{h}_s{{s}}.parquet")
    return [Path(t.format(s=s)) for s in SEEDS]


def sha_files(files) -> str:
    return hashlib.sha256(b"".join(Path(f).name.encode() + Path(f).read_bytes() for f in sorted(files))).hexdigest()


def code_sha() -> str:
    from models_v2.gl3v.t2 import steps
    return hashlib.sha256((sha_files([Path(__file__).parent / "calc.py"]) + steps.code_sha()).encode()).hexdigest()


def params_sha(k: str, cfg: Cfg) -> str:
    return hashlib.sha256(json.dumps({"id": k, "cfg": asdict(cfg), "seeds": SEEDS, "years": YEARS, "base": BASE_LABEL[cfg.h]}, sort_keys=True).encode()).hexdigest()


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return hashlib.sha256((kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")) + sha_files([Path(__file__).parent / "sel.py"])).encode()).hexdigest()


def cal_params_sha(k: str, h: int, v: str) -> str:
    return hashlib.sha256(json.dumps({"series": series_id(k, h), "variant": v, "rule": "(24)", "h": h, "card": sha_files([CARD])}, sort_keys=True).encode()).hexdigest()


def pairs_of(k: str, cfg: Cfg, desc: str) -> list:
    h = cfg.h
    return [(f"T2S2.{k}", code_sha(), params_sha(k, cfg), f"{desc}; ряд ступени, h{h}, 3 зерна, 2017–2025")] + \
           [(f"T2S2.{k}.{v}", cal_code_sha(), cal_params_sha(k, h, v), f"калибровка {v} на собственном ряде {series_id(k, h)} (37)") for v in VARIANTS]


def register(k: str, cfg: Cfg, desc: str) -> int:
    """Регистрация ступени до счёта; повтор — не ошибка. Возвращает число новых строк."""
    h = cfg.h
    have = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    cs = sha_files([CARD])
    todo = [("T2S2.CARD", cs, cs, "карточка упрощения XGBoost h5/h22; не конфигурация")] if ("T2S2.CARD", "5") not in have else []
    n = 0
    for i, c, p, note in todo + pairs_of(k, cfg, desc):
        hh = 5 if i == "T2S2.CARD" else h
        if (i, str(hh)) not in have:
            reestr.register(i, "T2", "S2", "dev" if i == "T2S2.CARD" else "full", c, p, note, h=hh)
            n += 1
    return n


def registered(k: str, cfg: Cfg) -> None:
    """Расчёт ряда разрешён только по зарегистрированной паре с тем же ключом и кодом."""
    r = [x for x in reestr.read() if x["kind"] == "reg" and x["id"] == f"T2S2.{k}" and x["h"] == str(cfg.h)]
    if not r or r[0]["params_sha"] != params_sha(k, cfg) or r[0]["code_sha"] != code_sha():
        raise SystemExit(f"T2S2.{k} h{cfg.h}: не зарегистрирован, ключ или код не совпал — расчёт не начат")
