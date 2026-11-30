"""T3, цикл C12 (Р7-L12), LightGBM h = 22 и h = 1: набор признаков (23 собственных и группы) и калибровка уровня с рамками и ограничением скорости (КЛБ, КЛБ4).
Ступени, пути, ключи (Д5), регистрация до счёта.

Карточка `docs/otchety/gl3v/T3/C12/CARD.md`. Основа h22 — `T3c3.NOES` (`t3c3.fit.noes_spec`: gbdt, mix_med, P-деление, n = n_json, без ранней остановки);
основа h1 — `T3c2.RG4` (K1p в ряду; `T3/C2/chain_h1.json`: mix_nan, P-деление, годовые HP, ES по блоку Y−1). Каждая ступень — R2 против основы, независимо.
Закрытые модули `t3.*`, `t3c3.fit`, `t3c5.fit`, `kal.*`, `t2s4.*` только импортируются. После регистрации spec/fit/kalb/cal/chain не правятся.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from models_v2.gl3v.common import data, reestr, wf
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import core, eng, keys

ROOT = core.ROOT
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/C12", core.OUT
CARD, DECISIONS = DOC / "CARD.md", DOC / "C12_DECISIONS.json"
CHAIN1 = ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
PREFIX, CYCLE = "T3c12", "C12"
GOALS = {1: 0.370, 22: 0.850}
SEEDS, CTRL_SEED, N_PERM = (42, 43, 44), 42, 19
SCOPES = {"dev": wf.STEPS["dev"], "full": wf.STEPS["full"]}
BASE = {1: ("T3c2.RG4", "T3c5.RG4f.full", "T3c5.F2f.full"), 22: ("T3c3.NOES", "T3c3.NOES.full", "T3c3.F3.full")}  # dev (3 зерна), его full (3 зерна), итог full (геом. среднее)
# Константы КЛБ (объявлены в карточке, не подбираются): окно закрытия в сессиях, рамка |ln c|, шаг |Δ ln c| за сессию, минимум закрытых пар
KLB_W, KLB_B, KLB_STEP, KLB_MIN = 250, 0.25, 0.02, 60
N_OWN = 23  # собственных признаков диссертации (`data.OWN_FEATURES`)
NEW_CALS = ("KLB", "KLB4")
OLD22 = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")
OLD1 = ("K1p",) + OLD22
FEATS = ("all", "own", "own+ID", "own+GL", "own+MA")  # all — 234 как у основы
# id → (h, признаки, собственный ряд (False — калибровка готового ряда основы), КЛ-кандидаты (простое → сложное), текст)
STAGES = {
    "K22": (22, "all", False, NEW_CALS, "NOES (234 признака) + калибровка уровня КЛБ / КЛБ4 по закрытым парам (рамки, ограничение скорости)"),
    "F22": (22, "own", True, OLD22 + NEW_CALS, "NOES на 23 собственных признаках (n = n_json, без остановки)"),
    "K1": (1, "all", True, ("K1p",) + NEW_CALS, "RG4 (234 признака) без K1p + выбор K1p / КЛБ / КЛБ4 по (24) на своём ряде"),
    "F1": (1, "own", True, OLD1 + NEW_CALS, "RG4 на 23 собственных признаках"),
    "G1i": (1, "own+ID", True, OLD1 + NEW_CALS, "RG4 на 23 собственных + 99 индексов MOEX"),
    "G1g": (1, "own+GL", True, OLD1 + NEW_CALS, "RG4 на 23 собственных + 80 глобальных активов"),
    "G1m": (1, "own+MA", True, OLD1 + NEW_CALS, "RG4 на 23 собственных + 32 макро"),
}
ORDER = {22: ("K22", "F22"), 1: ("K1", "F1", "G1i", "G1g", "G1m")}
BRANCH_B = ("G1i", "G1g", "G1m")


@dataclass(frozen=True)
class Cfg:
    h: int
    feats: str
    seeds: tuple


def cfg_of(k: str) -> Cfg:
    h, feats = STAGES[k][0], STAGES[k][1]
    assert feats in FEATS
    return Cfg(h, feats, SEEDS)


def cals(k: str) -> tuple:
    return STAGES[k][3]


def own_series(k: str) -> bool:
    return STAGES[k][2]


def feature_groups(cols: list) -> dict:
    """Группы 211 внешних признаков по именам: ID — индексы и индикаторы MOEX (99), GL — глобальные активы (80), MA — макро (32); 23 собственных — `data.OWN_FEATURES`."""
    ext = [c for c in cols if c not in data.OWN_FEATURES]
    glob = {"brent", "vix", "sp500", "gold", "dxy", "eem", "wti", "tbill_3m", "treasury_10y", "treasury_5y"}
    g = {"ID": [c for c in ext if c.startswith(("idx_", "rv_", "close_"))], "GL": [c for c in ext if c.startswith("yahoo_") or c in glob]}
    rest = set(ext) - set(g["ID"]) - set(g["GL"])
    g["MA"] = [c for c in ext if c in rest]
    assert (len(g["ID"]), len(g["GL"]), len(g["MA"])) == (99, 80, 32) and len(ext) == 211, "состав групп не 99 / 80 / 32"
    return g


def columns(cols: list, feats: str) -> list:
    """Индексы столбцов матрицы для набора признаков: all — все 234; own — 23 собственных; own+XX — плюс группа. Порядок — как в матрице."""
    if feats == "all":
        return list(range(len(cols)))
    names = set(data.OWN_FEATURES)
    if feats != "own":
        names |= set(feature_groups(cols)[feats.split("+")[1]])
    idx = [i for i, c in enumerate(cols) if c in names]
    assert len(idx) == len(names), f"в матрице найдено {len(idx)} из {len(names)} признаков набора {feats}"
    assert len(data.OWN_FEATURES) == N_OWN, "собственных признаков не 23"
    return idx


def stem(k: str, scope: str, seed: int) -> str:
    """`<id реестра>.h<h>.s<зерно>`; у full id — `T3c12.<k>.full`."""
    return f"{PREFIX}.{k}" + (".full" if scope == "full" else "") + f".h{STAGES[k][0]}.s{seed}"


def files(k: str, scope: str, seeds: tuple = SEEDS) -> list:
    """Ряды ступени; у K22 собственного ряда нет — готовый ряд основы (dev — `T3c3.NOES`, full — `T3c3.NOES.full`)."""
    if not own_series(k):
        return base_files(STAGES[k][0], scope)
    return [OUT / f"{stem(k, scope, s)}.parquet" for s in seeds]


def es_files(k: str, scope: str, seeds: tuple = SEEDS) -> list:
    """ES-прогнозы первой модели (только h1: вход K1p)."""
    h = STAGES[k][0]
    return [OUT / f"{stem(k, scope, s).replace(f'.h{h}.', f'.h{h}.es.')}.parquet" for s in seeds]


def meta_path(k: str, scope: str, seed: int) -> Path:
    return OUT / f"{stem(k, scope, seed)}.json"


def label(k: str) -> str:
    return f"{PREFIX}.{k}"


def base_files(h: int, scope: str = "dev") -> list:
    return [OUT / f"{BASE[h][0 if scope == 'dev' else 1]}.h{h}.s{s}.parquet" for s in SEEDS]


def code_files() -> list:
    d = Path(__file__).parent
    return [d / "spec.py", d / "fit.py", d / "kalb.py", d / "cal.py", d / "chain.py"]


def code_sha() -> str:
    from models_v2.gl3v.t3 import c2core, post
    from models_v2.gl3v.t3c3 import fit as f3
    from models_v2.gl3v.t3c5 import fit as f5
    return reg.sha_obj([reg.sha_files(code_files()), eng.code_sha(eng.__file__, core.__file__, post.__file__, c2core.__file__, f3.__file__, f5.__file__)])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def kl_consts() -> dict:
    return {"W": KLB_W, "B": KLB_B, "step": KLB_STEP, "min": KLB_MIN}


def params_sha(k: str, cfg: Cfg, scope: str = "dev") -> str:
    """Ключ ряда (Д5): id, полная конфигурация, спецификация основы, область и шаги, sha карточки и данных, параметры json h, константы КЛБ."""
    from models_v2.gl3v.t3c12 import fit
    return reg.sha_obj({"id": k, "cfg": asdict(cfg), "spec": fit.spec_of(cfg.h, scope), "scope": scope, "years": SCOPES[scope], "card": reg.sha_files([CARD]),
                        "data": keys.data_sha(), "params": core.load_params(cfg.h), "klb": kl_consts(), "own_series": own_series(k)})


def cal_params_sha(k: str, cfg: Cfg, v: str) -> str:
    return reg.sha_obj({"series": label(k), "variant": v, "rule": "(24)", "h": cfg.h, "params": params_sha(k, cfg), "klb": kl_consts() if v in NEW_CALS else None})


def _reg_rows(rows: list, h: int) -> int:
    n, have = 0, reg.have(h)
    for i, sc, c, p, note in rows:
        if i not in have:
            reestr.register(i, "T3", CYCLE, sc, c, p, note, h=h)
            n += 1
    return n


def register(k: str, cfg: Cfg) -> int:
    """До счёта: карточка (при первой, в реестре каждого h своя), ряд dev и калибровочные пары ступени. Повтор — не ошибка. Возвращает число новых строк."""
    cs, h = reg.sha_files([CARD]), cfg.h
    rows = [(f"{PREFIX}.CARD", "dev", cs, cs, f"карточка `{CARD.name}`; не конфигурация"),
            (label(k), "dev", code_sha(), params_sha(k, cfg), STAGES[k][4] + f"; dev 2017–2021, h{h}")]
    rows += [(f"{label(k)}.{v}", "dev", cal_code_sha(), cal_params_sha(k, cfg, v), f"калибровка {v} на собственном ряде {label(k)} (37)") for v in cals(k)]
    return _reg_rows(rows, h)


def register_full(k: str, cfg: Cfg) -> int:
    """Полный счёт принятой ступени (шаги 2017–2026) — после решения dev; повтор — не ошибка."""
    return _reg_rows([(f"{label(k)}.full", "full", code_sha(), params_sha(k, cfg, "full"), f"full 2017–2026 принятой ступени {k}; не выбор (70)")], cfg.h)


def registered(k: str, cfg: Cfg, scope: str = "dev") -> None:
    reg.registered(PREFIX, k if scope == "dev" else f"{k}.full", cfg.h, params_sha(k, cfg, scope), code_sha())
