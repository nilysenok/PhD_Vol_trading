"""T3, цикл C11 (Р7-LQ), LightGBM h = 22 и h = 1: цель обучения и потеря. Ступени MON (монотонность по уровню RV), EW (равные веса бумаг), QL (прямая QLIKE по ln F),
их сочетания и TX1 (год Y−1 в обучении + лучшая ступень h1); пути, ключи (Д5), регистрация до счёта.

Карточка `docs/otchety/gl3v/T3/C11/CARD.md`. Основа h22 — `T3c3.NOES` (`t3c3.fit.noes_spec`: gbdt, mix_med, P-деление, n = n_json, без ранней остановки);
основа h1 — `T3c2.RG4` (K1p в ряду; `T3/C2/chain_h1.json`: mix_nan, P-деление, годовые HP, ES по блоку Y−1). Каждая ступень — R2 против основы, независимо (не накопление).
Закрытые модули `t3.*`, `t3c3.fit`, `t3c5.fit`, `t3c7.fit`, `kal.*`, `t2s4.*` только импортируются. После регистрации spec/fit/cal/chain не правятся.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import core, eng, keys

ROOT = core.ROOT
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/C11", core.OUT
CARD, DECISIONS = DOC / "CARD.md", DOC / "C11_DECISIONS.json"
CHAIN1 = ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
PREFIX, CYCLE = "T3c11", "C11"
GOALS = {1: 0.370, 22: 0.850}
SEEDS, CTRL_SEED, N_PERM = (42, 43, 44), 42, 19
SCOPES = {"dev": wf.STEPS["dev"], "full": wf.STEPS["full"]}
BASE = {1: ("T3c2.RG4", "T3c5.RG4f.full", "T3c5.F2f.full"), 22: ("T3c3.NOES", "T3c3.NOES.full", "T3c3.F3.full")}  # dev (3 зерна), его full (3 зерна), итог full (геом. среднее)
MAX_STEP, QCLIP = 2.0, 8.0  # объявлены в карточке, не подбираются: ограничение выхода листа и обрезка |ln(RV/F)| в градиенте QLIKE
CALS = {1: ("K1p", "KL1", "KL2", "KL3", "KL4", "KL6", "KL6b"), 22: ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")}  # простое → сложное; K1p — только при ES-остатках (h1)
# id → (h, часть «монотонность», «равные веса», «QLIKE», «год Y−1 в обучении», текст)
STAGES = {
    "M22": (22, True, False, False, False, "NOES + монотонность +1 по 7 столбцам уровня RV (повтор C7 MON как новая предрегистрация)"),
    "E22": (22, False, True, False, False, "NOES + равные веса бумаг (вес = 1/n пар бумаги в обучении шага)"),
    "Q22": (22, False, False, True, False, "NOES + прямая QLIKE по ln F (custom objective, цель центрирована средним обучения)"),
    "ME22": (22, True, True, False, False, "MON + равные веса"), "MQ22": (22, True, False, True, False, "MON + QLIKE"),
    "EQ22": (22, False, True, True, False, "равные веса + QLIKE"), "MEQ22": (22, True, True, True, False, "MON + равные веса + QLIKE"),
    "E1": (1, False, True, False, False, "RG4 + равные веса бумаг (обучение и ES-блок)"), "Q1": (1, False, False, True, False, "RG4 + прямая QLIKE по ln F (ES по QLIKE блока Y−1)"),
    "EQ1": (1, False, True, True, False, "равные веса + QLIKE"),
    "TX1": (1, False, None, None, True, "год Y−1 в обучении (n = best_iteration ES-фазы) + лучшая из E1, Q1, EQ1 по правилу карточки"),
}
ORDER = {22: ("M22", "E22", "Q22", "ME22", "MQ22", "EQ22", "MEQ22"), 1: ("E1", "Q1", "EQ1", "TX1")}
PARTS = ("mono", "ew", "ql")


@dataclass(frozen=True)
class Cfg:
    h: int
    refit: bool
    ew: bool
    ql: bool
    mono: bool
    seeds: tuple


def cfg_of(k: str, ew: bool = False, ql: bool = False) -> Cfg:
    """Конфигурация ступени; у TX1 части ew/ql задаёт выбранная ступень-источник (`chain.tx1_source`)."""
    h, mono, e, q, refit, _ = STAGES[k]
    return Cfg(h, refit, bool(e) if e is not None else ew, bool(q) if q is not None else ql, mono, SEEDS)


def stem(k: str, scope: str, seed: int) -> str:
    """`<id реестра>.h<h>.s<зерно>`; у full id — `T3c11.<k>.full`."""
    return f"{PREFIX}.{k}" + (".full" if scope == "full" else "") + f".h{STAGES[k][0]}.s{seed}"


def files(k: str, scope: str, seeds: tuple = SEEDS) -> list:
    return [OUT / f"{stem(k, scope, s)}.parquet" for s in seeds]


def es_files(k: str, scope: str, seeds: tuple = SEEDS) -> list:
    """ES-прогнозы первой модели (только h1: вход K1p)."""
    return [OUT / f"{stem(k, scope, s).replace(f'.h{STAGES[k][0]}.', f'.h{STAGES[k][0]}.es.')}.parquet" for s in seeds]


def meta_path(k: str, scope: str, seed: int) -> Path:
    return OUT / f"{stem(k, scope, seed)}.json"


def label(k: str) -> str:
    return f"{PREFIX}.{k}"


def base_files(h: int, scope: str = "dev") -> list:
    return [OUT / f"{BASE[h][0 if scope == 'dev' else 1]}.h{h}.s{s}.parquet" for s in SEEDS]


def code_files() -> list:
    d = Path(__file__).parent
    return [d / "spec.py", d / "fit.py", d / "cal.py", d / "chain.py"]


def code_sha() -> str:
    from models_v2.gl3v.t3 import c2core, post
    from models_v2.gl3v.t3c3 import fit as f3
    from models_v2.gl3v.t3c5 import fit as f5
    from models_v2.gl3v.t3c7 import fit as f7
    return reg.sha_obj([reg.sha_files(code_files()), eng.code_sha(eng.__file__, core.__file__, post.__file__, c2core.__file__, f3.__file__, f5.__file__, f7.__file__)])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def params_sha(k: str, cfg: Cfg, scope: str = "dev") -> str:
    """Ключ ряда (Д5): id, полная конфигурация, спецификация основы, область и шаги, sha карточки и данных, параметры json h."""
    from models_v2.gl3v.t3c11 import fit
    return reg.sha_obj({"id": k, "cfg": asdict(cfg), "spec": fit.spec_of(cfg.h, scope), "scope": scope, "years": SCOPES[scope], "card": reg.sha_files([CARD]),
                        "data": keys.data_sha(), "params": core.load_params(cfg.h), "max_step": MAX_STEP, "qclip": QCLIP})


def cal_params_sha(k: str, cfg: Cfg, v: str) -> str:
    return reg.sha_obj({"series": label(k), "variant": v, "rule": "(24)", "h": cfg.h, "params": params_sha(k, cfg)})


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
            (label(k), "dev", code_sha(), params_sha(k, cfg), STAGES[k][5] + f"; ряд dev 2017–2021, h{h}")]
    rows += [(f"{label(k)}.{v}", "dev", cal_code_sha(), cal_params_sha(k, cfg, v), f"калибровка {v} на собственном ряде {label(k)} (37)") for v in CALS[h]]
    return _reg_rows(rows, h)


def register_full(k: str, cfg: Cfg) -> int:
    """Полный счёт принятой ступени (шаги 2017–2026) — после решения dev; повтор — не ошибка."""
    return _reg_rows([(f"{label(k)}.full", "full", code_sha(), params_sha(k, cfg, "full"), f"full 2017–2026 принятой ступени {k}; не выбор (70)")], cfg.h)


def registered(k: str, cfg: Cfg, scope: str = "dev") -> None:
    reg.registered(PREFIX, k if scope == "dev" else f"{k}.full", cfg.h, params_sha(k, cfg, scope), code_sha())
