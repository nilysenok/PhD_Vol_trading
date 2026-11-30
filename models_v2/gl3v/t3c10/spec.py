"""T3, цикл C10 (Р7-L1), LightGBM h = 1: ступени TR (год Y−1 в обучении), S1…S3 (упрощение по (42)); пути, ключи (Д5), регистрация до счёта.

Карточка `docs/otchety/gl3v/T3/C10/CARD.md`. Основа — спецификация `T3c2.RG4` (`T3/C2/chain_h1.json`: mix_nan, P-деление, годовые HP S4a×RG4, ES по блоку Y−1).
Cfg: refit — финальная модель на всех закрытых парах t⁺ ≤ 31.12.(Y−1) с n = best_iteration ES-фазы; hp — `year` (по годам) | `const` (медиана 2018–2021); feats — 234 | 23; seeds.
Закрытые модули `t3.*`, `t3c5.fit`, `kal.*`, `t2s4.*` только импортируются. После регистрации spec/fit/cal/chain не правятся.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import core, eng, keys

ROOT = core.ROOT
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/C10", core.OUT
CARD, DECISIONS = DOC / "CARD.md", DOC / "C10_DECISIONS.json"
CHAIN = ROOT / "docs/otchety/gl3v/T3/C2/chain_h1.json"
PREFIX, CYCLE, H, GOAL = "T3c10", "C10", 1, 0.370
SEEDS, CTRL_SEED, N_PERM = (42, 43, 44), 42, 19
SCOPES = {"dev": wf.STEPS["dev"], "full": wf.STEPS["full"]}
BASE_ID, BASE_FULL_ID, F2F_FULL = "T3c2.RG4", "T3c5.RG4f.full", "T3c5.F2f.full"  # база dev (3 зерна, K1p), её full (3 зерна) и итог F2f (геом. среднее)
ORDER = ("TR", "S1", "S2", "S3")
TEXT = {"TR": "год Y−1 в обучении: финальная модель на всех закрытых парах t⁺ ≤ 31.12.(Y−1), n = best_iteration ES-фазы шага",
        "S1": "фиксированные гиперпараметры: один набор для всех шагов (медиана выборов S4a 2018–2021)",
        "S2": "23 собственных признака вместо 234 (поверх S1)",
        "S3": "одно зерно 42 вместо среднего потерь трёх (61)"}
CALS = ("K1p", "KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # простое → сложное; K1p — своя калибровка базы (карточка §4)


@dataclass(frozen=True)
class Cfg:
    refit: bool
    hp: str
    feats: int
    seeds: tuple


def vertex(acc) -> Cfg:
    """Состояние-вершина по принятым ступеням `acc` (множество id): TR → дообучение; S1 → const; S2 → 23 признака."""
    c = Cfg("TR" in acc, "year", 234, SEEDS)
    c = replace(c, hp="const") if "S1" in acc else c
    return replace(c, feats=23) if "S2" in acc else c


def cfg_of(k: str, acc=frozenset()) -> Cfg:
    """Конфигурация ступени k поверх вершины принятых до неё (`acc` — принятые предшествующие ступени)."""
    if k == "TR":
        return Cfg(True, "year", 234, SEEDS)
    v = vertex(set(acc) & set(ORDER[:ORDER.index(k)]))
    return {"S1": replace(v, hp="const"), "S2": replace(v, feats=23), "S3": replace(v, seeds=(42,))}[k]


def stem(k: str, scope: str, seed: int) -> str:
    """Имя ряда по канону каталога T3: `<id реестра>.h1.s<зерно>`; у full id — `T3c10.<k>.full`."""
    return f"{PREFIX}.{k}" + (".full" if scope == "full" else "") + f".h{H}.s{seed}"


def files(k: str, scope: str, seeds: tuple = SEEDS) -> list:
    return [OUT / f"{stem(k, scope, s)}.parquet" for s in seeds]


def es_files(k: str, scope: str, seeds: tuple = SEEDS) -> list:
    return [OUT / f"{stem(k, scope, s).replace(f'.h{H}.', f'.h{H}.es.')}.parquet" for s in seeds]


def meta_path(k: str, scope: str, seed: int) -> Path:
    return OUT / f"{stem(k, scope, seed)}.json"


def label(k: str) -> str:
    return f"{PREFIX}.{k}"


def code_files() -> list:
    d = Path(__file__).parent
    return [d / "spec.py", d / "fit.py", d / "cal.py", d / "chain.py"]


def code_sha() -> str:
    from models_v2.gl3v.t3 import c2core, post
    from models_v2.gl3v.t3c5 import fit as f5
    return reg.sha_obj([reg.sha_files(code_files()), eng.code_sha(eng.__file__, core.__file__, post.__file__, c2core.__file__, f5.__file__)])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def params_sha(k: str, cfg: Cfg, scope: str = "dev") -> str:
    """Ключ ряда (Д5): id, полная конфигурация, база-спецификация, область и шаги, sha карточки и данных."""
    return reg.sha_obj({"id": k, "cfg": asdict(cfg), "base": CHAIN.read_text(), "scope": scope, "years": SCOPES[scope], "card": reg.sha_files([CARD]), "data": keys.data_sha()})


def cal_params_sha(k: str, cfg: Cfg, v: str) -> str:
    return reg.sha_obj({"series": label(k), "variant": v, "rule": "(24)", "h": H, "params": params_sha(k, cfg)})


def _reg_rows(rows: list) -> int:
    n, have = 0, reg.have(H)
    for i, sc, c, p, note in rows:
        if i not in have:
            reestr.register(i, "T3", CYCLE, sc, c, p, note, h=H)
            n += 1
    return n


def register(k: str, cfg: Cfg) -> int:
    """До счёта: карточка (при первой), ряд dev и семь калибровочных пар ступени. Повтор — не ошибка. Возвращает число новых строк."""
    cs = reg.sha_files([CARD])
    rows = [(f"{PREFIX}.CARD", "dev", cs, cs, f"карточка `{CARD.name}`; не конфигурация"), (label(k), "dev", code_sha(), params_sha(k, cfg), TEXT[k] + "; ряд dev 2017–2021, h1")]
    rows += [(f"{label(k)}.{v}", "dev", cal_code_sha(), cal_params_sha(k, cfg, v), f"калибровка {v} на собственном ряде {label(k)} (37)") for v in CALS]
    return _reg_rows(rows)


def register_full(k: str, cfg: Cfg) -> int:
    """Полный счёт принятой ступени (шаги 2017–2026) — после решения dev; повтор — не ошибка."""
    return _reg_rows([(f"{label(k)}.full", "full", code_sha(), params_sha(k, cfg, "full"), f"full 2017–2026 принятой ступени {k}; не выбор (70)")])


def registered(k: str, cfg: Cfg, scope: str = "dev") -> None:
    reg.registered(PREFIX, k if scope == "dev" else f"{k}.full", H, params_sha(k, cfg, scope), code_sha())
