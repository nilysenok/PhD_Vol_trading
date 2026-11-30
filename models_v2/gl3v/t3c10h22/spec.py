"""T3, цикл C10H22 (Р7-L22), LightGBM h = 22: ступень Y1 (NOES + год Y−1 в обучении); пути, ключи (Д5), регистрация до счёта.

Карточка `docs/otchety/gl3v/T3/C10H22/CARD.md`. Основа — `T3c3.NOES` (`t3c3.fit.noes_spec`: gbdt, mix_med, P-деление, n = n_json, без ранней остановки).
Cfg: refit — обучение на всех закрытых парах t⁺ ≤ 31.12.(Y−1) (Y1) или только на t⁺ ≤ 31.12.(Y−2) (вложение = NOES); n — число деревьев (фиксированное, из базы).
Закрытые модули `t3.*`, `t3c3.fit`, `kal.*`, `t2s4.*` только импортируются. После регистрации spec/fit/cal/chain не правятся.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import core, eng, keys
from models_v2.gl3v.t3c3 import fit as f3

ROOT = core.ROOT
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/C10H22", core.OUT
CARD, DECISIONS = DOC / "CARD.md", DOC / "C10H22_DECISIONS.json"
PREFIX, CYCLE, H, GOAL, ID = "T3c10H22", "C10", 22, 0.850, "Y1"
SEEDS, CTRL_SEED, N_PERM = (42, 43, 44), 42, 19
SCOPES = {"dev": wf.STEPS["dev"], "full": wf.STEPS["full"]}
BASE_ID, BASE_FULL_ID, F3_FULL = "T3c3.NOES", "T3c3.NOES.full", "T3c3.F3.full"  # база dev (3 зерна), её full и итог F3 full (геом. среднее)
TEXT = "NOES + год Y−1 в обучении: обучение на всех закрытых парах t⁺ ≤ 31.12.(Y−1), n = n_json фиксировано, без ранней остановки"
CALS = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # простое → сложное; КЛ5 нет (ряд одного h), K1p нет (ES-остатков нет)


@dataclass(frozen=True)
class Cfg:
    refit: bool
    n: int
    seeds: tuple


def cfg_y1() -> Cfg:
    return Cfg(True, int(core.load_params(H)["n_estimators"]), SEEDS)


def cfg_nest() -> Cfg:
    """Вложение: без дообучения тем же кодом = NOES."""
    return Cfg(False, int(core.load_params(H)["n_estimators"]), SEEDS)


def spec_of() -> dict:
    """Спецификация NOES (`T3c3.NOES`): одна и та же для dev и full."""
    sp = f3.noes_spec()
    assert sp["ntrees"] == [core.load_params(H)["n_estimators"]]
    return sp


def stem(scope: str, seed: int) -> str:
    """Имя ряда по канону каталога T3: `<id реестра>.h22.s<зерно>`; у full id — `T3c10H22.Y1.full`."""
    return f"{PREFIX}.{ID}" + (".full" if scope == "full" else "") + f".h{H}.s{seed}"


def files(scope: str, seeds: tuple = SEEDS) -> list:
    return [OUT / f"{stem(scope, s)}.parquet" for s in seeds]


def meta_path(scope: str, seed: int) -> Path:
    return OUT / f"{stem(scope, seed)}.json"


def label() -> str:
    return f"{PREFIX}.{ID}"


def code_files() -> list:
    d = Path(__file__).parent
    return [d / "spec.py", d / "fit.py", d / "cal.py", d / "chain.py"]


def code_sha() -> str:
    from models_v2.gl3v.t3 import c2core, post
    return reg.sha_obj([reg.sha_files(code_files()), eng.code_sha(eng.__file__, core.__file__, post.__file__, c2core.__file__, f3.__file__)])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def params_sha(cfg: Cfg, scope: str = "dev") -> str:
    """Ключ ряда (Д5): id, полная конфигурация, спецификация NOES, область и шаги, sha карточки и данных, параметры json h22."""
    return reg.sha_obj({"id": ID, "cfg": asdict(cfg), "spec": spec_of(), "scope": scope, "years": SCOPES[scope], "card": reg.sha_files([CARD]), "data": keys.data_sha(),
                        "params": core.load_params(H)})


def cal_params_sha(cfg: Cfg, v: str) -> str:
    return reg.sha_obj({"series": label(), "variant": v, "rule": "(24)", "h": H, "params": params_sha(cfg)})


def _reg_rows(rows: list) -> int:
    n, have = 0, reg.have(H)
    for i, sc, c, p, note in rows:
        if i not in have:
            reestr.register(i, "T3", CYCLE, sc, c, p, note, h=H)
            n += 1
    return n


def register(cfg: Cfg) -> int:
    """До счёта: карточка, ряд dev и шесть калибровочных пар. Повтор — не ошибка. Возвращает число новых строк."""
    cs = reg.sha_files([CARD])
    rows = [(f"{PREFIX}.CARD", "dev", cs, cs, f"карточка `{CARD.name}`; не конфигурация"), (label(), "dev", code_sha(), params_sha(cfg), TEXT + "; ряд dev 2017–2021, h22")]
    rows += [(f"{label()}.{v}", "dev", cal_code_sha(), cal_params_sha(cfg, v), f"калибровка {v} на собственном ряде {label()} (37)") for v in CALS]
    return _reg_rows(rows)


def register_full(cfg: Cfg) -> int:
    """Полный счёт принятой ступени (шаги 2017–2026) — после решения dev; повтор — не ошибка."""
    return _reg_rows([(f"{label()}.full", "full", code_sha(), params_sha(cfg, "full"), f"full 2017–2026 принятой ступени {ID}; не выбор (70)")])


def registered(cfg: Cfg, scope: str = "dev") -> None:
    reg.registered(PREFIX, ID if scope == "dev" else f"{ID}.full", H, params_sha(cfg, scope), code_sha())
