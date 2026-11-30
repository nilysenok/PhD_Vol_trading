"""T3, цикл C13 (Р7-MR22), LightGBM h = 22: собственный прогноз LightGBM h5 как признак. Ступени, пути, ключи (Д5), регистрация до счёта.

Карточка `docs/otchety/gl3v/T3/C13/CARD.md`. Основа — `T3c3.NOES` (gbdt, mix_med, P-деление, n = n_json, без ранней остановки; 234 признака, три зерна, без калибровки = F3).
Ступень добавляет к матрице основы столбцы из рядов h5 рекомендованной LightGBM (`T3S3.h5.S1`, зерно 42, КЛ0): g5 = ln f5 (L1), g5 и разрыв g5 − ln RV^m (L2). Остальное — как у основы.
Закрытые модули `t3.*`, `t3c3.fit`, `t3c12.fit`, `kal.*`, `t2s4.*` только импортируются. После регистрации spec/fit/chain/cal не правятся.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3 import core, eng, keys

ROOT = core.ROOT
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/C13", core.OUT
CARD, DECISIONS = DOC / "CARD.md", DOC / "C13_DECISIONS.json"
PREFIX, CYCLE, H = "T3c13", "C13", 22
GOAL = 0.850
SEEDS, N_PERM = (42, 43, 44), 19
SCOPES = {"dev": wf.STEPS["dev"], "full": tuple(y for y in wf.STEPS["full"] if y <= 2025)}  # ряд h5 full кончается 30.12.2025: шаг 2026 без признака не считается (отступление, карточка)
BASE = {"dev": "T3c3.NOES", "full": "T3c3.NOES.full"}  # ряды основы по зёрнам (h22); итог full — F3 (геом. среднее)
H5_FILES = {"dev": OUT / "T3S3.h5.S1.h5.s42.parquet", "full": OUT / "T3S3.h5.S1.full.h5.s42.parquet"}  # прогноз h5 (КЛ0): dev 2017–2021, добавка 2022–2025
H5_META = {"dev": OUT / "T3S3.h5.S1.h5.s42.json", "full": OUT / "T3S3.h5.S1.full.h5.s42.json"}
OLD22 = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")
# id → (добавляемые столбцы, текст)
STAGES = {
    "L1": (("g5",), "NOES + ln прогноза LightGBM h5 (g5), NaN до появления ряда h5"),
    "L2": (("g5", "gap5"), "NOES + g5 и разрыв g5 − ln RV^m (скорость возврата к месячному уровню)"),
}
ORDER = ("L1", "L2")
EXTRA = ("g5", "gap5")


@dataclass(frozen=True)
class Cfg:
    extra: tuple
    seeds: tuple


def cfg_of(k: str) -> Cfg:
    return Cfg(STAGES[k][0], SEEDS)


def cals(k: str) -> tuple:
    return OLD22


def stem(k: str, scope: str, seed: int, perm: bool = False) -> str:
    return f"{PREFIX}.{k}" + (".perm" if perm else "") + (".full" if scope == "full" else "") + f".h{H}.s{seed}"


def files(k: str, scope: str, seeds: tuple = SEEDS, perm: bool = False) -> list:
    return [OUT / f"{stem(k, scope, s, perm)}.parquet" for s in seeds]


def meta_path(k: str, scope: str, seed: int, perm: bool = False) -> Path:
    return OUT / f"{stem(k, scope, seed, perm)}.json"


def label(k: str) -> str:
    return f"{PREFIX}.{k}"


def base_files(scope: str = "dev") -> list:
    return [OUT / f"{BASE[scope]}.h{H}.s{s}.parquet" for s in SEEDS]


def code_files() -> list:
    d = Path(__file__).parent
    return [d / "spec.py", d / "fit.py", d / "chain.py"]


def code_sha() -> str:
    from models_v2.gl3v.t3 import c2core, post
    from models_v2.gl3v.t3c12 import fit as f12
    return reg.sha_obj([reg.sha_files(code_files()), eng.code_sha(eng.__file__, core.__file__, post.__file__, c2core.__file__, f12.__file__)])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def params_sha(k: str, cfg: Cfg, scope: str = "dev") -> str:
    """Ключ ряда (Д5): id, конфигурация, спецификация основы, область и шаги, sha карточки, данных и рядов h5, параметры json h22."""
    from models_v2.gl3v.t3c3 import fit as f3
    return reg.sha_obj({"id": k, "cfg": asdict(cfg), "spec": f3.noes_spec(), "scope": scope, "years": SCOPES[scope], "card": reg.sha_files([CARD]), "data": keys.data_sha(),
                        "h5": {s: reg.sha_files([H5_FILES[s]]) for s in H5_FILES}, "params": core.load_params(H)})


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
    """До счёта: карточка, ряд dev и калибровочные пары ступени. Повтор — не ошибка."""
    cs = reg.sha_files([CARD])
    rows = [(f"{PREFIX}.CARD", "dev", cs, cs, f"карточка `{CARD.name}`; не конфигурация"), (label(k), "dev", code_sha(), params_sha(k, cfg), STAGES[k][1] + "; dev 2017–2021, h22")]
    rows += [(f"{label(k)}.{v}", "dev", cal_code_sha(), cal_params_sha(k, cfg, v), f"калибровка {v} на собственном ряде {label(k)} (37)") for v in cals(k)]
    return _reg_rows(rows)


def register_control(k: str, cfg: Cfg) -> int:
    return _reg_rows([(f"{label(k)}.perm", "dev", code_sha(), reg.sha_obj([params_sha(k, cfg), "perm"]), f"контроль к2: g5 блочно переставлен ({k}); dev")])


def register_full(k: str, cfg: Cfg) -> int:
    return _reg_rows([(f"{label(k)}.full", "full", code_sha(), params_sha(k, cfg, "full"), f"full 2017–2025 принятой ступени {k}; не выбор (70)")])


def registered(k: str, cfg: Cfg, scope: str = "dev", suffix: str = "") -> None:
    i = (k if scope == "dev" else f"{k}.full") + suffix
    p = params_sha(k, cfg, scope) if not suffix else reg.sha_obj([params_sha(k, cfg, scope), suffix.lstrip(".")])
    reg.registered(PREFIX, i, H, p, code_sha())
