"""T3S3: LightGBM h5 `T3S2.R2` — деревья без ранней остановки (G250) и одно зерно (S1), `docs/otchety/gl3v/RAZBOR_9/LIST_L5.md`. Ступени, пути, ключи, регистрация.

База (92) — `T3S2.R2` + КЛ1 (она же точная и рекомендованная): 23 признака, общие HP шага 2022, ES (patience 50, блок Y−2…Y−1), переобучение раз в 2 года, три зерна.
G250: 250 деревьев у всех моделей, ES нет, обучение на всех закрытых парах t⁺ ≤ 31.12.(A−1) якоря A. ABL — диагностика без решения: 250 деревьев, но обучение без бывшего блока ES.
S1: одно зерно 42 поверх G250, если принята, иначе поверх R2. Движок — `t3s3/fit.py`; выбор, калибровка и реестр — общий код `t2s4/{sel,reg}.py` (импорт).
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3 import keys
from models_v2.gl3v.t3s3 import fit

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/S3", ROOT / "data/regen/gl3v/T3"
CARD, DECISIONS = ROOT / "docs/otchety/gl3v/RAZBOR_9/LIST_L5.md", DOC / "S3_DECISIONS.json"
PREFIX, CYCLE, H, GOAL = "T3S3", "S3", 5, 0.800
SEEDS = (42, 43, 44)
DEV_YEARS, ADD_YEARS = tuple(range(2017, 2022)), tuple(range(2022, 2026))
STAGE = {"dev": DEV_YEARS, "add": ADD_YEARS}
BASE_LABEL, BASE_KL = "T3S2.R2", "KL1"
BASE_CFG = fit.Cfg(None, "es", 2, SEEDS)
BASE_FILES = {"dev": [OUT / f"T3S2.R2.h5.s{s}.parquet" for s in SEEDS], "add": [OUT / f"T3S2.R2.full.h5.s{s}.parquet" for s in SEEDS]}
CAND = {"G250": ("250 деревьев у всех моделей, без ES и блока валидации, обучение на всех закрытых парах t⁺ ≤ 31.12.(A−1), включая бывший блок ES", fit.Cfg(250, "all", 2, SEEDS)),
        "ABL": ("диагностика: 250 деревьев без ES, но обучение без бывшего блока ES (как у R2)", fit.Cfg(250, "fit", 2, SEEDS)),
        "S1": ("одно зерно 42 вместо среднего потерь трёх (61); поверх G250, если принята, иначе поверх R2", None)}
ORDER = tuple(CAND)


def cfg_of(k: str, g250_accepted: bool = False) -> fit.Cfg:
    """S1 — то же состояние, что у вершины (G250 принята — 250 деревьев без ES, иначе R2 с ES), одно зерно 42 (объявлено, не выбирается по потерям)."""
    if k == "S1":
        from dataclasses import replace
        return replace(CAND["G250"][1] if g250_accepted else BASE_CFG, seeds=(42,))
    return CAND[k][1]


def stem(k: str, stage: str, seed: int) -> str:
    """Имя ряда по канону каталога T3: `<id реестра>.h5.s<зерно>`; у добавки id — `…<k>.full` (так читают тесты каталога, `test_gl3v_t3_real`)."""
    return f"{PREFIX}.h5.{k}" + (".full" if stage == "add" else "") + f".h5.s{seed}"


def files(k: str, stage: str, seeds: tuple = SEEDS) -> list:
    return [OUT / f"{stem(k, stage, s)}.parquet" for s in seeds]


def meta_path(k: str, stage: str, seed: int = 42) -> Path:
    return OUT / f"{stem(k, stage, seed)}.json"


def rid(k: str) -> str:
    return f"h5.{k}"


def label(k: str) -> str:
    return BASE_LABEL if k == "B" else f"{PREFIX}.h5.{k}"


def code_files() -> list:
    d, s4 = Path(__file__).parent, Path(reg.__file__).parent
    return [d / "spec.py", d / "fit.py", d / "chain.py", s4 / "sel.py", s4 / "reg.py"]


def code_sha() -> str:
    from models_v2.gl3v.t3 import eng
    return reg.sha_obj([reg.sha_files(code_files()), eng.code_sha(eng.__file__)])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def params_sha(k: str, cfg: fit.Cfg, stage: str = "dev") -> str:
    """Ключ ряда (Д5, № 214): id, полная спецификация (n, состав обучения, расписание, зёрна), состояние R2, этап и годы, база, sha карточки и данных."""
    from models_v2.gl3v.t3s2 import spec as S2
    return reg.sha_obj({"id": k, "cfg": asdict(cfg), "state": fit.STATE, "spec": S2.spec_of(fit.STATE)[0], "stage": stage, "years": STAGE[stage], "base": f"{BASE_LABEL}+{BASE_KL}",
                        "card": reg.sha_files([CARD]), "data": keys.data_sha()})


def cal_params_sha(k: str, cfg: fit.Cfg, v: str) -> str:
    return reg.sha_obj({"series": label(k), "variant": v, "rule": "(24)", "h": H, "params": params_sha(k, cfg)})


def _reg_rows(rows: list) -> int:
    n, have = 0, reg.have(H)
    for i, sc, c, p, note in rows:
        if i not in have:
            reestr.register(i, "T3", CYCLE, sc, c, p, note, h=H)
            n += 1
    return n


def register(k: str, cfg: fit.Cfg) -> int:
    """Регистрация до счёта: карточка (при первой), ряд dev и шесть калибровок; у ABL — только ряд (диагностика, калибровки нет). Повтор — не ошибка."""
    cs = reg.sha_files([CARD])
    rows = [(f"{PREFIX}.CARD", "dev", cs, cs, f"карточка `{CARD.name}`; не конфигурация"), (f"{PREFIX}.{rid(k)}", "dev", code_sha(), params_sha(k, cfg), CAND[k][0] + "; ряд dev 2017–2021, h5")]
    if k != "ABL":
        rows += [(f"{PREFIX}.{rid(k)}.{v}", "dev", cal_code_sha(), cal_params_sha(k, cfg, v), f"калибровка {v} на собственном ряде {label(k)} (37)") for v in sel.VARIANTS]
    return _reg_rows(rows)


def register_full(k: str, cfg: fit.Cfg) -> int:
    """Добавка 2022–2025 принятой ступени — после решения; повтор — не ошибка."""
    return _reg_rows([(f"{PREFIX}.{rid(k)}.full", "full", code_sha(), params_sha(k, cfg, "add"), f"шаги 2022–2025 принятой ступени {k}")])


def registered(k: str, cfg: fit.Cfg, stage: str = "dev") -> None:
    reg.registered(PREFIX, rid(k) if stage == "dev" else f"{rid(k)}.full", H, params_sha(k, cfg, stage), code_sha())
