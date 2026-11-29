"""T2S3: XGBoost h1 `T2-FULL` — лестницы упрощения (`docs/otchety/gl3v/RAZBOR_9/LIST_X1.md`). Ступени, пути рядов, ключи, регистрация.

База (59), (92) — `T2-FULL` + КЛ2 (она же рекомендованная): 234 признака, глубина 8, ES-потолок 764 по блоку Y−1, переобучение каждый год, три зерна.
Лестницы независимы, каждая от базы: DEPTH D6 → D4 → D3; GP G120 (120 деревьев, без ES, обучение на всех закрытых парах); REFIT R2; затем сочетание K_m и SEED S1 (последним).
Движок, калибровка и регистрация — общие с `t2s4` (импорт). dev считается шагами 2017–2021 (`dev`), full — добавкой 2022–2025 (`add`) только принятым.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import calc, reg, sel
from models_v2.gl3v.t3 import keys

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT = ROOT / "docs/otchety/gl3v/T2/S3", ROOT / "data/regen/gl3v/U/T2S3"
CARD, DECISIONS = ROOT / "docs/otchety/gl3v/RAZBOR_9/LIST_X1.md", DOC / "decisions.json"
PREFIX, CYCLE, H, GOAL = "T2S3", "S3", 1, 0.390
SEEDS = (42, 43, 44)
DEV_YEARS, ADD_YEARS = tuple(range(2017, 2022)), tuple(range(2022, 2026))
BASE_LABEL, BASE_KL = "T2-FULL", "KL2"
BASE_CFG = calc.Cfg(H, "ALL", 8, 764, None, 1, SEEDS)
BASE_FILES = [ROOT / f"data/regen/gl3v/T2/T2-FULL_h1_s{s}.parquet" for s in SEEDS]
DIMS = ("DEPTH", "GP", "REFIT")  # порядок — при равенстве потерь в комбинации
# id → (измерение, пояснение, изменения поверх базы); порядок внутри измерения = лестница
CAND = {"D6": ("DEPTH", "глубина 6", {"depth": 6}), "D4": ("DEPTH", "глубина 4 (после принятой D6)", {"depth": 4}), "D3": ("DEPTH", "глубина 3 (после принятой D4)", {"depth": 3}),
        "G120": ("GP", "120 деревьев на все годы, без ES и блока валидации, обучение на всех закрытых парах t⁺ ≤ 31.12.(Y−1)", {"fixed": 120}),
        "R2": ("REFIT", "переобучение раз в 2 года: якоря 2017, 2019, 2021, 2023, 2025", {"refit": 2})}
STAGE = {"dev": DEV_YEARS, "add": ADD_YEARS}


def ladder(dim: str) -> list:
    return [k for k, v in CAND.items() if v[0] == dim]


def cfg_of(k: str) -> calc.Cfg:
    return replace(BASE_CFG, **CAND[k][2])


def combo_cfg(tips: dict) -> calc.Cfg:
    """Сочетание вершин лестниц (карточка): изменения всех вершин поверх базы; для GP число деревьев = 120 (ES выключена)."""
    ch = {}
    for k in tips.values():
        ch.update(CAND[k][2])
    return replace(BASE_CFG, **ch)


def seed_cfg(c: calc.Cfg) -> calc.Cfg:
    """S1: та же спецификация, одно зерно 42 (объявлено, не выбирается по потерям (61))."""
    return replace(c, seeds=(42,))


def files(k: str, stage: str, seeds: tuple = SEEDS) -> list:
    return [OUT / f"{k}_h{H}_{stage}_s{s}.parquet" for s in seeds]


def meta_path(k: str, stage: str) -> Path:
    return OUT / f"{k}_h{H}_{stage}.json"


def label(k: str) -> str:
    return BASE_LABEL if k == "B" else f"{PREFIX}.{k}"


def code_files() -> list:
    d, s4 = Path(__file__).parent, Path(calc.__file__).parent
    return [d / "spec.py", d / "chain.py", s4 / "calc.py", s4 / "sel.py", s4 / "reg.py"]


def code_sha() -> str:
    from models_v2.gl3v.t2 import steps
    return reg.sha_obj([reg.sha_files(code_files()), steps.code_sha()])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def params_sha(k: str, cfg: calc.Cfg, stage: str = "dev") -> str:
    """Ключ ряда: id, полная спецификация, этап и годы, база, sha карточки и данных обучения (Д5)."""
    return reg.sha_obj({"id": k, "cfg": asdict(cfg), "stage": stage, "years": STAGE[stage], "base": f"{BASE_LABEL}+{BASE_KL}", "card": reg.sha_files([CARD]), "data": keys.data_sha()})


def cal_params_sha(k: str, cfg: calc.Cfg, v: str) -> str:
    return reg.sha_obj({"series": label(k), "variant": v, "rule": "(24)", "h": H, "params": params_sha(k, cfg)})


def register(k: str, cfg: calc.Cfg, desc: str) -> int:
    """Регистрация ступени (ряд dev и шесть калибровок) до счёта; карточка — при первой; повтор — не ошибка."""
    return reg.register(PREFIX, CYCLE, CARD, H, k, "dev", code_sha(), params_sha(k, cfg), cal_code_sha(), lambda v: cal_params_sha(k, cfg, v), sel.VARIANTS, desc + "; ряд dev 2017–2021, h1")


def register_full(k: str, cfg: calc.Cfg) -> int:
    """Регистрация добавки 2022–2025 принятой ступени — после решения (карточка §3); повтор — не ошибка."""
    rid = f"{PREFIX}.{k}.full"
    if rid in reg.have(H):
        return 0
    reestr.register(rid, "T2", CYCLE, "full", code_sha(), params_sha(k, cfg, "add"), f"шаги 2022–2025 принятой ступени {k}", h=H)
    return 1


def registered(k: str, cfg: calc.Cfg, stage: str = "dev") -> None:
    reg.registered(PREFIX, k if stage == "dev" else f"{k}.full", H, params_sha(k, cfg, stage), code_sha())
