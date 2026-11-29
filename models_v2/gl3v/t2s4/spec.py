"""T2S4: XGBoost h22 `K3` — глубина при одном входе и одно зерно (`docs/otchety/gl3v/RAZBOR_9/LIST_X22.md`). Ступени, пути рядов, ключи, регистрация.

База (92) — `T2S2.K3` + КЛ0 (она же точная и рекомендованная): вход `rv_m0`, глубина 6, ES-потолок 51, переобучение раз в 2 года, три зерна.
Ступени: D3 (глубина 3) → D1 (глубина 1, после принятой D3) → S1 (одно зерно 42 на K3) → Kc (вершина DEPTH + одно зерно, если обе приняты). Закрытые `t2/*`, `t2s2/*` — импорт.
"""
from __future__ import annotations

from pathlib import Path

from models_v2.gl3v.t2s4 import calc, reg, sel
from models_v2.gl3v.t3 import keys

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT = ROOT / "docs/otchety/gl3v/T2/S4", ROOT / "data/regen/gl3v/U/T2S4"
CARD, DECISIONS = ROOT / "docs/otchety/gl3v/RAZBOR_9/LIST_X22.md", DOC / "decisions.json"
PREFIX, CYCLE, H, GOAL = "T2S4", "S4", 22, 1.100
SEEDS, YEARS = (42, 43, 44), tuple(range(2017, 2026))
BASE_ID, BASE_KL, BASE_LABEL = "K3", "KL0", "T2S2.K3"
BASE_CFG = calc.Cfg(H, "F1", 6, 51, None, 2, SEEDS)
BASE_FILES = [ROOT / f"data/regen/gl3v/U/T2S2/K3_h22_s{s}.parquet" for s in SEEDS]
# id → (измерение, пояснение, изменения поверх базы); порядок = порядок проверки
CAND = {"D3": ("DEPTH", "глубина 3", {"depth": 3}), "D1": ("DEPTH", "глубина 1 (пни), после принятой D3", {"depth": 1}),
        "S1": ("SEED", "одно зерно 42 вместо среднего потерь трёх (61), на K3", {"seeds": (42,)}),
        "Kc": ("COMBO", "вершина DEPTH + одно зерно 42, если обе приняты", {"seeds": (42,)})}
ORDER = tuple(CAND)


def cfg_of(k: str, tip: str | None = None) -> calc.Cfg:
    """Спецификация ступени; для Kc — поверх вершины DEPTH `tip` (id D3|D1)."""
    from dataclasses import replace
    c = replace(BASE_CFG, **CAND[tip][2]) if k == "Kc" else BASE_CFG
    return replace(c, **CAND[k][2])


def files(k: str) -> list:
    return [OUT / f"{k}_h{H}_s{s}.parquet" for s in cfg_seeds(k)]


def cfg_seeds(k: str) -> tuple:
    return CAND[k][2].get("seeds", SEEDS)


def meta_path(k: str) -> Path:
    return OUT / f"{k}_h{H}.json"


def code_files() -> list:
    """Замыкание кода ряда и решений: t2s4 без `run.py`/`report.py` (CLI и отчёт ряд не определяют) и общий `t2s4/*` у t2s3 (тот же каталог)."""
    d = Path(__file__).parent
    return [d / n for n in ("calc.py", "sel.py", "reg.py", "spec.py", "chain.py", "diag.py")]


def code_sha() -> str:
    from models_v2.gl3v.t2 import steps
    return reg.sha_obj([reg.sha_files(code_files()), steps.code_sha()])


def cal_code_sha() -> str:
    from models_v2.gl3v.kal import spec as kspec
    return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(code_files())])


def params_sha(k: str, cfg: calc.Cfg) -> str:
    """Ключ ряда: id, полная спецификация ступени, годы, база, sha карточки, sha данных обучения (Д5)."""
    from dataclasses import asdict
    return reg.sha_obj({"id": k, "cfg": asdict(cfg), "years": YEARS, "base": BASE_LABEL, "card": reg.sha_files([CARD]), "data": keys.data_sha()})


def cal_params_sha(k: str, cfg: calc.Cfg, v: str) -> str:
    return reg.sha_obj({"series": f"{PREFIX}.{k}", "variant": v, "rule": "(24)", "h": H, "params": params_sha(k, cfg)})


def register(k: str, cfg: calc.Cfg) -> int:
    """Регистрация ступени до счёта (карточка при первой регистрации); повтор — не ошибка."""
    return reg.register(PREFIX, CYCLE, CARD, H, k, "full", code_sha(), params_sha(k, cfg), cal_code_sha(), lambda v: cal_params_sha(k, cfg, v), sel.VARIANTS, CAND[k][1] + "; ряд 2017–2025, h22")


def registered(k: str, cfg: calc.Cfg) -> None:
    reg.registered(PREFIX, k, H, params_sha(k, cfg), code_sha())
