"""T3S4: LightGBM h5 — дополнительное упрощение (`S4_CARD.md`): случай, лестницы, пути рядов. Движок — `t3s4/fit.py`, автомат — `t2s5/lad.py`, регистрация — `t2s5/case.py`.

База решений — `T3S2.R2` + КЛ1, три зерна (она же точная); действующая рекомендованная — `T3S3.h5.S1` (её зерно 42). GF250 — решение по готовому ряду ABL (вход, не расчёт).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5.case import Case, SEEDS
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s4 import fit

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT = ROOT / "docs/otchety/gl3v/T3/S4", ROOT / "data/regen/gl3v/T3"
CARD = DOC / "S4_CARD.md"
PREFIX, CYCLE, TEAM, H, GOAL = "T3S4", "S4", "T3", 5, 0.800
BASE_CFG = fit.Cfg(None, "es", 2, "ALL", SEEDS)
CAND = {"F20": ("FEAT", "20 признаков: без rv_annualized, bv_annualized, jump_annualized (монотонные дубли)", {"cols": "F20"}),
        "F19": ("FEAT", "19 признаков: ещё без bv (RV = BV + J)", {"cols": "F19"}),
        "F17": ("FEAT", "17 признаков: ещё без volume и close (уровни ликвидности и цены)", {"cols": "F17"}),
        "F15": ("FEAT", "15 признаков: ещё без rskew и rkurt (высшие моменты)", {"cols": "F15"}),
        "F12": ("FEAT", "12 признаков: ещё без rv_morning, rv_midday, rv_evening (внутридневной профиль)", {"cols": "F12"}),
        "GF250": ("TREES", "250 деревьев у всех моделей, без ES, обучение без бывшего блока ES (готовый ряд ABL)", {"n": 250, "train": "fit"}),
        "GF150": ("TREES", "150 деревьев у всех моделей, без ES, обучение без бывшего блока ES", {"n": 150, "train": "fit"}),
        "GF100": ("TREES", "100 деревьев у всех моделей, без ES, обучение без бывшего блока ES", {"n": 100, "train": "fit"})}
ABL = [OUT / f"T3S3.h5.ABL.h5.s{s}.parquet" for s in SEEDS]


def stem(C: Case, k: str, stage: str, seed: int) -> str:
    """Канон каталога T3: `<id реестра>.h5.s<зерно>`; у добавки id — `…<k>.full` (так читают тесты каталога, `test_gl3v_t3_real`)."""
    return f"{C.rid(k)}" + (".full" if stage == "add" else "") + f".h5.s{seed}"


def code_files() -> tuple:
    d, t5, s4 = Path(__file__).parent, Path(reg.__file__).parent.parent / "t2s5", Path(reg.__file__).parent
    return (d / "spec.py", d / "fit.py", t5 / "case.py", t5 / "lad.py", s4 / "sel.py", s4 / "reg.py")


def case() -> Case:
    return Case(prefix=PREFIX, team=TEAM, cycle=CYCLE, h=H, goal=GOAL, doc=DOC, out=OUT, card=CARD, decisions=DOC / "decisions.json", base_label="T3S2.R2", rec_label="T3S3.h5.S1",
                exact_label="T3S2.R2", base_kl="KL1", base_cfg=BASE_CFG, base_dev=tuple(OUT / f"T3S2.R2.h5.s{s}.parquet" for s in SEEDS),
                base_add=tuple(OUT / f"T3S2.R2.full.h5.s{s}.parquet" for s in SEEDS), cand=CAND, dims=("FEAT", "TREES"), stem_fn=stem, suffix_fmt="h{h}.{k}", code_files=code_files(),
                engine_sha=lambda: eng.code_sha(eng.__file__), n_inputs_fn=fit.n_inputs, rec_cfg=replace(BASE_CFG, seeds=(42,)), rec_meta=(OUT / "T3S3.h5.S1.h5.s42.json", OUT / "T3S3.h5.S1.full.h5.s42.json"), state={"engine": "lightgbm", "state": fit.STATE}, reuse={"GF250": tuple(ABL)})


C = case()
