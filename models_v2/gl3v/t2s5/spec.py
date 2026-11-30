"""T2S5: XGBoost h1, h5, h22 — случаи (база решений, лестницы по `S5_CARD.md`, пути рядов). Движок — `t2s5/calc.py`, автомат — `t2s5/lad.py`, регистрация — `t2s5/case.py`.

База решений — спецификация действующей рекомендованной, три зерна: h1 `T2S3.G120` (рекомендованная `T2S3.S1` — её зерно 42), h5 `T2S2.D1`, h22 `T2S4.D3` (рекомендованная `T2S4.Kc` — её зерно 42).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5 import calc
from models_v2.gl3v.t2s5.case import Case, SEEDS

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT, U = ROOT / "docs/otchety/gl3v/T2/S5", ROOT / "data/regen/gl3v/T2", ROOT / "data/regen/gl3v/U"
CARD = DOC / "S5_CARD.md"
PREFIX, CYCLE, TEAM, HS = "T2S5", "S5", "T2", (1, 5, 22)
GOAL = {1: 0.390, 5: 0.930, 22: 1.100}
BASE_CFG = {1: calc.Cfg(1, "ALL", 8, 764, 120, 1, "json", SEEDS), 5: calc.Cfg(5, "F8", 1, 1000, None, 1, "h0", SEEDS), 22: calc.Cfg(22, "F1", 3, 51, None, 2, "json", SEEDS)}
CAND = {1: {"F202": ("FEAT", "202 входа: без МАКРО (32 месячных ряда и их производные)", {"cols": "X202"}),
            "F122": ("FEAT", "122 входа: ВЛАД + ИНДЕКСЫ (без МИР)", {"cols": "X122"}),
            "F23": ("FEAT", "23 входа: только собственные признаки бумаги", {"cols": "X23"}),
            "F8": ("FEAT", "8 входов: ядро HAR-J (rv, rv_w0, rv_m0, jump, jump_annualized, jump_lag1, jump_lag5, jump_lag22)", {"cols": "J8"}),
            "G80": ("TREES", "80 деревьев для всех лет, без ES, обучение на всех закрытых парах", {"fixed": 80}),
            "G50": ("TREES", "50 деревьев для всех лет, без ES", {"fixed": 50}),
            "G30": ("TREES", "30 деревьев для всех лет, без ES", {"fixed": 30}),
            "D4": ("DEPTH", "глубина 4 (при 120 деревьях без ES)", {"depth": 4}),
            "D3": ("DEPTH", "глубина 3 (после принятой D4)", {"depth": 3})},
        5: {"F7": ("FEAT", "7 входов: без `jump_annualized` (монотонный дубль скачка)", {"cols": "F7"}),
            "F4": ("FEAT", "4 входа: RV дня, недели, месяца и скачок дня", {"cols": "F4"}),
            "F3": ("FEAT", "3 входа: RV дня, недели, месяца (HAR-RV)", {"cols": "F3"}),
            "T300": ("TREES", "потолок ES 300 деревьев", {"cap": 300}), "T200": ("TREES", "потолок ES 200 деревьев", {"cap": 200}), "T150": ("TREES", "потолок ES 150 деревьев", {"cap": 150}),
            "R2": ("REFIT", "переобучение раз в 2 года", {"refit": 2}), "R3": ("REFIT", "переобучение раз в 3 года", {"refit": 3})},
        22: {"D2": ("DEPTH", "глубина 2", {"depth": 2}),
             "T40": ("TREES", "потолок ES 40 деревьев", {"cap": 40}), "T30": ("TREES", "потолок ES 30 деревьев", {"cap": 30}),
             "R3": ("REFIT", "переобучение раз в 3 года (якоря 2017, 2020, 2023)", {"refit": 3})}}
DIMS = {1: ("FEAT", "TREES", "DEPTH"), 5: ("FEAT", "TREES", "REFIT"), 22: ("DEPTH", "TREES", "REFIT")}
BASE = {1: ("T2S3.G120", "T2S3.S1", "T2S3.S1", "KL1", 1, [U / f"T2S3/G120_h1_dev_s{s}.parquet" for s in SEEDS], [U / f"T2S3/G120_h1_add_s{s}.parquet" for s in SEEDS]),
        5: ("T2S2.D1", "T2S2.D1", "T2U.Kv.r2", "KL1", 3, [U / f"T2S2/D1_h5_s{s}.parquet" for s in SEEDS], None),
        22: ("T2S4.D3", "T2S4.Kc", "T2S4.Kc", "KL0", 1, [U / f"T2S4/D3_h22_s{s}.parquet" for s in SEEDS], None)}


REC_CFG = {1: replace(BASE_CFG[1], seeds=(42,)), 5: BASE_CFG[5], 22: replace(BASE_CFG[22], seeds=(42,))}  # T2S3.S1 = G120 с зерном 42; T2S2.D1; T2S4.Kc = D3 с зерном 42
REC_META = {1: [U / "T2S3/S1_h1_dev.json", U / "T2S3/S1_h1_add.json"], 5: [U / "T2S2/D1_h5.json"], 22: [U / "T2S4/Kc_h22.json"]}


def stem(C: Case, k: str, stage: str, seed: int) -> str:
    return f"{C.rid(k)}_h{C.h}_{stage}_s{seed}"


def code_files() -> tuple:
    d, s4 = Path(__file__).parent, Path(reg.__file__).parent
    return (d / "case.py", d / "spec.py", d / "calc.py", d / "lad.py", s4 / "sel.py", s4 / "reg.py")


def case_of(h: int) -> Case:
    lab, rec, exact, kl, rs, dev, add = BASE[h]
    return Case(prefix=PREFIX, team=TEAM, cycle=CYCLE, h=h, goal=GOAL[h], doc=DOC, out=OUT, card=CARD, decisions=DOC / f"decisions_h{h}.json", base_label=lab, rec_label=rec,
                exact_label=exact, base_kl=kl, base_cfg=BASE_CFG[h], base_dev=tuple(dev), base_add=tuple(add) if add else None, cand=CAND[h], dims=DIMS[h], stem_fn=stem,
                suffix_fmt="{k}", code_files=code_files(), engine_sha=steps.code_sha, n_inputs_fn=calc.n_inputs, rec_cfg=REC_CFG[h], rec_meta=tuple(REC_META[h]), state={"engine": "xgboost"})


CASES = {h: case_of(h) for h in HS}
