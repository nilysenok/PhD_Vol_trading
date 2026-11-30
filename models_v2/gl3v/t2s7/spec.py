"""T2S7: XGBoost h22 — потолок ранней остановки (ES) как УЛУЧШЕНИЕ против `T2S4.Kc` (Ж-323 «устойчивость XGBoost h22»; карточка `S7_CARD.md`). Случай, кандидаты, пути, ключи, регистрация.

База — спецификация `T2S4.Kc` (вход `rv_m0`, глубина 3, ES-потолок 51, переобучение раз в 2 года) на трёх зёрнах 42–44: ряды `T2S4.D3` (у зерна 42 побитно равны `Kc`, проверяет `run control`).
Кандидат принимается как улучшение, если проходит A1–A7 (`t2.rule.compare`, карточка C1, разд. 4.2) на строгом dev (t⁺ ≤ 31.12.2021, (70)) против базы на тех же зёрнах (`dec.py`).
Движок — `t2s6/calc.py` (параметр `cap`), калибровка (24) — на собственном ряде (`t2s4/sel.py`). Закрытые `t2/*`, `t2s4/*`, `t2s5/*`, `t2s6/*` — только импорт.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from models_v2.gl3v.t2 import rule, steps
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s5 import calc as c5
from models_v2.gl3v.t2s5.case import Case
from models_v2.gl3v.t2s6 import calc

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT, U4 = ROOT / "docs/otchety/gl3v/T2/S7", ROOT / "data/regen/gl3v/T2", ROOT / "data/regen/gl3v/U/T2S4"
CARD = DOC / "S7_CARD.md"
PREFIX, CYCLE, TEAM, H, GOAL, THR = "T2S7", "S7", "T2", 22, 1.100, 1.0
SEEDS = (42, 43, 44)
BASE_CFG = calc.Cfg(22, "F1", 3, 51, None, 2, "json", SEEDS)  # спецификация Kc на трёх зёрнах (= T2S4.D3)
REC_CFG = replace(BASE_CFG, seeds=(42,))  # действующая рекомендованная T2S4.Kc (одно зерно)
BASE_FILES = tuple(U4 / f"D3_h22_s{s}.parquet" for s in SEEDS)
KC_FILE, KC_META = U4 / "Kc_h22_s42.parquet", U4 / "Kc_h22.json"
# id → (измерение, пояснение, изменения поверх базы); порядок = порядок простоты (число листьев растёт с потолком), по нему выбирается победитель
CAND = {"E80": ("CAP", "ES-потолок 80 (у базы 51)", {"cap": 80}), "E120": ("CAP", "ES-потолок 120", {"cap": 120})}
ORDER = tuple(CAND)


def stem(C: Case, k: str, stage: str, seed: int) -> str:
    return f"{C.rid(k)}_h{C.h}_{stage}_s{seed}"


def code_files() -> tuple:
    d, s4, s5, s6 = Path(__file__).parent, Path(reg.__file__).parent, Path(c5.__file__).parent, Path(calc.__file__).parent
    return (s6 / "calc.py", s5 / "calc.py", d / "spec.py", d / "dec.py", s4 / "sel.py", s4 / "reg.py", Path(rule.__file__))


def case() -> Case:
    return Case(prefix=PREFIX, team=TEAM, cycle=CYCLE, h=H, goal=GOAL, doc=DOC, out=OUT, card=CARD, decisions=DOC / "decisions.json", base_label="T2S4.Kc", rec_label="T2S4.Kc", exact_label="T2S4.Kc",
                base_kl="KL0", base_cfg=BASE_CFG, base_dev=BASE_FILES, base_add=None, cand=CAND, dims=("CAP",), stem_fn=stem, suffix_fmt="{k}", code_files=code_files(), engine_sha=steps.code_sha,
                n_inputs_fn=lambda cfg: 1, rec_cfg=REC_CFG, rec_meta=(KC_META,), state={"engine": "xgboost", "rule": "A1-A7 t2.rule.compare", "thr": THR, "window": "strict t+ <= 2021-12-31"}, seeds=SEEDS)


C = case()
