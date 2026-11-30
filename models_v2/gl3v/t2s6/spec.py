"""T2S6: XGBoost h22 — устойчивость рекомендованной `T2S4.Kc` (Ж-323 «устойчивость XGBoost h22»; карточка `S6_CARD.md`). Случай, кандидаты, пути, ключи, регистрация.

База решений (42) — сама рекомендованная `T2S4.Kc` + КЛ0 (вход `rv_m0`, глубина 3, ES-потолок 51, переобучение раз в 2 года, зерно 42): кандидат принимается, если он «не хуже» неё
(потеря ≤ 0,5 %, верхняя 90 % ≤ 1,0 %, dev, (61)). Показатели устойчивости (`ustoj.py`) правило (42) не меняют: печатаются и служат вторичным при равенстве сложности (43).
Движок — `t2s6/calc.py`, калибровка с рамками — `cal.py`, автомат — `chain.py`. Закрытые `t2/*`, `t2s4/*`, `t2s5/*` — только импорт.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s5.case import Case
from models_v2.gl3v.t2s6 import cal, calc

ROOT = Path(__file__).resolve().parents[3]
DOC, OUT, U4 = ROOT / "docs/otchety/gl3v/T2/S6", ROOT / "data/regen/gl3v/T2", ROOT / "data/regen/gl3v/U/T2S4"
CARD = DOC / "S6_CARD.md"
PREFIX, CYCLE, TEAM, H, GOAL = "T2S6", "S6", "T2", 22, 1.100
SEEDS10 = tuple(range(42, 52))  # зёрна объявленные: Z10 и измерение разброса
BASE_CFG = calc.Cfg(22, "F1", 3, 51, None, 2, "json", (42,))  # = T2S4.Kc
KC_FILE = U4 / "Kc_h22_s42.parquet"
KC_META = U4 / "Kc_h22.json"
# id → (измерение, пояснение, изменения поверх базы); порядок внутри измерения — лестница (50), по возрастанию строгости
CAND = {"Z10": ("SEED", "10 зёрен 42–51, потери усредняются (61)", {"seeds": SEEDS10}),
        "M50": ("MCW", "min_child_weight 50 (у базы 5)", {"mcw": 50.0}), "M200": ("MCW", "min_child_weight 200", {"mcw": 200.0}), "M800": ("MCW", "min_child_weight 800", {"mcw": 800.0}),
        "L30": ("LAM", "reg_lambda 30 (у базы 3e-8)", {"lam": 30.0}), "L300": ("LAM", "reg_lambda 300", {"lam": 300.0}), "L3000": ("LAM", "reg_lambda 3000", {"lam": 3000.0}),
        "Gf": ("FIXT", "51 дерево, глубина 3, без ES: обучение на всех закрытых парах до якоря", {"fixed": 51}),
        "Ds": ("DET", "subsample 1,0: обучение без случайной подвыборки строк (результат не зависит от зерна)", {"sub": 1.0}),
        "CB": ("CAL", f"калибровка КЛ3 с рамкой c ∈ [{cal.RAIL_LO}; {cal.RAIL_HI}] поверх ряда базы", {"cal": cal.VARIANT})}
DIMS = ("SEED", "MCW", "LAM", "FIXT", "DET", "CAL")


def stem(C: Case, k: str, stage: str, seed: int) -> str:
    return f"{C.rid(k)}_h{C.h}_{stage}_s{seed}"


def code_files() -> tuple:
    d, s4 = Path(__file__).parent, Path(reg.__file__).parent
    return (d / "calc.py", d / "cal.py", d / "spec.py", s4 / "sel.py", s4 / "reg.py")


@dataclass(frozen=True)
class Case6(Case):
    """Случай S6: калибровка-кандидат регистрируется одним вариантом (KL3r), прочие — шестью (24); число входов — один."""

    def variants(self, cfg) -> tuple:
        return (cal.VARIANT,) if getattr(cfg, "cal", "KL0") == cal.VARIANT else sel.VARIANTS

    def register(self, k: str, cfg, desc: str) -> int:
        """Карточка (при первой), ряд dev и варианты калибровки на собственном ряде; повтор — не ошибка. Возвращает число новых строк."""
        cs = reg.sha_files([self.card])
        rows = [(f"{self.prefix}.CARD", "dev", cs, cs, f"карточка `{self.card.name}`; не конфигурация"),
                (self.rid(k), "dev", self.code_sha(), self.params_sha(k, cfg), f"{desc}; ряд dev 2017–2021, h{self.h}, зёрен {len(cfg.seeds)}")]
        rows += [(f"{self.rid(k)}.{v}", "dev", self.cal_code_sha(), self.cal_params_sha(k, cfg, v), f"калибровка {v} на собственном ряде {self.rid(k)} (37)") for v in self.variants(cfg)]
        return self._rows(rows)

    def need_ids(self, k: str, cfg) -> list:
        return [self.rid(k)] + [f"{self.rid(k)}.{v}" for v in self.variants(cfg)]

    def mtimes(self) -> dict:
        out = {}
        for k in list(self.cand) + [f"K{m}" for m in range(2, 7)]:
            for st, i in (("dev", self.rid(k)), ("add", f"{self.rid(k)}.full")):
                if k in self.reuse and st == "dev":
                    continue
                fs = self.files(k, st, self.seeds_of(k))
                if fs and all(p.exists() for p in fs):
                    out[i] = min(p.stat().st_mtime for p in fs)
        return out

    def seeds_of(self, k: str) -> tuple:
        return tuple(self.cand[k][2].get("seeds", (42,))) if k in self.cand else (42,)


def case() -> Case6:
    return Case6(prefix=PREFIX, team=TEAM, cycle=CYCLE, h=H, goal=GOAL, doc=DOC, out=OUT, card=CARD, decisions=DOC / "decisions.json", base_label="T2S4.Kc", rec_label="T2S4.Kc",
                 exact_label="T2S4.Kc", base_kl="KL0", base_cfg=BASE_CFG, base_dev=(KC_FILE,), base_add=None, cand=CAND, dims=DIMS, stem_fn=stem, suffix_fmt="{k}", code_files=code_files(),
                 engine_sha=steps.code_sha, n_inputs_fn=lambda cfg: 1, rec_cfg=BASE_CFG, rec_meta=(KC_META,), state={"engine": "xgboost", "lam_unit": "hessian"},
                 reuse={"CB": (KC_FILE,)}, seeds=(42,))


C = case()


def only_rail(cfg) -> bool:
    return getattr(cfg, "cal", "KL0") == cal.VARIANT
