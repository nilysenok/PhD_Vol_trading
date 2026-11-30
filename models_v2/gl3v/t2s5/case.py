"""T2S5 / T3S4: «случай» (модель, h) — база решений, лестницы, пути рядов, ключи (Д5) и регистрация до счёта.

Общий код XGBoost (`t2s5`) и LightGBM (`t3s4`): движки обучения свои, выбор, калибровка и реестр — общие (`t2s4/{sel,reg}`).
Спецификация ступени — dataclass `Cfg` движка; `cand[id] = (измерение, пояснение, изменения поверх базы)`; ступени лестницы идут по порядку объявления.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3 import keys

DEV_YEARS, ADD_YEARS = tuple(range(2017, 2022)), tuple(range(2022, 2026))
STAGE = {"dev": DEV_YEARS, "add": ADD_YEARS}
SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class Case:
    prefix: str
    team: str
    cycle: str
    h: int
    goal: float
    doc: Path
    out: Path
    card: Path
    decisions: Path
    base_label: str  # спецификация базы решений (3 зерна)
    rec_label: str  # действующая рекомендованная (то же, одно зерно)
    exact_label: str  # точная версия (92): не меняется, только справка
    base_kl: str
    base_cfg: Any
    base_dev: tuple  # ряды базы по зёрнам (dev; у h5/h22 XGBoost — все годы одним файлом)
    base_add: tuple | None  # добавка 2022–2025 по зёрнам или None
    cand: dict
    dims: tuple
    stem_fn: Callable  # (case, k, stage, seed) -> имя файла без расширения
    suffix_fmt: str  # окончание id реестра: "{k}" | "h{h}.{k}"
    code_files: tuple
    engine_sha: Callable
    n_inputs_fn: Callable = None  # (cfg) -> число входов версии
    rec_cfg: Any = None  # спецификация действующей рекомендованной (её зёрна, входы)
    rec_meta: tuple = ()  # мета её рядов (сведения о моделях: листья, деревья, время), dev и добавка
    state: dict = field(default_factory=dict)
    reuse: dict = field(default_factory=dict)  # id ступени -> готовые ряды dev по зёрнам (вход, не расчёт)
    seeds: tuple = SEEDS

    @property
    def rec_seeds_n(self) -> int:
        return len(self.rec_cfg.seeds)

    def n_inputs(self, cfg: Any) -> int:
        return int(self.n_inputs_fn(cfg))

    # --- имена -----------------------------------------------------------
    def rsuf(self, k: str) -> str:
        return self.suffix_fmt.format(k=k, h=self.h)

    def rid(self, k: str) -> str:
        return f"{self.prefix}.{self.rsuf(k)}"

    def label(self, k: str) -> str:
        return self.base_label if k == "B" else self.rid(k)

    def ladder(self, dim: str) -> list:
        return [k for k, v in self.cand.items() if v[0] == dim]

    def files(self, k: str, stage: str, seeds: tuple | None = None) -> list:
        seeds = self.seeds if seeds is None else seeds
        if k in self.reuse and stage == "dev":
            return [Path(p) for p, s in zip(self.reuse[k], self.seeds) if s in seeds]
        return [self.out / f"{self.stem_fn(self, k, stage, s)}.parquet" for s in seeds]

    def meta_path(self, k: str, stage: str, seed: int) -> Path:
        return self.files(k, stage, (seed,))[0].with_suffix(".json")

    def control_path(self) -> Path:
        return self.out / f"{self.prefix}.B_control_h{self.h}.json"

    # --- спецификации ----------------------------------------------------
    def cfg_of(self, k: str) -> Any:
        return replace(self.base_cfg, **self.cand[k][2])

    def combo_cfg(self, tips: dict) -> Any:
        ch = {}
        for k in tips.values():
            ch.update(self.cand[k][2])
        return replace(self.base_cfg, **ch)

    @staticmethod
    def seed_cfg(cfg: Any) -> Any:
        """S1: та же спецификация, одно зерно 42 (объявлено, не выбирается по потерям (61))."""
        return replace(cfg, seeds=(42,))

    # --- ключи (Д5, № 214) -----------------------------------------------
    def code_sha(self) -> str:
        return reg.sha_obj([reg.sha_files(self.code_files), self.engine_sha()])

    def cal_code_sha(self) -> str:
        from models_v2.gl3v.kal import spec as kspec
        return reg.sha_obj([kspec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")), reg.sha_files(self.code_files)])

    def params_sha(self, k: str, cfg: Any, stage: str = "dev") -> str:
        """Ключ ряда: id, полная спецификация, состояние движка, этап и годы, база, sha карточки и данных; у готового ряда (reuse) — sha его файлов."""
        pre = reg.sha_files(self.reuse[k]) if k in self.reuse and stage == "dev" else None
        return reg.sha_obj({"id": k, "cfg": asdict(cfg), "state": self.state, "stage": stage, "years": STAGE[stage], "base": f"{self.base_label}+{self.base_kl}",
                            "card": reg.sha_files([self.card]), "data": keys.data_sha(), "ready": pre})

    def cal_params_sha(self, k: str, cfg: Any, v: str) -> str:
        return reg.sha_obj({"series": self.rid(k), "variant": v, "rule": "(24)", "h": self.h, "params": self.params_sha(k, cfg)})

    # --- регистрация до счёта --------------------------------------------
    def _rows(self, rows: list) -> int:
        n, have = 0, reg.have(self.h)
        for i, sc, c, p, note in rows:
            if i not in have:
                reestr.register(i, self.team, self.cycle, sc, c, p, note, h=self.h)
                n += 1
        return n

    def register(self, k: str, cfg: Any, desc: str) -> int:
        """Карточка (при первой), ряд dev и шесть калибровок на собственном ряде; повтор — не ошибка. Возвращает число новых строк."""
        cs = reg.sha_files([self.card])
        rows = [(f"{self.prefix}.CARD", "dev", cs, cs, f"карточка `{self.card.name}`; не конфигурация"),
                (self.rid(k), "dev", self.code_sha(), self.params_sha(k, cfg), f"{desc}; ряд dev 2017–2021, h{self.h}, зёрен {len(cfg.seeds)}")]
        rows += [(f"{self.rid(k)}.{v}", "dev", self.cal_code_sha(), self.cal_params_sha(k, cfg, v), f"калибровка {v} на собственном ряде {self.rid(k)} (37)") for v in sel.VARIANTS]
        return self._rows(rows)

    def register_full(self, k: str, cfg: Any) -> int:
        """Добавка 2022–2025 принятой ступени — после решения; повтор — не ошибка."""
        return self._rows([(f"{self.rid(k)}.full", "full", self.code_sha(), self.params_sha(k, cfg, "add"), f"шаги 2022–2025 принятой ступени {k}")])

    def registered(self, k: str, cfg: Any, stage: str = "dev") -> None:
        """Расчёт ряда разрешён только по зарегистрированной паре с тем же ключом и кодом; иначе отказ до любой записи."""
        i = self.rsuf(k) if stage == "dev" else f"{self.rsuf(k)}.full"
        reg.registered(self.prefix, i, self.h, self.params_sha(k, cfg, stage), self.code_sha())

    def desc(self, k: str) -> str:
        if k in self.cand:
            return self.cand[k][1]
        return "одно зерно 42 на вершине принятых (61)" if k == "S1" else "сочетание вершин принятых лестниц"

    def mtimes(self) -> dict:
        """id реестра → время записи ряда (готовые ряды reuse — вход, в порядок не входят)."""
        out = {}
        for k in list(self.cand) + ["S1"] + [f"K{m}" for m in range(2, 6)]:
            for st, i in (("dev", self.rid(k)), ("add", f"{self.rid(k)}.full")):
                if k in self.reuse and st == "dev":
                    continue
                fs = self.files(k, st, (42,) if k == "S1" else None)
                if all(p.exists() for p in fs):
                    out[i] = min(p.stat().st_mtime for p in fs)
        return out
