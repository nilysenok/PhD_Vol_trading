"""Р8-ABL, лист ABL-6: значимость вариантов абляции против самостоятельных моделей (методика `STAT_CARD.md`, толкования (98), (126), (127), (131)) — ворота «не в ущерб статистическому превосходству».

Тот же код, что у выпуска R10 (`stat.core`, `stat.final_stat`, `stat.r10_oos`): DM (HLN, Бартлетт, одностороннее «вариант лучше»), окно full 2017–2025 и окно 2022–2025 (t⁺ ≥ 01.01.2022, вне окна выбора; не отложенная выборка), бутстрап p — на full.
Базы — точные версии трёх самостоятельных моделей из снимка `STAT/INPUTS/final_FIX.json` (R10; `final_rows.base_frames`). Холм — тем же основным семейством из 9 гипотез (m = 9, `final_stat.FAMILIES`):
остальные 6 p берутся из `STAT/R10_ZNACH.csv` без изменения, три p горизонта h заменяются p варианта. «Сильнейшая самостоятельная» — база с наименьшей М17 full на горизонте (`R10_ZNACH.csv`).
Подтверждена: full — `final_stat.status_of(p_holm, p_boot)` = «по принятому критерию» (p бутстрапа считается для сильнейшей базы); 2022–2025 — p Холма DM < 0,05. Ворота: вариант не вправе ухудшить статус базы в паре.
Читает только сохранённые ряды; данные ≥ 2026-03-02 не читаются; ничего не пишет."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.stat import core, final_rows as R, final_stat as FS, r10_oos as O, series as S

ROOT = Path(__file__).resolve().parents[3]
ZCSV = ROOT / "docs/otchety/gl3v/STAT/R10_ZNACH.csv"
MODELS = ("HAR-J", "XGBoost", "LightGBM")
HYP = {"H1.4": "HAR-J", "H1.5": "XGBoost", "H1.6": "LightGBM"}
ALPHA = 0.05
FULL_YES = FS.STATUS[2]


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def family_rows(path: Path = ZCSV) -> dict:
    """{(h, модель): {p_full, p_oos, m17_base}} — девять строк основного семейства окна full из R10_ZNACH.csv."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Окно"] == "full" and r["Семейство"].startswith("точная"):
                out[(int(r["h"]), HYP[r["Гипотеза"]])] = dict(p_full=_num(r["p (односторонний)"]), p_oos=_num(r["p, 2022–2025"]), m17_base=_num(r["М17 базы"]))
    if len(out) != 9:
        raise ValueError(f"в {path.name} строк основного семейства full: {len(out)}, ожидалось 9")
    return out


def strongest(fam: dict, h: int) -> str:
    return min(MODELS, key=lambda m: fam[(h, m)]["m17_base"])


def holm9(fam: dict, h: int, p_full: dict, p_oos: dict) -> tuple:
    """Холм m = 9 с заменой трёх p горизонта h: -> ({модель: p Холма full}, {модель: p Холма 2022–2025})."""
    def adj(key, new):
        keys = [(hh, m) for hh in (1, 5, 22) for m in MODELS]
        p = [new[m] if hh == h else fam[(hh, m)][key] for hh, m in keys]
        a = FS.holm_decl(p, "main")
        return {m: float(a[keys.index((h, m))]) for m in MODELS}
    return adj("p_full", p_full), adj("p_oos", p_oos)


def frame_of(key: pd.DataFrame, lnf) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(key["date"]).to_numpy(), "ticker": key["ticker"].to_numpy(), "rv": np.asarray(key["y"], float), "f": np.exp(np.asarray(lnf, float))})


class Ctx:
    """Контекст значимости: снимок R10, панель full, базы и ключи окна 2022–2025 по горизонтам; строится один раз (`with` — снимок активен)."""

    def __init__(self, root: Path = ROOT):
        self.snap = json.loads((root / O.FINAL_SNAP).read_text(encoding="utf-8"))
        self.fam = family_rows(root / "docs/otchety/gl3v/STAT/R10_ZNACH.csv")
        self._cm = None
        self.keys, self.bases = {}, {}

    def __enter__(self):
        self._cm = S.use_snapshot(self.snap)
        self._cm.__enter__()
        panel = data.load("full")
        for h in (1, 5, 22):
            self.keys[h] = O.oos_keys(data.pairs(panel, h))
            self.bases[h] = {m: R.base_frames(h, m, "full", "exact") for m in MODELS}
        return self

    def __exit__(self, *a):
        return self._cm.__exit__(*a)

    def pair(self, h: int, key: pd.DataFrame, lnf, model: str, boot: bool = False) -> dict:
        L = core.pair_losses([frame_of(key, lnf)], self.bases[h][model][0], h, "full")
        core.require_years(L, "full")
        r = FS.pair_stats(L, h) if boot else core.dm_m17([], [], h, L=L)
        oos = O.oos_stat(O.oos_window(L, self.keys[h]), h)
        return dict(m17=float(r["m17_new"] if boot else r["m17_a"]), m17_base=float(r["m17_base"] if boot else r["m17_b"]), delta_pct=float(r["delta_pct"] if boot else r["rel_pct"]), p=float(r["p1"]),
                    p_boot=float(r["p_boot"]) if boot else None, base_id=self.bases[h][model][1], m17_oos=oos["m17_new"], m17_base_oos=oos["m17_base"], delta_oos=oos["delta_pct"], p_oos=float(oos["p1"]))

    def variant(self, h: int, key: pd.DataFrame, lnf) -> dict:
        """Три базы, Холм m = 9, статусы по сильнейшей; бутстрап p (B = 9999, seed `boot.SEED`) — у сильнейшей базы."""
        st = strongest(self.fam, h)
        res = {m: self.pair(h, key, lnf, m, m == st) for m in MODELS}
        hf, ho = holm9(self.fam, h, {m: res[m]["p"] for m in MODELS}, {m: res[m]["p_oos"] for m in MODELS})
        for m in MODELS:
            res[m] |= dict(p_holm=hf[m], p_holm_oos=ho[m])
        s = res[st]
        full_status = FS.status_of(s["p_holm"], s["p_boot"])
        return dict(strongest=st, by_base=res, full_status=full_status, full_yes=full_status == FULL_YES, oos_yes=bool(s["p_holm_oos"] < ALPHA))


def gate(base: dict, var: dict) -> dict:
    """Ворота (131): статус не ухудшен ни на full, ни на 2022–2025 (если у базы «подтверждена», вариант обязан остаться «подтверждена»)."""
    bad = [w for w, k in (("full", "full_yes"), ("2022–2025", "oos_yes")) if base[k] and not var[k]]
    return dict(ok=not bad, degraded=bad)
