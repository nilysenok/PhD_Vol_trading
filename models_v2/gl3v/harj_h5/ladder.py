"""HARJ H5: ряды ступеней. `Ladder.final(step, window)` — кадр ступени (dev | full): ступени 1а…5 считаются движком (МНК одной спецификации кэшируется: 1в и 2 делят подгонку, 4 и 5 — тоже),
ступень 5 — слой КЛ1 (`t1s.s_calc.calibrate`: множитель по закрытым парам t⁺ ≤ d) поверх МНК ступени 4 БЕЗ σ̂²/2; ступень 6 — готовый ряд точной версии (читается, не пересчитывается).
`FileLadder` отдаёт те же кадры из записанных рядов (`--check`, обучения нет)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.t1s import s_calc as C1
from models_v2.gl3v.upr11 import harj as H11

from . import engine as E, spec as S


def read_series(path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["date"] = pd.to_datetime(d["date"])
    return E.guard_dates(d)


def exact_frame(window: str) -> pd.DataFrame:
    """Готовый ряд точной версии `T1c10.E1` + КЛ1 (`FIX_h5.json`), окно dev | full; читается без пересчёта."""
    return E.guard_dates(sser.read_frame(S.EXACT_FILES[window]))


class Ladder:
    def __init__(self) -> None:
        self.panels, self.fcs, self.frames = {}, {}, {}

    def panel(self, scope: str) -> pd.DataFrame:
        if scope not in self.panels:
            p = H11.panel(scope)
            self.panels[scope] = E.guard_dates(p[p["date"] <= E.LAST].reset_index(drop=True))
        return self.panels[scope]

    def mnk(self, st: S.Step, scope: str) -> pd.DataFrame:
        """Подгонка и прогнозы спецификации ступени (σ̂² считается всегда; применяет её только ступень «σ̂²/2»); одинаковые МНК соседних ступеней не пересчитываются."""
        rv = "d_wm" if st.wm else "dwm"
        key = (st.forma, st.svob, rv, st.k, scope)
        if key not in self.fcs:
            self.fcs[key] = E.forecast(self.panel(scope), st.forma, st.svob, rv, st.forma == "ln", st.k, list(wf.STEPS[scope]))
        return self.fcs[key]

    def final(self, st: S.Step, window: str) -> pd.DataFrame:
        """Итоговый кадр ступени: date, ticker, rv, f, tp (+ repl у 1а…5)."""
        if st.ready:
            return exact_frame(window)
        key = (st.n, window)
        if key not in self.frames:
            fr = E.frame(self.mnk(st, window), st.forma, st.sig)
            self.frames[key] = C1.calibrate(fr, S.H, "KL1") if st.kal == "KL1" else fr
        return E.guard_dates(self.frames[key])


class FileLadder:
    """Кадры из записанных рядов (1а…5) и готового ряда (6); full — только если файл есть."""

    def final(self, st: S.Step, window: str) -> pd.DataFrame:
        return exact_frame(window) if st.ready else read_series(S.series_path(st, window))

    def has(self, st: S.Step, window: str) -> bool:
        return st.ready or S.series_path(st, window).exists()
