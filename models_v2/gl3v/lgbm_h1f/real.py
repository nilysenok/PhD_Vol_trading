"""Среда реальных данных: единственное место, где читаются входы с диска. Чтения идут только через `access.source` (предикат по дате при чтении).

`Env("dev", ext)` — граница date ≤ 2021-12-31 (для `--dev-equal`); `Env("full", ext)` — date < 2026-03-02 (для `--gate`). Методы `inputs`, `spec`, `base`, `saved`
образуют интерфейс, который в тестах заменяется синтетической средой. Базовый ряд F2f full читается как в выпуске (`lgbm_itog.load.load_fix`).
"""
from __future__ import annotations

from pathlib import Path

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.lgbm_h1f import access, devcmp, pipe, spec, table
from models_v2.gl3v.lgbm_itog import load
from models_v2.gl3v.t3 import c2core


class Env:
    def __init__(self, scope: str, ext: Path = spec.EXT):
        if scope not in ("dev", "full"):
            raise ValueError(scope)
        self.scope, self.ext = scope, Path(ext)
        self.years = spec.STEPS_DEV if scope == "dev" else spec.STEPS_FULL
        self.reads: list = []

    def spec(self) -> dict:
        return pipe.spec_full()

    def inputs(self, c: spec.Cand) -> tuple:
        """((pr, X, y, off, valid, cols), таблица признаков): панель и матрица читаются с предикатом по дате."""
        with access.source(self.ext, access.limit_of(self.scope)) as sh:
            inp = c2core.matrix2(1, self.spec()["feat"], "ln", self.scope)
            panel = data.load(self.scope, "diss")
        self.reads += sh.calls
        pr = inp[0]
        if self.scope == "dev":
            guard.check_dates(pr, ("date", "tp"))
        elif max(pr["date"].max(), pr["tp"].max()) >= spec.FWD_FROM:
            raise RuntimeError("в панели full есть даты ≥ 2026-03-02")
        return inp, table.build(c, panel, self.ext, self.scope)

    def base(self):
        """Ряд F2f full (date, ticker, rv, f): манифест FIX_h1, версия T3c5.F2f / KL0."""
        frames, _ = load.load_fix(load.fix_entry(1, "T3c5.F2f", "KL0"), self.ext)
        return frames[0]

    def saved(self, c: spec.Cand) -> dict:
        return devcmp.saved_dev(c)
