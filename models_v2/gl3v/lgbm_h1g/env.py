"""Среда реальных данных пакета: `lgbm_h1f.real.Env` с таблицей признаков, умеющей бары full (`table.build`). Остальное — как у `lgbm_h1f`.

Чтения входов — только через `access.source` (предикат даты при чтении панели и признаков), баров — через `bars.load_bars` (предикат при чтении).
`reads` — журнал чтений: панель/признаки (путь, граница) и бары (бумага, граница, число прочитанных пакетов).
"""
from __future__ import annotations

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.lgbm_h1f import access, real
from models_v2.gl3v.lgbm_h1g import spec, table
from models_v2.gl3v.t3 import c2core


class Env(real.Env):
    def inputs(self, c: spec.S.Cand) -> tuple:
        """((pr, X, y, off, valid, cols), таблица признаков): панель и матрица читаются с предикатом по дате; бары — только если у кандидата они есть."""
        with access.source(self.ext, access.limit_of(self.scope)) as sh:
            inp = c2core.matrix2(1, self.spec()["feat"], "ln", self.scope)
            panel = data.load(self.scope, "diss")
        self.reads += sh.calls
        pr = inp[0]
        if self.scope == "dev":
            guard.check_dates(pr, ("date", "tp"))
        elif max(pr["date"].max(), pr["tp"].max()) >= spec.FWD_FROM:
            raise RuntimeError("в панели full есть даты ≥ 2026-03-02")
        bar_reads: list = []
        F = table.build(c, panel, self.ext, self.scope, bar_reads)
        self.reads += [("bars",) + r for r in bar_reads]
        return inp, F
