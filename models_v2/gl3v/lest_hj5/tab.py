"""LEST HJ5: таблица ступеней из кадров. `dev_rows` — строка каждой ступени (dev: потеря, бумаги, годы, кризис, допуск); `full_of` — М17 full ступени (ленивый, `crit.walk`).
`FileEngine` отдаёт те же кадры из записанных рядов (проверка `--check` пересобирает таблицы из файлов, обучения нет)."""
from __future__ import annotations

from models_v2.gl3v.common import fix_h_s2 as S2

from . import calc, crit, spec as S


def m17_win(fin, window: str) -> float:
    """М17 ряда в окне dev | full: та же функция, что дала записанные числа (`fix_h_s2._checks`, КЛ уже внутри ряда)."""
    return float(S2._checks([fin], S.H, "KL0", windows=(window,))[window]["M17"])


class FileEngine:
    """Кадры из записанных рядов ступеней (новые, `.0`, записанные) и ссылок (база, точная); full — только если файл есть."""

    def __init__(self, eng: calc.Engine | None = None) -> None:
        self.eng = eng or calc.Engine()

    def final(self, st: S.Step, window: str):
        if st.kind in ("base", "exact"):
            return self.eng.final(st, window)
        return calc.read_series(S.series_path(st, window))

    def has(self, st: S.Step, window: str) -> bool:
        return st.kind in ("base", "exact") or S.series_path(st, window).exists()

    def pick(self, st: S.Step) -> str:
        import json  # noqa: PLC0415
        return json.loads(S.series_path(st, "dev").with_suffix(".json").read_text())["kl"] if st.kind == "rec" else st.kl


def dev_rows(eng) -> list:
    base, exact = eng.final(S.BY_NAME["E2P6"], "dev"), eng.final(S.BY_NAME["E1"], "dev")
    rows = []
    for st in S.LADDER:
        cfg, fin = S.cfg_of(st.raw), eng.final(st, "dev")
        mem = S.members(cfg)
        rows.append({"n": st.n, "name": st.name, "id": st.rid, "kind": st.kind, "kl": eng.pick(st), **S.complexity(st), "d": "d" in mem, "w": "w" in mem, "m": "m" in mem, "J": "J" in mem,
                     "admitted": S.admitted(cfg), "m17_dev": m17_win(fin, "dev"), "m17_full": None, **crit.dev_stats(fin, base, exact)})
    return rows


def full_of(eng):
    def fn(r: dict):
        st = S.BY_NAME[r["name"]]
        if hasattr(eng, "has") and not eng.has(st, "full"):
            return None
        return m17_win(eng.final(st, "full"), "full")
    return fn
