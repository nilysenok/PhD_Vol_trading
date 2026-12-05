"""Эталон dev-equal: ряд диагностики аналитика (`docs/plany/lgbm/gipotezy_h5_r2/diag/r2.py`, `r2lib.py`, `r2score.py`; база — `gipotezy_h5/diag/h5lib.py`).

Код диагностики подключается по пути (в замыкание sha кода не входит — это эталон, а не код ворот); его sha256 записывается в отметку. Читает только dev и ряды теста 2019.
`reference(paths)` -> {"dev": [кадры date, ticker, G по зёрнам], "m17_dev", "m17_dev_base", "t19", "t19_base", "files": {имя: sha256}}.
"""
from __future__ import annotations

import hashlib
import sys

from models_v2.gl3v.lgbm_h5a import spec

FILES = ("r2.py", "r2lib.py", "r2score.py")


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def reference(paths: spec.Paths) -> dict:
    if str(spec.DIAG) not in sys.path:
        sys.path.insert(0, str(spec.DIAG))
    import r2lib as R  # noqa: E402  (подтягивает gipotezy_h5/diag/h5lib.py)
    import r2score as S  # noqa: E402
    D = R.load()
    G, _ = R.run_frames(D["dev"], R.STAGES["H5-7"])
    Gz, _ = R.run_frames(D["fz"], R.STAGES["H5-7"], frozen=True)
    t, tb = S.test_m17(Gz), S.test_m17(D["fz"], "F")
    return {"dev": [g[["date", "ticker", "G"]].reset_index(drop=True) for g in G], "m17_dev": float(R.K.m17(R.K.losses(G, "G"))),
            "m17_dev_base": float(R.K.m17(R.K.losses(D["dev"], "F"))), "t19": float(t["тест 2019 заморожен"]), "t19_base": float(tb["тест 2019 заморожен"]),
            "files": {n: _sha(spec.DIAG / n) for n in FILES} | {"h5lib.py": _sha(spec.DIAG_H5 / "h5lib.py")}}
