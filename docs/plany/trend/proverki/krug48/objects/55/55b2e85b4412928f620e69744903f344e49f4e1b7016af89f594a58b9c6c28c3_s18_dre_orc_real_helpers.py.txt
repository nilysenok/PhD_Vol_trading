"""Тестировщик OR: независимый счёт на реальных сохранённых рядах (только чтение) и сверка res с ним."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import dre_dx_feat as FE
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w15_eval as E
from models_v2.s18 import w1_eval_tab as T
from tests.s18_dre_orc_helpers import DRE, ORC, ORI, RG, ROOT, SIGN, W9

OSNOVA = {3: 0.204812411540, 4: 0.202617215622, 5: 0.200422019704}
OUTD = ROOT / "docs/otchety/harj_struct/DRE/OR"


def lq(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


@lru_cache(maxsize=1)
def indep() -> dict:
    ps = C.Paths(wave=E.WAVE)
    inp = E.load("DR", ps)
    ls = dict(T.losses(inp["rv"], inp["F"]), **inp.get("L", {}))
    rv, F0, Fe = (np.asarray(x, float) for x in (inp["rv"], inp["F"][W9], inp["F"][DRE]))
    fr = pd.read_parquet(ROOT / "data/regen/harj_struct/DRE/RG/RG-e.parquet")
    lo, hi = np.minimum(F0, Fe), np.maximum(F0, Fe)
    fs = np.minimum(np.maximum(rv, lo), hi)
    l0, le = lq(rv, F0), lq(rv, Fe)
    lrg = lq(rv, fr["F"].to_numpy())
    return dict(rv=rv, F0=F0, Fe=Fe, fr=fr, lrg=lrg, l0=l0, le=le, lc={ORC: np.minimum(l0, le), ORI: lq(rv, fs)}, fs=fs, ls=ls, tp=pd.DatetimeIndex(inp["tp"]), d=pd.DatetimeIndex(inp["d"]),
                q={W9: l0.mean(), DRE: le.mean(), RG: lrg.mean(), ORC: np.minimum(l0, le).mean(), ORI: lq(rv, fs).mean()}, qb=(ls["K2"].mean(), ls["K3"].mean()))


def expected_thr(I) -> dict:
    return {k: I["q"][W9] - k / 100.0 * max(I["qb"]) for k in (3, 4, 5)}


def real_checks(res: dict, I=None) -> None:
    I = I or indep()
    q2, q3 = I["qb"]
    thr = expected_thr(I)
    for k in OSNOVA:
        assert abs(thr[k] - OSNOVA[k]) < 1e-12, "независимый порог ≠ OSNOVA"
        assert abs(res["thr"][k] - OSNOVA[k]) < 1e-12 and abs(res["thr"][k] - thr[k]) < 1e-14, "порог кода ≠ OSNOVA / независимому"
    t = res["table"].set_index("series")
    for nm, q in I["q"].items():
        assert abs(t.loc[nm, "q"] - q) < 1e-13, "Q %s" % nm
        for col, qb in (("A_K2", q2), ("A_K3", q3)):
            assert abs(t.loc[nm, col] - 100.0 * (I["q"][W9] - q) / qb) < 1e-9, "%s %s" % (nm, col)
    z = res["zapas"]
    yr = I["tp"].year.to_numpy()
    N = len(yr)
    for nm in (ORC, ORI):
        zz = I["lrg"] - I["lc"][nm]
        assert zz.min() >= 0
        s, tot = z[z["border"] == nm].set_index(["part", "label"]), zz.mean()
        for k in (3, 5):
            need = I["q"][RG] - thr[k]
            assert abs(s.loc[("need", "+%d п.п." % k), "share_need"] - need / tot) < 1e-9, "доля нужного запаса %s +%d" % (nm, k)
        for y in sorted(set(yr)):
            assert abs(s.loc[("year", str(y)), "zapas_q"] - zz[yr == y].sum() / N) < 1e-13, "год %d по t⁺ (%s)" % (y, nm)
        assert abs(s.loc[("y2022", "2022"), "zapas_q"] - zz[yr == 2022].sum() / N) < 1e-13
        assert abs(s.loc[("top22", "22 дат с наибольшим z"), "zapas_q"] - np.sort(zz)[-22:].sum() / N) < 1e-13, "22 наибольших z"
        dd = res["days"][res["days"]["border"] == nm].reset_index(drop=True)
        top = np.argsort(-zz, kind="stable")[:22]
        assert len(dd) == 22
        assert list(dd["d"]) == [str(I["d"][i].date()) for i in top] and list(dd["t_plus"]) == [str(I["tp"][i].date()) for i in top]
        for col, arr in (("rv", I["rv"]), ("W9", I["F0"]), ("DRe", I["Fe"]), ("RG", I["fr"]["F"].to_numpy()), ("l_RG", I["lrg"]), ("l_X", I["lc"][nm]), ("z", zz)):
            assert np.allclose(dd[col].to_numpy(float), arr[top], rtol=1e-12, atol=0), "OR_DAYS %s %s" % (nm, col)
        assert list(dd["regime_label"]) == list(I["fr"]["label"].to_numpy()[top]) and list(dd["regime_src"]) == list(I["fr"]["src"].to_numpy()[top])
        if nm == ORI:
            assert np.allclose(dd["F_X"].to_numpy(float), I["fs"][top], rtol=1e-12, atol=0)


def sign_checks(res: dict, tx: dict) -> None:
    t = res["table"].set_index("series")
    assert t.loc[ORC, "note"] == SIGN and t.loc[ORI, "note"] == SIGN
    assert all(not isinstance(t.loc[n, "note"], str) or t.loc[n, "note"] == "" for n in (W9, DRE, RG))
    assert tx["OR_REPORT.md"].count(SIGN) >= 4, "подпись «задним числом» в отчёте ≥ 4 раз"
    for n in ("OR_TABLE.csv", "OR_ZAPAS.csv", "OR_DAYS.csv"):
        assert "расчёт задним числом" in tx[n].splitlines()[0], "подпись в шапке " + n


def feat_check(res: dict, A_cap: dict) -> None:
    ft = FE.features(A_cap["A"])
    for nm in (ORC, ORI):
        zz = I_lrg_minus(nm)
        top = np.argsort(-zz, kind="stable")[:22]
        dd = res["days"][res["days"]["border"] == nm].reset_index(drop=True)
        for f in ("a", "b", "c1", "c2", "d", "e", "f", "g", "h"):
            assert list(dd["ft_" + f]) == list(np.asarray(ft["lab"][f])[top]), "признак " + f


def I_lrg_minus(nm):
    I = indep()
    return I["lrg"] - I["lc"][nm]


def snapshot() -> dict:
    out = {}
    for base in (ROOT / "docs/otchety/harj_struct", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"):
        for p in ([base] if base.is_file() else base.rglob("*")):
            if p.is_file():
                out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (ROOT / "data/regen/harj_struct").rglob("*"):
        if p.is_file():
            s = p.stat()
            out[str(p)] = (s.st_size, s.st_mtime_ns)
    return out


def dir_snap(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
