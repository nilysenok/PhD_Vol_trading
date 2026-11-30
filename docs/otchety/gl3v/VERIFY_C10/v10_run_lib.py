"""VERIFY_C10: общие функции проверки — DM по STAT_CARD с SE и MDE, правило R1 (а)–(е), порядок принятия h1 (F1 -> HG -> INT)."""
import math

import numpy as np

import v10_core as C


def dm_full(key, base, alt, h):
    """DM по STAT_CARD + SE и MDE в % от М17 базы (SE = sqrt(T*lrv)/М17_base; MDE = 2,123·SE)."""
    D = C.dt_card(key, base, alt)
    x = D.to_numpy()
    T = len(x)
    L = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))
    e = x - x.mean()
    v = (e @ e) / T
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / T
    hln, p1, T_, L_ = C.C8.dm_hln(D, h)
    mb = C.m17_frame(key, base)
    se = 100 * math.sqrt(T * v) / mb if v > 0 else float("nan")
    return dict(p=p1, dm=hln, T=T, L=L, se_pct=se, mde_pct=2.123 * se)


def r1(key, h, base, alt, ctls):
    mb, ma = C.m17_frame(key, base), C.m17_frame(key, alt)
    yb, ya = C.m17_years(key, base), C.m17_years(key, alt)
    tb, ta = C.per_ticker(key, base), C.per_ticker(key, alt)
    dmr = dm_full(key, base, alt, h)
    out = dict(m17_base=mb, m17_alt=ma, adv=100 * (1 - ma / mb), years_better=int((ya < yb).sum()), year_worst=100 * float((ya / yb - 1).max()),
               tickers_better=int((ta < tb).sum()), p_dm=dmr["p"], se_pct=dmr["se_pct"], mde_pct=dmr["mde_pct"], T=dmr["T"])
    a, b = out["adv"] >= 0.5, (out["years_better"] >= 3 and out["year_worst"] <= 5.0)
    c, d, e = out["tickers_better"] >= 10, out["p_dm"] < 0.10, ma <= mb
    det, okc = {}, True
    for cn, cv in ctls.items():
        mc = C.m17_frame(key, cv)
        det[cn] = (mc, dm_full(key, cv, alt, h)["p"], ma <= mc)
        okc &= ma <= mc
    out.update(a=a, b=b, c=c, d=d, e42=e, f_ctl=okc, ctl=det, passed=bool(a and b and c and d and e and okc))
    return out


def decide_h1(key, ser):
    """Порядок карточки: F1 -> HG -> INT; принята первая, прошедшая (а)–(е). Контроли: F1 — F1p, F1l; HG — HGp; INT — INTp, INTl."""
    spec = {"F1": ("B0", {"F1p": ser["F1p"], "F1l": ser["F1l"]}), "HG": ("B0", {"HGp": ser["HGp"]}), "INT": ("B0", {"INTp": ser["INTp"], "INTl": ser["INTl"]})}
    rows, acc = {}, None
    for nm in ("F1", "HG", "INT"):
        base, ctls = spec[nm]
        rows[nm] = r1(key, 1, ser[base], ser[nm], ctls)
        if acc is None and rows[nm]["passed"]:
            acc = nm
    return rows, acc
