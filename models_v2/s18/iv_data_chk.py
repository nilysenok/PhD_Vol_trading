"""Проверки листа IV-DATA (D.G1, D.G2). Только чтение: входы хэшируются до и после; ничего не пишется.
`main(argv)`: `--check` (D.G1), `--check-pit` (D.G2). Мутация IV-M3 (φ дня t⁺ вместо дня d) подкладывается данными — строки сдвигаются
на +1 день перед тем же `phi_from_arrays`, режима в боевом коде нет."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.s18 import iv_data as V

SEED, N_DATES = 20261113, 3
GROUPS = {"rck": ("F0", "pi"), "w5g": ("gap",), "M": ("M",), "feat": ("rv", "mem")}


def _inputs() -> list:
    from models_v2.s16 import x1_w3_core as C
    rel = [V.RCK, V.W5G, V.FEAT] + [p for p in C.SRC.values() if (V.ROOT / p).exists()]
    return rel


def _hashes() -> dict:
    return {p: hashlib.sha256((V.ROOT / p).read_bytes()).hexdigest() for p in _inputs()}


def _bits(x) -> bytes:
    return np.ascontiguousarray(np.asarray(x, float)).tobytes()


def check() -> list:
    before, bad = _hashes(), []
    d, phi = V.phi_iv()
    r = pd.read_parquet(V.ROOT / V.RCK, columns=["d", "F", "pi"])
    w = pd.read_parquet(V.ROOT / V.W5G, columns=["d", "gap"])
    dm, f0 = V.f0()
    print("IV-DATA: строк %d; d %s … %s" % (len(d), d[0].date(), d[-1].date()))
    if len(d) != 2198 or phi.shape != (2198, 4):
        bad.append("форма φ %s, ожидалось (2198, 4)" % (phi.shape,))
    if not (d.equals(pd.DatetimeIndex(r["d"])) and dm.equals(d)):
        bad.append("d ≠ rck.d")
    if _bits(f0) != _bits(r["F"]):
        bad.append("F0 ≠ rck.F побитно")
    if _bits(phi[:, 1]) != _bits(r["pi"]) or _bits(phi[:, 2]) != _bits(w["gap"]):
        bad.append("φ2 ≠ rck.pi или φ3 ≠ w5g.gap побитно")
    if not np.isfinite(phi).all():
        bad.append("φ не конечен")
    if not set(np.unique(phi[:, 2])) <= {0.0, 1.0}:
        bad.append("φ3 не 0/1")
    if phi[:, 1].min() < 0 or phi[:, 1].max() > 1:
        bad.append("φ2 вне [0; 1]")
    t = V.load_tables()
    if _bits(phi[:, 0]) != _bits(np.log(r["F"].to_numpy(float) / t["M"].to_numpy(float))):
        bad.append("φ1 ≠ ln(rck.F / M)")
    import pyarrow.parquet as pq
    if "rv" not in pq.read_schema(V.ROOT / V.RCK).names:
        bad.append("схема rck без rv")
    for k, name in enumerate(V.FEATURES):
        x = phi[:, k]
        print("  φ%d %-16s min %.6g  медиана %.6g  макс %.6g" % (k + 1, name, x.min(), np.median(x), x.max()))
    if _hashes() != before:
        bad.append("входы изменились (sha256 до ≠ после)")
    print("входы до и после равны: %s (%d файлов)" % (_hashes() == before, len(before)))
    return bad


def _corrupt(t: dict, d0, keys: tuple) -> dict:
    """Порча строк после d0 в выбранных источниках: значения ×7,3 (gap → 1 − gap); даты не трогаются."""
    o = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in t.items()}
    for k in keys:
        if k == "rck":
            m = (o["rck"]["d"] > d0).to_numpy()
            o["rck"].loc[m, ["F", "pi"]] *= 7.3
        elif k == "w5g":
            m = (o["w5g"]["d"] > d0).to_numpy()
            o["w5g"].loc[m, "gap"] = 1 - o["w5g"].loc[m, "gap"]
        elif k == "feat":
            m = o["feat"].index > d0
            o["feat"].loc[m, "rv"] *= 7.3
            o["feat"].loc[m, ["c_m", "p_m", "u_m"]] *= 3.1
        else:
            o["M"][o["M"].index > d0] *= 7.3
    return o


def _shift(a: dict, cols: tuple) -> dict:
    s = dict(a)
    for c in cols:
        s[c] = np.append(a[c][1:], np.nan)
    return s


def check_pit() -> list:
    before, bad, t = _hashes(), [], V.load_tables()
    d, phi = V.phi_tables(t["rck"], t["w5g"], t["feat"], t["M"])
    rng = np.random.default_rng(SEED)
    idx = sorted(int(i) for i in rng.choice(np.arange(100, len(d) - 100), N_DATES, replace=False))
    a0 = V.arrays(t["rck"], t["w5g"], t["feat"], t["M"])
    for i in idx:
        d0 = d[i]
        for keys in [(k,) for k in GROUPS] + [tuple(GROUPS)]:
            c = _corrupt(t, d0, keys)
            dc, pc = V.phi_tables(c["rck"], c["w5g"], c["feat"], c["M"])
            same = _bits(pc[i]) == _bits(phi[i])
            if not same or not dc.equals(d) or _bits(pc[: i + 1]) != _bits(phi[: i + 1]):
                bad.append("%s: порча %s после d меняет φ дня/прошлого" % (d0.date(), "+".join(keys)))
        for g, cols in GROUPS.items():
            cg = V.arrays(*[_corrupt(t, d0, (g,))[k] for k in ("rck", "w5g", "feat", "M")])
            m0 = V.phi_from_arrays(_shift(a0, cols))[i]
            m1 = V.phi_from_arrays(_shift(cg, cols))[i]
            if _bits(m0) == _bits(m1):
                bad.append("%s: мутация IV-M3 (сдвиг +1, %s) не ловится" % (d0.date(), g))
        mall = V.phi_from_arrays(_shift(a0, tuple(c for g in GROUPS.values() for c in g)))[i]
        if _bits(mall) == _bits(phi[i]):
            bad.append("%s: сдвиг +1 не меняет φ" % d0.date())
        print("PIT %s (i = %d): φ дня побитно прежний при порче каждого источника и всех; сдвиг +1 меняет φ и ловится" % (d0.date(), i))
    if _hashes() != before:
        bad.append("входы изменились (sha256 до ≠ после)")
    return bad


def main(argv: list) -> int:
    fn = {"--check": check, "--check-pit": check_pit}.get(argv[0] if argv else "")
    if fn is None:
        print("usage: --check | --check-pit")
        return 2
    bad = fn()
    for b in bad:
        print("ОШИБКА:", b)
    print("ok" if not bad else "FAIL")
    return 1 if bad else 0
