"""S-RR-EVAL: самопроверка `--check-syn` на СИНТЕТИЧЕСКИХ рядах во временном каталоге (реальных выходов RR нет; QLIKE реальных рядов не считается).
Проверяет: запись (ключ до таблиц, перезапись и запись поверх таблиц — отказ), `check` пуст, N Холма — из своего ключа при постороннем большем ключе (№ 178), подмена числа таблицы / sha ключа ловится, `--check` ничего не меняет,
все 7 кодов RR-DEC на подставленных таблицах, правило 5.5 на трёх известных ответах (почти не меняет / компенсируется / однонаправленно)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import r_reg as RR
from models_v2.s18 import rr_eval as E
from models_v2.s18 import rr_eval_cfg as C
from models_v2.s18 import rr_eval_chg as CH
from models_v2.s18 import rr_eval_dec as D

NAMES = ("S-RRK", "S-RRKl", "S-RRKp", "S-RRD", "S-RCK", "S-RCD")


def inputs(n_step: int = 3, seed: int = 0) -> dict:
    r = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-03", "2026-11-09")[::n_step]
    tp, n = pd.DatetimeIndex(d + pd.offsets.BDay(1)), len(d)
    rv = np.exp(r.normal(0, 0.5, n))
    base = rv * np.exp(r.normal(0, 0.4, n))
    F = {k: base * np.exp(r.normal(0, 0.05, n)) for k in ("K1", "K2", "K3", "X1", "W5-G") + NAMES}
    F["X1_R(S-RRK)"], F["X1_R(S-RCK)"] = F["S-RRK"] * 1.01, F["S-RCK"] * 1.01
    mon = (pd.DatetimeIndex(d).to_period("M")).to_timestamp()
    frames = {}
    for k in NAMES:
        f = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=F[k], active=d >= pd.Timestamp(C.ACTIVE_FROM), lam=r.choice([0.0, 0.1, 0.01], n), refit_R=mon))
        for th in set(C.theta_names("S-RRK")) | set(C.theta_names("S-RRD")):
            f[th] = r.normal(0, 0.1, n)
        frames[k] = f
    feat = pd.DataFrame({"trunc22": np.arange(n) < 34})
    return dict(rv=rv, tp=tp, d=pd.DatetimeIndex(d), F=F, frames=frames, feat=feat, N=885, N_wide=3475, n_base=881, n_wide_base=3467)


def _ckpt(td: Path, bogus: bool = False) -> Path:
    cp = json.loads(RR.CKPT.read_text(encoding="utf-8"))
    cp[C.REG] = dict(n=885, n_wide=3475, n_base=881, n_wide_base=3467, rows=4)
    cp.pop(C.KEY, None)
    if bogus:
        cp["S.ZZ.registered"] = dict(n=9999, n_wide=99999, n_base=9995, n_wide_base=99991)
    p = td / "CHECKPOINT.json"
    p.write_text(RR._dump(cp), encoding="utf-8")
    return p


def pipeline(td: Path) -> list:
    inp, bad = inputs(), []
    ck, rep = _ckpt(td, bogus=True), td / "rep"
    rep.mkdir()
    t = E.write(rep, ck, inp)
    k = json.loads(ck.read_text(encoding="utf-8"))[C.KEY]
    bad += ["N не из своего ключа (№ 178): %s" % k["n_holm"]] * (k["n_holm"] != 885 or k["n_holm_wide"] != 3475)
    bad += ["ключ записан позже таблиц"] * (ck.stat().st_mtime > min((rep / n).stat().st_mtime for n in E.OUTS))
    bad += E.check(rep, ck, inp)
    (td / "y").mkdir()
    for what, f in (("перезапись", lambda: E.write(rep, ck, inp)), ("запись поверх таблиц", lambda: E.write(rep, _ckpt(td / "y"), inp))):
        try:
            f()
            bad.append("%s не отказана" % what)
        except SystemExit:
            pass
    p = rep / "S_RR_STATS.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("S-RRK|S-RRKl", "S-RRK|S-RRKl ", 1), encoding="utf-8")
    bad += [] if E.check(rep, ck, inp) else ["подмена таблицы не поймана"]
    return bad + ["identity %.2e" % t["identity"]] * (t["identity"] > 1e-12)


def codes() -> list:
    """7 кодов RR-DEC на подставленных флагах (decide берёт только passed, QLIKE двух рядов и таблицу защиты)."""
    ids = ("П1", "H-RR1", "H-RR2", "H-RR3", "У к W5-G", "У к S-RCK", "подтверждение H-RR1")
    ok = dict.fromkeys(ids, True)
    g = pd.DataFrame([dict(set="к W5-G", id="У1-S", value=1.23, passed=False), dict(set="к W5-G", id="набор", value="x", passed=False)])
    tbl = pd.DataFrame(dict(series=["S-RRK", "S-RRKl"], qlike=[1.0, 1.1]))
    cases = {"0": {"П1": False}, "5": {"H-RR1": False}, "4": {"H-RR2": False}, "3": {"H-RR3": False}, "3з": {"У к W5-G": False}, "2": {"подтверждение H-RR1": False}, "1": {}}
    bad = []
    for want, over in cases.items():
        dec = pd.DataFrame([dict(id=i, passed=ok[i] and over.get(i, True)) for i in ids])
        got = D.decide(dec, tbl, None, {"S-RRK|S-RRKl": "т"}, g)
        bad += ["RR-DEC: ожидался %s, получен %s" % (want, got[0])] * (got[0] != want)
    return bad


def rule55() -> list:
    n, r = 400, np.random.default_rng(1)
    Fb, act = np.exp(r.normal(0, 0.3, n)), np.ones(n, bool)
    ev = np.arange(n) % 2 == 0
    cases = {"алгоритмы почти не меняют прогноз": (Fb * (1 + 1e-4 * r.normal(size=n)), Fb), "компенсируются": (np.where(ev, Fb * np.exp(0.03), Fb * np.exp(-0.03)), None), "однонаправленно": (Fb * 1.05, None)}
    bad = []
    for want, (Fh, rv) in cases.items():
        rvv = Fb * np.exp(r.normal(0, 0.3, n)) if rv is not None else (np.where(ev, Fb, Fh) if want == "компенсируются" else Fh)
        got = CH.formulate(CH.contrast(rvv, Fh, Fb, act))
        bad += ["правило 5.5: ожидалось «%s», получено «%s»" % (want, got)] * (want not in got)
    return bad


def check_syn() -> list:
    bad = codes() + rule55()
    with tempfile.TemporaryDirectory() as t:
        bad += pipeline(Path(t))
    print("синтетика: 7 кодов RR-DEC, правило 5.5 (3 известных ответа), запись/отказы/подмены: %s" % ("ok" if not bad else "FAIL"))
    return bad
