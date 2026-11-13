"""S-AM-FEAT (Ж-268; `docs/otchety/harj_struct/S_AM_SPEC.md` разд. 2, 3, 8, 10; `AM_AUDIT.md` разд. 1.2 п. 5–8): память компонент C-K в часах торговой активности.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Читает `C_sessions.parquet` (через `cm_feat.load_c`), бары SBER (`fwd_src.Src`) и часы `am_data.activity()`; цель t⁺ не читает (rv — только для МНК Ĥ по парам t + 1 <= d, как в `cm_feat`).
Публичное API:
- `FEAT_PATHS`: AM/feat_{am,amt,amp}.parquet; `KINDS`; `COLS` (= `cm_feat.BASE` + rv, seg, j, span5, span22, trunc22).
- `amean(x, a, seg, L) -> (X^A, span, trunc)`: X^A_d = Σ_s w_{d,s} X_s / Σ_s w_{d,s}, w = min(1, max(0, L − τ)), τ_{d,s} = Σ_{i=s+1..d} a_i (оборот самой сессии s в её возраст не входит), s — тот же сегмент, X_s конечные; определено ровно там, где определён `wmean(x, seg, L)`; span — число сессий с w > 0; trunc — окно упирается в начало сегмента: первая строка сегмента входит с весом > 0, в т.ч. дробным (критерий `AM_AUDIT.md` разд. 3.2; NaN-голова ряда флагом не считается).
- `hours(kind, act) -> ndarray`: AM — a_clock, AMT — единицы, AMP — a_shift.
- `build(kind, cut, src, rows, tab, act, bars, a, mean_fn) -> DataFrame` (индекс d, 3124 сессии); `a` — явные часы (проверки), `mean_fn` — подмена окна (мутации проверок); `write(kind)`.
Запуск: `python3 -W ignore -m models_v2.s18.am_feat [--check-nest | --check-window | --check-pit | --write | --report]` (проверки и --report только читают; код — `am_feat_chk.py`)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2 import har as H
from models_v2.s9 import hv2_dec as DC
from models_v2.s10 import hp_ctrl as HC
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import am_data as AD
from models_v2.s18 import cm_feat as CF

KINDS = ("AM", "AMT", "AMP")
FEAT_PATHS = {k: AD.AM_DIR / ("feat_%s.parquet" % k.lower()) for k in KINDS}
COLS = CF.BASE + ["rv", "seg", "j", "span5", "span22", "trunc22"]


def amean(x, a, seg, L):
    x, a, seg = (np.asarray(v) for v in (x, a, seg))
    x, a = x.astype(float), a.astype(float)
    n, out = len(x), np.full(len(x), np.nan)
    span, trunc = out.copy(), np.zeros(n, bool)
    ids, idx = np.unique(seg, return_index=True)
    first = dict(zip(ids, idx))
    cap = int(np.ceil(L / a.min())) + 2
    for i in np.flatnonzero(np.isfinite(DC.wmean(x, seg, L))):
        f = first[seg[i]]
        lo = max(f, i - cap + 1)
        tau = np.r_[0.0, np.cumsum(a[lo + 1:i + 1][::-1])]
        xs = x[lo:i + 1][::-1]
        bad = np.flatnonzero(~np.isfinite(xs))
        e = bad[0] if bad.size else len(xs)       # ряд начинается с первого конечного значения (до него NaN — начало ряда)
        seg_start = not bad.size                  # дошли до первой строки сегмента, а не до NaN-головы
        xs, tau = xs[:e], tau[:e]
        w = np.clip(L - tau, 0.0, 1.0)
        out[i] = (w * xs).sum() / w.sum()
        span[i] = (w > 0).sum()
        trunc[i] = seg_start and tau[-1] < L      # окно дошло до первой строки сегмента, и она имеет вес > 0 (в т.ч. дробный)
    return out, span, trunc


def hours(kind: str, act: pd.DataFrame) -> np.ndarray:
    if kind == "AMT":
        return np.ones(len(act))
    return act["a_clock" if kind == "AM" else "a_shift"].to_numpy(float)


def _harj(x, w, m, seg, j, rows):
    with np.errstate(divide="ignore", invalid="ignore"):
        panel = H.make_panel(pd.DataFrame({"rv": x, "rv_w": w, "rv_m": m, "j": np.asarray(j, float), "seg": seg}))
    out = np.full(len(x), np.nan)
    for i in (range(len(x)) if rows is None else rows):
        out[i] = HC.harj_at(panel, int(i))
    return out


def _memory(k, a, seg, j, rows, mean_fn):
    o, sp5, sp22, tr22 = {}, None, None, None
    for name in "cpu":
        x = np.asarray(k[name], float)
        o[name] = x
        o[name + "_m"], s22, t22 = mean_fn(x, a, seg, 22)
        if name != "u":
            o[name + "_w"], s5, _ = mean_fn(x, a, seg, 5)
        if name == "c":
            sp5, sp22, tr22 = s5, s22, t22
    tot = o["c_m"] + o["p_m"] + o["u_m"]
    for name in "cpu":
        o["s" + name] = o[name + "_m"] / tot
    o["Hc"], o["Hp"] = (_harj(o[n], o[n + "_w"], o[n + "_m"], seg, j, rows) for n in "cp")
    o.update(span5=sp5, span22=sp22, trunc22=tr22)
    return o


def build(kind, cut=LAST_SESSION, src=None, rows=None, tab=None, act=None, bars=None, a=None, mean_fn=amean) -> pd.DataFrame:
    src = src or Src()
    tab = CF.load_c() if tab is None else tab
    bars = src.bars("SBER", cut) if bars is None else bars
    act = AD.activity(cut, bars=bars) if act is None else act
    dd, _ = D.build_daily(bars, index_days=src.index_days(cut))
    if len(dd) != len(tab) or not (dd.index == tab.index).all() or not (act.index == tab.index).all():
        raise SystemExit("сетка C / часов не совпадает с build_daily")
    a = hours(kind, act) if a is None else np.asarray(a, float)
    k = CF.components(tab)
    seg, j = dd["seg"].to_numpy(), dd["j"].to_numpy(float)
    o = _memory(k, a, seg, j, rows, mean_fn)
    o.update(rv=k["rv"], seg=seg, j=j)
    return pd.DataFrame({c: o[c] for c in COLS}).set_axis(tab.index)


def write(kind: str, **kw) -> pd.DataFrame:
    f = build(kind, **kw)
    AD.AM_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FEAT_PATHS[kind].with_suffix(".tmp")
    f.to_parquet(tmp)
    tmp.replace(FEAT_PATHS[kind])
    return f


if __name__ == "__main__":
    from models_v2.s18 import am_feat_chk
    sys.exit(am_feat_chk.main(sys.argv[1:]))
