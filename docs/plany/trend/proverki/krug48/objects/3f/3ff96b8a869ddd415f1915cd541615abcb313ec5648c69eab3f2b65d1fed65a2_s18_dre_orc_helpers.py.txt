"""Тестировщик OR (Ж-306): общие функции — загрузчик мутантов (копии в scratchpad), независимый счёт l(F), проверки известного ответа на синтетике."""
import importlib.util
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from models_v2.s18 import dre_orc as M
from models_v2.s18 import w15_bound as B

ROOT = Path(__file__).resolve().parents[1]
MUT = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ort")
W9, DRE, RG, ORC, ORI = "W9-U1n", "W15-DRe", "RG-e", "OR-c", "OR-i"
SIGN = "расчёт задним числом (по фактической RV), не правило"


def lq(rv: float, F: float) -> float:
    r = rv / F
    return r - math.log(r) - 1.0


def load_mut(name: str, src: str, old: str, new: str):
    """Копия модуля src с одной подменой old→new; old обязан встретиться ровно раз. В sys.modules не кладётся."""
    p = ROOT / "models_v2/s18" / src
    t = p.read_text(encoding="utf-8")
    assert t.count(old) == 1, "якорь мутанта %s: %d вхождений" % (name, t.count(old))
    MUT.mkdir(parents=True, exist_ok=True)
    q = MUT / ("%s__%s" % (name, src))
    q.write_text(t.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("ort_" + name, q)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def syn_bounds(Mod) -> None:
    """Известный ответ: ручные значения OR-c, OR-i на шести датах + свойства на случайных рядах."""
    rv = np.array([2.5, 1.0, 4.0, 2.0, 3.0, 2.5])
    F0 = np.array([2.0, 2.0, 2.0, 2.0, 1.0, 3.0])
    Fe = np.array([3.0, 3.0, 3.0, 2.0, 5.0, 2.0])
    b = Mod.bounds(rv, F0, Fe)
    fstar = [2.5, 2.0, 3.0, 2.0, 3.0, 2.5]
    for i in range(6):
        l0, le = lq(rv[i], F0[i]), lq(rv[i], Fe[i])
        assert abs(b["Fstar"][i] - fstar[i]) < 1e-15
        assert abs(b["lc"][i] - min(l0, le)) < 1e-14, "OR-c ≠ min(l_W9, l_DRe), дата %d" % i
        assert abs(b["li"][i] - lq(rv[i], fstar[i])) < 1e-14, "OR-i ≠ l(clip), дата %d" % i
    assert b["li"][0] == 0.0 and b["li"][4] == 0.0 and b["li"][5] == 0.0, "внутри интервала l = 0"
    assert b["lc"][0] > 0 and b["li"][0] < b["lc"][0]
    eq = F0 == Fe
    l0 = np.array([lq(rv[i], F0[i]) for i in range(6)])
    assert np.array_equal(b["lc"][eq].view(np.int64), l0[eq].view(np.int64)) and np.array_equal(b["li"][eq].view(np.int64), l0[eq].view(np.int64)), "ничья не побитно l_W9"
    assert list(b["choice"][:4]) == [DRE, W9, DRE, W9], "выбор OR-c: меньшая потеря, ничья → W9"
    rng = np.random.default_rng(7)
    rv, F0, Fe = (np.exp(rng.normal(0, 0.7, 400)) for _ in range(3))
    Fe[::5] = F0[::5]
    b = Mod.bounds(rv, F0, Fe)
    lo, hi = np.minimum(F0, Fe), np.maximum(F0, Fe)
    assert (b["li"] <= b["lc"] + 1e-15).all() and (b["lc"] <= np.minimum(b["l0"], b["le"]) + 1e-15).all(), "порядок l_i ≤ l_c ≤ min"
    assert (b["li"] >= 0).all() and (b["Fstar"] >= lo).all() and (b["Fstar"] <= hi).all()
    inside = (rv >= lo) & (rv <= hi)
    assert (b["li"][inside] == 0).all() and (b["Fstar"][inside] == rv[inside]).all()
    assert b["lc"].mean() <= min(b["l0"].mean(), b["le"].mean()) and b["li"].mean() <= b["lc"].mean()


def syn_refusals(Mod) -> None:
    ok = np.array([1.0, 2.0])
    for rv, f0 in ((np.array([0.0, 1.0]), ok), (np.array([np.nan, 1.0]), ok), (np.array([-1.0, 1.0]), ok), (ok, np.array([np.nan, 1.0])), (ok, np.array([0.0, 1.0]))):
        try:
            Mod.bounds(rv, f0, ok)
        except SystemExit:
            continue
        raise AssertionError("плохой вход принят")


def syn_thresholds(Mod) -> None:
    ls = {W9: np.full(3, 0.20), "K2": np.full(3, 0.30), "K3": np.full(3, 0.25)}
    ref = {k: 0.20 - k / 100.0 * 0.30 for k in (3, 4, 5)}      # связывает больший Q_b (K2)
    with mock.patch.dict(B.THR_REF, ref):
        out = Mod.thresholds(ls)
    assert all(abs(out[k] - ref[k]) < 1e-15 for k in ref)


def syn_zapas(Mod) -> None:
    rng = np.random.default_rng(3)
    N = 60
    tp = pd.DatetimeIndex(pd.date_range("2020-06-01", periods=N, freq="30D"))
    lx = rng.uniform(0.1, 0.5, N)
    z = rng.uniform(0.01, 0.2, N)
    lrg = lx + z
    thr = {3: lrg.mean() - 0.3 * z.mean(), 5: lrg.mean() - 1.7 * z.mean()}
    df, top, zz = Mod._zapas(lrg, lx, tp, "OR-i", thr)
    tot = z.mean()
    sh = df[(df.part == "need")].set_index("label")
    assert abs(sh.loc["+3 п.п.", "share_need"] - 0.3) < 1e-12 and abs(sh.loc["+5 п.п.", "share_need"] - 1.7) < 1e-12, "доля нужного запаса"
    assert abs(sh.loc["+3 п.п.", "need_q"] - 0.3 * tot) < 1e-12
    yr = df[df.part == "year"]
    assert abs(yr.zapas_q.sum() - tot) < 1e-12 and list(yr.label) == sorted(set(str(y) for y in tp.year))
    for y, r in zip(sorted(set(tp.year)), yr.itertuples()):
        assert abs(r.zapas_q - z[tp.year == y].sum() / N) < 1e-12 and r.n == int((tp.year == y).sum())
    t22 = df[df.part == "top22"].iloc[0]
    want = np.sort(z)[-22:]
    assert abs(t22.zapas_q - want.sum() / N) < 1e-12 and t22.n == 22, "22 даты с наибольшим z"
    assert set(top) == set(np.argsort(-z)[:22])
    assert abs(df[df.part == "all"].iloc[0].zapas_q - tot) < 1e-12


def syn_table(Mod) -> None:
    rng = np.random.default_rng(5)
    ls = {k: rng.uniform(0.15, 0.30, 40) for k in (W9, DRE, RG, ORC, ORI, "K2", "K3")}
    thr = {3: 0.19, 5: 0.18}
    t = Mod._table(ls, thr).set_index("series")
    qw, q2, q3 = ls[W9].mean(), ls["K2"].mean(), ls["K3"].mean()
    for nm in (W9, DRE, RG, ORC, ORI):
        q = ls[nm].mean()
        assert abs(t.loc[nm, "q"] - q) < 1e-13
        assert abs(t.loc[nm, "A_K2"] - 100 * (qw - q) / q2) < 1e-10 and abs(t.loc[nm, "A_K3"] - 100 * (qw - q) / q3) < 1e-10
        amin = min(100 * (qw - q) / q2, 100 * (qw - q) / q3)
        assert abs(t.loc[nm, "dist_q_3"] - (q - 0.19)) < 1e-13 and abs(t.loc[nm, "dist_pp_5"] - (5 - amin)) < 1e-10
    assert abs(t.loc[W9, "A_min"]) < 1e-12
    assert t.loc[ORC, "note"] == SIGN and t.loc[ORI, "note"] == SIGN and all(t.loc[n, "note"] == "" or pd.isna(t.loc[n, "note"]) for n in (W9, DRE, RG))
