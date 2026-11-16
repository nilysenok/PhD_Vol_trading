"""W2-G: проверки до расчёта (карточка `docs/otchety/harj_struct/W2/G/CARD.md`, разд. «Проверки до счёта», «Условие запуска»). Только чтение: ничего не пишет; цели t⁺, λ*, G, QLIKE не читает и не печатает.
`--all` = def, known, perm, reset, pit, refit, la (и ro: sha архивных рядов, каталогов W1, реестра и ключей, своих каталогов до/после; журнал очереди не входит). Склад — `wg_data.load()` (до регистрации — scratchpad).
- def: склад сверен с боевым путём (prepare + cells) побитно; θ клеток (а) = θ^Y_dyn W1-A; c11_Y = dyn_Y склада W1-A побитно; π⁰ = перестановка W1-A1b побитно; набор a дня сохранён (j = 0…4).
- known: синтетика из фильтра: κ = 0 ⇒ четыре клетки равны; φ_N = 0 ⇒ 11 ≡ 10; тождественная перестановка ⇒ 01 ≡ 11, 00 ≡ 10; L¹¹(θ) = истинное состояние (≤ 1e-12),
  corr(L¹⁰, ист.) < 0,9999, corr(L⁰¹, ист.) < 0,9999; `fit_fixed` при пустом наборе = `wa_filt.fit` побитно; закреплённые координаты не меняются.
- perm: перестановка только внутри дня; мутация «перестановка между днями» ловится. reset: L¹⁰ дня s не зависит от баров других дней (побитно); мутация «сброс только по seg» ловится.
- pit: порча баров после d0 (боевой путь prepare + cells) не меняет клетки сессий ≤ d0 и θ (б) года d0 побитно; мутация «переобучение по всему складу» ловится.
- refit: θ (б) по годам и флаг «граница» (правило карточки: свободный параметр ближе 1e-3·(hi − lo)). la: условие L-G на днях d пар D_M (только колонка d `rck.parquet`).
Запуск: python3 -W ignore -m models_v2.s18.wg_chk --all | --la | --refit"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_filt as WF
from models_v2.s18 import wg_data as GD
from models_v2.s18 import wg_filt as GF

ROOT = WD.ROOT
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
ARCH = [RCK, ROOT / "data/regen/harj_struct/RD/rcd.parquet", ROOT / "data/regen/harj_x1/W5/w5g.parquet", ROOT / "data/regen/harj_deep/E1/x1.parquet", REG.CKPT, REG.TRIALS]
D0 = pd.Timestamp("2023-06-15")
_C: dict = {}


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "-"


def tree_sha(*dirs) -> dict:
    return {str(p): _sha(p) for d in dirs if d.exists() for p in sorted(d.rglob("*")) if p.is_file() and p.name != "queue.log" and ".slots" not in p.parts and not p.name.startswith(".DS_")}


def base() -> dict:
    if not _C:
        st, md = GD.load()
        src = Src()
        bars = src.bars("SBER", LAST_SESSION)
        th, wsha = GD.theta_w1()
        w1, _ = WD.load(WD.OUT)
        _C.update(st=st, md=md, src=src, bars=bars, th=th, wsha=wsha, w1=w1, prep=WD.prepare(bars, src.index_days(LAST_SESSION)))
    return _C


def c_def() -> list:
    b, bad = base(), []
    st, md, p = b["st"], b["md"], b["prep"]
    bad += [] if md["wa_state_sha256"] == b["wsha"] else ["def: sha склада W1-A в метаданных ≠ текущему"]
    df, meta = GD.cells(p, b["th"])
    for c in df.columns:
        if not np.array_equal(df[c].to_numpy(), st[c].to_numpy(), equal_nan=True):
            bad.append("def: колонка %s склада ≠ боевому пути" % c)
    for Y in GD.YEARS:
        if md["theta"][str(Y)]["dyn"] != b["th"][Y].tolist():
            bad.append("def: θ^%d (а) ≠ θ^Y_dyn W1-A" % Y)
        if not np.array_equal(st["c11_%d" % Y].to_numpy(float), b["w1"]["dyn_%d" % Y].to_numpy(float)):
            bad.append("def: c11_%d ≠ dyn_%d W1-A побитно" % (Y, Y))
    pa0, plm0 = GF.permute(p, 0)
    bad += [] if np.array_equal(pa0, p["pa"]) and np.array_equal(plm0, p["plm"]) else ["def: π⁰ ≠ перестановке W1-A1b"]
    s0 = p["start"]
    for j in range(5):
        pa, _ = GF.permute(p, j)
        if not all(np.array_equal(np.sort(pa[s0[s]:s0[s + 1]]), np.sort(p["a"][s0[s]:s0[s + 1]])) for s in range(len(p["K"]))):
            bad.append("def: π^%d меняет набор a дня" % j)
    print("def: сессий %d, баров %d, колонок склада %d, θ (а) = W1-A, c11 = dyn W1-A побитно по %d годам" % (len(p["K"]), s0[-1], len(df.columns), len(GD.YEARS)))
    return bad


def _sim(th, S: int, K: int, seed: int) -> tuple:
    om, ph, ka, nu, phn = th
    g, lam, a, L = np.random.default_rng(seed), om, np.empty(S * K), np.empty(S)
    for s in range(S):
        lam = om if s == 0 else om + phn * (lam - om)
        for k in range(K):
            e = g.standard_t(nu) * np.sqrt((nu - 2.0) / nu)
            a[s * K + k] = np.exp(lam) * e * e
            x = a[s * K + k] * np.exp(-lam)
            lam = om + ph * (lam - om) + ka * ((nu + 1.0) * x / (nu - 2.0 + x) - 1.0)
        L[s] = lam
    start = np.arange(S + 1, dtype=np.int64) * K
    days = pd.DatetimeIndex(pd.bdate_range("2010-01-04", periods=S))
    return dict(a=a, lm=np.zeros(S * K), start=start, reset=np.r_[True, np.zeros(S - 1, bool)], days=days, K=np.full(S, K)), L


def _four(prep, th, j=0, perm=None) -> dict:
    pa, plm = GF.permute(prep, j) if perm is None else perm
    d = {1: (prep["a"], prep["lm"]), 0: (pa, plm)}
    return {"%d%d" % (o, n): WF.filt(th, *d[o], prep["start"], GF.resets(prep, n))[1] for o in (1, 0) for n in (1, 0)}


def c_known() -> list:
    bad, th = [], np.array([-3.2, 0.99, 0.06, 5.0, 0.85])
    sp, true = _sim(th, 700, 52, 7)
    z = _four(sp, np.array([-3.2, 0.99, 0.0, 5.0, 0.85]))
    bad += [] if all(np.array_equal(z["11"], z[k]) for k in ("10", "01", "00")) else ["known: κ = 0, клетки не равны"]
    z = _four(sp, np.array([-3.2, 0.99, 0.06, 5.0, 0.0]))
    bad += [] if np.array_equal(z["11"], z["10"]) and np.array_equal(z["01"], z["00"]) else ["known: φ_N = 0, перенос ≠ сброс"]
    f4 = _four(sp, th)
    z = _four(sp, th, perm=(sp["a"].copy(), sp["lm"].copy()))               # тождественная перестановка
    bad += [] if np.array_equal(z["01"], f4["11"]) and np.array_equal(z["00"], f4["10"]) else ["known: тождественная перестановка ≠ упорядоченной клетке"]
    e = float(np.max(np.abs(f4["11"] - true)))
    bad += [] if e <= 1e-12 else ["known: L¹¹(θ) ≠ истинное состояние (%.2e)" % e]
    c10, c01 = float(np.corrcoef(f4["10"], true)[0, 1]), float(np.corrcoef(f4["01"], true)[0, 1])
    bad += [] if c10 < 0.9999 and c01 < 0.9999 else ["known: сброс или перестановка не разрушает информацию (corr %.6f, %.6f)" % (c10, c01)]
    t0, _ = WF.fit(sp["a"], sp["lm"], sp["start"], sp["reset"], 700)
    t1, _ = GF.fit_fixed(sp["a"], sp["lm"], sp["start"], sp["reset"], 700, {})
    bad += [] if np.array_equal(t0, t1) else ["known: fit_fixed({}) ≠ wa_filt.fit побитно"]
    fx = {1: 0.97, 4: 0.0}
    t2, info = GF.fit_fixed(sp["a"], sp["lm"], sp["start"], GF.resets(sp, 0), 700, fx)
    bad += [] if t2[1] == 0.97 and t2[4] == 0.0 and info["free"] == [0, 2, 3] else ["known: закреплённые координаты изменились"]
    print("known: κ=0, φ_N=0, тождественная перестановка — побитно; |L¹¹ − ист.| %.1e; corr(L¹⁰, ист.) %.5f, corr(L⁰¹, ист.) %.5f; fit_fixed({}) = wa_filt.fit" % (e, c10, c01))
    return bad


def c_perm() -> list:
    p, bad = base()["prep"], []
    st = p["start"]
    pa, _ = GF.permute(p, 3)
    inday = all(np.array_equal(np.sort(pa[st[s]:st[s + 1]]), np.sort(p["a"][st[s]:st[s + 1]])) for s in range(len(p["K"])))
    bad += [] if inday else ["perm: перестановка выходит за день"]
    mut = p["a"][np.random.default_rng(3).permutation(len(p["a"]))]          # мутация: перестановка между днями
    caught = not all(np.array_equal(np.sort(mut[st[s]:st[s + 1]]), np.sort(p["a"][st[s]:st[s + 1]])) for s in range(len(p["K"])))
    bad += [] if caught else ["perm: мутация «между днями» не ловится"]
    print("perm: внутри дня %s; мутация между днями ловится %s" % (inday, caught))
    return bad


def c_reset() -> list:
    b, bad = base(), []
    p, th = b["prep"], b["th"][2024]
    st, S = p["start"], len(p["K"])
    s = int((p["days"] < pd.Timestamp("2024-03-01")).sum())
    a2 = p["a"].copy()
    other = np.ones(len(a2), bool)
    other[st[s]:st[s + 1]] = False
    a2[other] *= np.exp(np.random.default_rng(9).normal(0, 0.5, int(other.sum())))
    L0 = WF.filt(th, p["a"], p["lm"], st, GF.resets(p, 0))[1]
    L1 = WF.filt(th, a2, p["lm"], st, GF.resets(p, 0))[1]
    bad += [] if L0[s] == L1[s] else ["reset: L¹⁰ дня зависит от баров других дней"]
    M0 = WF.filt(th, p["a"], p["lm"], st, GF.resets(p, 1))[1]                # мутация: сброс только по seg
    M1 = WF.filt(th, a2, p["lm"], st, GF.resets(p, 1))[1]
    bad += [] if M0[s] != M1[s] else ["reset: мутация «сброс только по seg» не ловится"]
    print("reset: день %s из %d сессий; L¹⁰ независим от других дней %s; мутация ловится %s" % (p["days"][s].date(), S, L0[s] == L1[s], M0[s] != M1[s]))
    return bad


def _corrupt(bars: pd.DataFrame, d0) -> pd.DataFrame:
    b = bars.copy()
    late = b["begin"] > d0 + pd.Timedelta(hours=18, minutes=40)
    f = np.exp(np.random.default_rng(3).normal(0, 0.02, int(late.sum())))
    for c in ("open", "high", "low", "close"):
        b.loc[late, c] = b.loc[late, c].to_numpy(float) * f
    b.loc[late, "high"] = b.loc[late, ["open", "high", "low", "close"]].max(axis=1)
    b.loc[late, "low"] = b.loc[late, ["open", "high", "low", "close"]].min(axis=1)
    return b


def c_pit() -> list:
    b, bad = base(), []
    p = WD.prepare(_corrupt(b["bars"], D0), b["src"].index_days(LAST_SESSION))
    df, meta = GD.cells(p, b["th"], years=(D0.year,))
    st, n = b["st"], int((b["st"]["date"] <= D0).sum())
    for k in GD.KINDS:
        c = "%s_%d" % (k, D0.year)
        if not np.array_equal(df[c].to_numpy()[:n], st[c].to_numpy()[:n]):
            bad.append("pit: %s сессий ≤ %s изменился от порчи баров после" % (c, D0.date()))
        if k[0] == "r" and meta["theta"][D0.year][k] != b["md"]["theta"][str(D0.year)][k]:
            bad.append("pit: θ (б) %s года %d изменился" % (k, D0.year))
    th, _ = GF.fit_fixed(p["a"], p["lm"], p["start"], GF.resets(p, 0), len(p["K"]), GF.fixed_of("10", b["th"][D0.year]))   # мутация: по всему складу
    mut = WF.filt(th, p["a"], p["lm"], p["start"], GF.resets(p, 0))[1][:n]
    caught = not np.array_equal(mut, st["r10_%d" % D0.year].to_numpy()[:n])
    bad += [] if caught else ["pit: мутация «переобучение по всему складу» не ловится"]
    print("pit: порча баров после %s, сессий ≤ d0 %d, клеток %d; мутация ловится %s" % (D0.date(), n, len(GD.KINDS), caught))
    return bad


def c_refit() -> list:
    md, flagged = base()["md"], []
    for Y in GD.YEARS:
        for k in GD.REFITS:
            f = md["fit"][str(Y)][k]
            if f["bound"]:
                flagged.append("%s/%d: %s" % (k, Y, f["bound"]))
            print("refit %d %s: θ %s, свободные %s, граница %s" % (Y, k, np.round(md["theta"][str(Y)][k], 4).tolist(), f["free"], f["bound"] or "нет"))
    rows = {"r01": "W2-G1d", "r10": "W2-G1e", "r00": "W2-G1f"}
    for k, rid in rows.items():
        deg = [x for x in flagged if x.startswith(k)]
        print("refit %s (%s): %s" % (rid, k, "вырожден по параметрам: %s" % deg if deg else "невырожден по параметрам (все свободные внутри области, 9 лет)"))
    return []


def c_la() -> list:
    st = base()["st"]
    d = pd.DatetimeIndex(pd.read_parquet(RCK, columns=["d"])["d"])
    pos = pd.DatetimeIndex(st["date"]).get_indexer(d)
    if (pos < 0).any():
        return ["la: день d пары вне склада"]
    y = {k: np.empty(len(d)) for k in GD.KINDS}
    for Y in GD.YEARS:
        m = d.year == Y
        for k in GD.KINDS:
            y[k][m] = GD.y_of(st, k, Y)[pos[m]]
    r = {pq: float(np.corrcoef(y[pq[0]], y[pq[1]])[0, 1]) for pq in (("c11", "c01"), ("c10", "c00"), ("c11", "c10"))}
    v = all(c < 0.999 for c in r.values())
    print("L-G: дней %d; corr(y11, y01) = %.4f; corr(y10, y00) = %.4f; corr(y11, y10) = %.4f (все < 0,999) -> условие %s" % (len(d), r[("c11", "c01")], r[("c10", "c00")], r[("c11", "c10")], "ИСТИННО" if v else "ЛОЖНО"))
    sd = {k: float(np.std(y[k])) for k in GD.KINDS}
    ac = {k: float(np.corrcoef(y[k][1:], y[k][:-1])[0, 1]) for k in GD.KINDS}
    print("L-G справочно: sd y %s; AC1 y %s" % ({k: round(v, 4) for k, v in sd.items()}, {k: round(v, 4) for k, v in ac.items()}))
    print("L-G справочно: corr(y, y11) %s" % {k: round(float(np.corrcoef(y[k], y["c11"])[0, 1]), 4) for k in GD.KINDS})
    return []


def main(argv) -> int:
    arch0 = {str(p): _sha(p) for p in ARCH}
    own = (ROOT / "data/regen/harj_struct/W2/G", ROOT / "docs/otchety/harj_struct/W2/G", ROOT / "data/regen/harj_struct/W1", ROOT / "docs/otchety/harj_struct/W1")
    t0 = tree_sha(*own)
    if "--la" in argv:
        steps = [("la", c_la)]
    elif "--refit" in argv:
        steps = [("refit", c_refit)]
    elif "--all" in argv:
        steps = [("def", c_def), ("known", c_known), ("perm", c_perm), ("reset", c_reset), ("pit", c_pit), ("refit", c_refit), ("la", c_la)]
    else:
        raise SystemExit("укажите --all, --la или --refit")
    bad = []
    for name, f in steps:
        b = f()
        print("%s: %s" % (name, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
        bad += b
    bad += [] if {str(p): _sha(p) for p in ARCH} == arch0 else ["ro: архивные ряды / реестр изменились"]
    bad += [] if tree_sha(*own) == t0 else ["ro: проверка изменила файлы W1 или W2/G"]
    print("wg_chk: %s" % ("ok" if not bad else "FAIL %d: %s" % (len(bad), "; ".join(bad))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
