"""VERIFY_C10, G9/G10/G11 (PIT, утечки, пул 200 против 252): мутанты и проверки своим кодом на цепочке HG (и INT/F1 для пула 252).
Запуск: V10_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore v10_pit.py [pit pool]. Вывод — stdout и pit_log.txt."""
import io
import pickle
import sys

import numpy as np
import pandas as pd

import v10_core as C
import v10_run_lib as L

LOG = io.StringIO()
WANT = set(sys.argv[1:]) or {"pit", "pool"}


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


fr = C.frame("dev")
key, b0 = fr["key"], fr["b0"]
mF = C.m17_frame(key, b0)


def hg(fr_, **kw):
    s, sn = C.h1_series(fr_, ["HG"], **kw)
    return s["HG"], sn["HG"]


base, snb = hg(fr)
P(f"База: М17 B0 {mF:.6f}; HG {C.m17_frame(key, base):.6f}")

if "pit" in WANT:
    P("== PIT-проверки ==")
    d = fr["d"]
    yr = pd.DatetimeIndex(d).year.to_numpy()
    # 1. будущие цели не меняют прошлые прогнозы
    rng = np.random.default_rng(7)
    y2 = fr["y"].copy()
    fut = fr["tp"] >= np.datetime64("2020-01-01")
    y2[fut] = y2[fut] * np.exp(rng.normal(0, 1.0, int(fut.sum())))
    fr2 = dict(fr, y=y2)
    s2, _ = hg(fr2)
    same = C.bits(s2) == C.bits(base)
    P(f"  (1) цели с t+ >= 2020-01-01 заменены шумом: ряд HG для дат 2017–2020 побитно прежний: {bool(same[yr <= 2020].all())}; для 2021 меняется: {int((~same[yr == 2021]).sum())} из {int((yr == 2021).sum())} строк")
    # мутант: пул «закрыто + 7 дней»
    orig = C.closed
    C.closed = lambda tp, D: np.flatnonzero(tp < D + np.timedelta64(7, "D"))
    m1, _ = hg(fr)
    m2, _ = hg(fr2)
    C.closed = orig
    sm = C.bits(m2) == C.bits(m1)
    P(f"  (1м) мутант пула t+ < 1.1.Y + 7 дней: на тех же заменённых целях ряд для 2017–2020 меняется в {int((~sm[yr <= 2020]).sum())} строках (тест ловит: {bool((~sm[yr <= 2020]).any())}); М17 мутанта {C.m17_frame(key, m1):.6f} (честный {C.m17_frame(key, base):.6f})")
    # 2. усечение панели
    cut = pd.Timestamp("2019-06-28")
    end0 = C.END
    C.END = cut
    Fcut = C.panel_features()
    C.END = end0
    f2 = fr["key"][["date", "ticker"]].merge(Fcut, on=["date", "ticker"], how="left", validate="one_to_one")
    X2 = fr["X"].copy()
    for c in C.NEW:
        X2[:, C.INT_COLS.index(c)] = f2[c].to_numpy(float)
    fr3 = dict(fr, X=X2)
    s3, _ = hg(fr3)
    m = d <= cut.to_datetime64()
    fx = np.nanmax(np.abs(np.where(np.isnan(fr["X"][m]) & np.isnan(X2[m]), 0.0, fr["X"][m] - X2[m])))
    P(f"  (2) панель и склад M10 усечены датой {cut.date()}: признаки на датах <= cut max|Δ| {fx:.1e}; ряд HG на датах <= cut побитно прежний: {bool((C.bits(s3)[m] == C.bits(base)[m]).all())}")
    # 3. мутант: признаки дня d+1
    def lead(X):
        out = np.full_like(X, np.nan)
        for t in np.unique(fr["tk"]):
            i = np.flatnonzero(fr["tk"] == t)
            i = i[np.argsort(d[i], kind="stable")]
            out[i[:-1]] = X[i[1:]]
        return out
    Xl = fr["X"].copy()
    ixn = [C.INT_COLS.index(c) for c in C.HG_COLS]
    Xl[:, ixn] = lead(fr["X"][:, ixn])
    sl, _ = hg(dict(fr, X=Xl))
    P(f"  (3) мутант «признаки дня d+1»: М17 HG {C.m17_frame(key, sl):.6f} против честного {C.m17_frame(key, base):.6f} ({100 * (1 - C.m17_frame(key, sl) / C.m17_frame(key, base)):+.2f} %): подглядывание {'улучшает, мутант виден' if C.m17_frame(key, sl) < C.m17_frame(key, base) else 'НЕ улучшает'}")
    # 4. мутант: эмбарго
    for emb in (0, 5):
        se, _ = hg(fr, embargo=emb)
        P(f"  (4) эмбарго {emb} вместо 1: строк ряда меняется {int((C.bits(se) != C.bits(base)).sum())}; М17 {C.m17_frame(key, se):.6f}")
    # 5. мутант: выбор по целям года Y (оракул)
    d_ = fr["d"]
    out = b0.copy()
    sn5 = []
    for Y in range(2018, 2022):
        te = (yr == Y)
        best, bm = 0, C.m17q(fr["y"][te], b0[te], fr["tk"][te])
        P_ = C.closed(fr["tp"], np.datetime64(f"{Y}-01-01"))
        X = fr["X"][:, [C.INT_COLS.index(c) for c in C.HG_COLS]]
        bst = C.gbm_train(X[P_], fr["y"][P_], C.weights(fr["tk"][P_]), b0[P_], 400)
        for n in C.TREES:
            e = b0 + C.gbm_g(bst, X, n)
            mm = C.m17q(fr["y"][te], e[te], fr["tk"][te])
            if mm < bm:
                best, bm = n, mm
        out[te] = (b0 + C.gbm_g(bst, X, best))[te] if best else b0[te]
        sn5.append((Y, best))
    P(f"  (5) мутант «выбор числа деревьев по целям года Y» (оракул): точки {sn5}; М17 {C.m17_frame(key, out):.6f} против честного {C.m17_frame(key, base):.6f}: выбор по тесту завышает на {100 * (1 - C.m17_frame(key, out) / C.m17_frame(key, base)):.2f} % (объём возможной утечки)")
    # 6. точки R на dev берутся из пула t+ < Y: счёт снимка
    P("  (6) точки R HG по годам (мой код): " + ", ".join(f"{s['year']}:{s['point']:g}({s['won']} из 3, пул {s['n_dates']} дат)" for s in snb))

if "pool" in WANT:
    P("== Пул >= 200 дат (автор) против >= 252 (карточка) ==")
    ser200, _ = C.h1_series(fr, ["HG", "HGp", "INT", "INTn", "INTl", "INTg", "INTp", "F1", "F1p", "F1l"])
    ser252, sn252 = C.h1_series(fr, ["HG", "HGp", "INT", "INTn", "INTl", "INTg", "INTp", "F1", "F1p", "F1l"], min_dates=252)
    P("  годы активности при 252 (HG): " + ", ".join(f"{s['year']}:{'да' if s['active'] else 'нет'}({s['n_dates']} дат)" for s in sn252["HG"]))
    for nm in ("HG", "INT", "F1", "HGp", "INTp"):
        diff = np.abs(ser252[nm] - ser200[nm]) > 0
        P(f"  {nm}: строк с другим ln F при 252: {int(diff.sum())} (годы {sorted(set(pd.DatetimeIndex(fr['d'][diff]).year.tolist()))}); М17 200 {C.m17_frame(key, ser200[nm]):.6f}, 252 {C.m17_frame(key, ser252[nm]):.6f}")
    for lab, sr in (("200 (автор)", ser200), ("252 (карточка)", ser252)):
        sr = dict(sr, B0=b0, K=fr["lk"])
        rows, acc = L.decide_h1(key, sr)
        P(f"  --- пул {lab}: принято {acc}")
        for nm, r in rows.items():
            P(f"    {nm}: adv {r['adv']:.3f}%, лет лучше {r['years_better']}, худший {r['year_worst']:.3f}%, бумаг {r['tickers_better']}, p {r['p_dm']:.4f}; (а){r['a']} (б){r['b']} (в){r['c']} (г){r['d']} (д){r['e42']} (е){r['f_ctl']} -> {r['passed']}; "
              + "; ".join(f"{k}: М17 {v[0]:.5f} ок={v[2]}" for k, v in r["ctl"].items()))

open(C.HERE / "pit_log.txt", "a", encoding="utf-8").write(LOG.getvalue())
