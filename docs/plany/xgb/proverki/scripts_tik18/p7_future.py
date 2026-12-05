"""Пункт 7: «будущее не влияет» на ячейках T12_18gp12 — весь путь заново: отбор 12 признаков (17 моделей T6_5a якоря Y−1), пол, границы v0, опора, модель, прогноз.
В копии панели в памяти rv, rsv_*, volume, прочие признаки (и, через rv, цели) заменены шумом с даты since:
 A: со 2-го торгового дня прогнозного года Y — отбор, пол, границы, коэффициенты опоры (итог, настройка), s²-обуч, s²-вал, опора и ŷ первого дня обязаны совпасть побитно; ŷ со 2-го дня — меняется (контроль);
 B: с 1 января Y−1 — отбор и все величины модели настройки (пол, границы, коэффициенты) совпадают (валидационный год Y−1 в них не входит), величины итога меняются;
 C: с ~1 ноября Y−2 и D: с 1 января Y−2 — контроли: внутри обучающей области T6_5a якоря Y−1 и итоговой модели — меняют пол / границы / коэффициенты / ŷ (и, если шум достаточен, отбор).
Запуск: OMP_NUM_THREADS=1 python3 -W ignore p7_future.py IRAO 1 2025 | LSRG 5 2019"""
import sys
import numpy as np, pandas as pd
from lib18 import *

tk, h, Y = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
G34 = setka()
_, js = stored("T12_18gp12", tk, h, Y)
pt, n = js["point"], js["n_estimators"]
clean_p = panel()
dates = np.sort(clean_p["date"].unique())
second = pd.Timestamp(dates[dates >= np.datetime64(j1(Y))][1])


def run(pf):
    sel = list(OWN23) if Y == FIRST else select12({t: gain_model(pf, t, h, Y - 1, G34)[0] for t in TK})[0]
    r = refit18(pf, tk, h, Y, G34, pt, n, tree_cols(sel))
    return dict(sel=sel, r=r)


eq = lambda a, b: bool(np.array_equal(np.asarray(a, float), np.asarray(b, float)))
clean = run(clean_p)
q, _ = stored("T12_18gp12", tk, h, Y)
print(f"ячейка T12_18gp12 {tk} h{h} Y{Y}: точка {pt}, n {n}; 2-й торговый день года Y = {str(second)[:10]}")
print("clean против записи автора: max|dŷ| =", float(np.abs(clean["r"]["yhat"] - q["yhat"].to_numpy(float)).max()), "; список признаков = cols автора:", tree_cols(clean["sel"]) == js["cols"])


def parts(x):
    o = x["r"]["out"]
    return dict(sel=x["sel"], floor_fin=o["fin"]["floor"], floor_tune=o["tune"]["floor"], bounds_fin=o["fin"]["bounds"], bounds_tune=o["tune"]["bounds"], coef_fin=o["fin"]["coef"],
                coef_tune=o["tune"]["coef"], s2_tr=x["r"]["s2_tr"], s2_val=x["r"]["s2_val"], base0=x["r"]["base_te"][0], yhat0=x["r"]["yhat"][0])


def same(a, b, keys):
    return {k: (a[k] == b[k]) if not isinstance(a[k], np.ndarray) else eq(a[k], b[k]) for k in keys}


C0 = parts(clean)
ALL = list(C0)
TUNE = ["sel", "floor_tune", "bounds_tune", "coef_tune"]
for name, since, must_same, must_change in (("A: шум со 2-го торг. дня Y", second, ALL, []), ("B: шум с 1.1.Y−1", j1(Y - 1), TUNE, ["floor_fin", "coef_fin", "s2_tr", "yhat0"]),
                                            ("C (контроль): шум с ~1.11.Y−2", j1(Y - 2) + pd.Timedelta(days=304), [], ["coef_tune", "coef_fin", "yhat0"]),
                                            ("D (контроль): шум с 1.1.Y−2", j1(Y - 2), [], ["sel", "coef_tune", "coef_fin", "yhat0"])):
    px = run(panel(transform=poison_fn(since)))
    P = parts(px)
    s = same(C0, P, ALL)
    ok_same = all(s[k] for k in must_same)
    ok_ch = all(not s[k] for k in must_change)
    print(f"{name}: должны совпасть {must_same or '—'}: {'ДА' if ok_same else 'НЕТ'}; должны измениться {must_change or '—'}: {'ДА' if ok_ch else 'НЕТ'}; совпали: {[k for k in ALL if s[k]]}; изменились: {[k for k in ALL if not s[k]]}")
    if name.startswith("A"):
        print("   ŷ со 2-го дня отличается у доли", float((clean['r']['yhat'][1:] != px['r']['yhat'][1:]).mean()), "; опора со 2-го дня отличается у доли", float((clean['r']['base_te'][1:] != px['r']['base_te'][1:]).mean()))
    if name.startswith("D"):
        print("   список D:", " ".join(P["sel"]), "\n   список clean:", " ".join(C0["sel"]), "; общих", len(set(P["sel"]) & set(C0["sel"])))
