"""HARJ-OKNO: сверка с пятью ожиданиями карточки (`docs/plany/harj/OKNO/KARTOCHKA.md`). Правила — по записи в `GATES.md` до счёта (период А): ожидание «подтвердилось» только если выполнены все его части.
Числа — из таблиц `ok_metriki` и `ok_dm`; слов, не следующих из чисел, здесь нет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ok_spec as S

HS = S.HORIZONS


def fmt(x: float, nd: int = 1, sign: bool = True) -> str:
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",").replace("-", "−")


def _m(M: pd.DataFrame, wid: str, h: int, period: str = "A", col: str = "m17") -> float:
    return float(M[(M["okno"] == wid) & (M["h"] == h) & (M["period"] == period)][col].iloc[0])


def e1(M, DM) -> tuple:
    gaps = {w: [_m(M, w, h, col="otkl_ot_bazy_pct") for h in HS] for w in S.SHORT}
    worse = all(g > 0 for gs in gaps.values() for g in gs)
    grows = all(gs[0] < gs[1] < gs[2] for gs in gaps.values())
    dm = {w: DM[(DM["okno"] == w) & (DM["h"] == 1) & (DM["period"] == "A") & (DM["variant"] == "карточка")].iloc[0] for w in ("OK.W1", "OK.W15")}
    sig = all(r["znachimo"] == "хуже" for r in dm.values())
    bad = [n for n, ok in (("окно не хуже базового на каком-то h", worse), ("разрыв не растёт h1 < h5 < h22", grows), ("DM h1 у окон 1 и 1,5 года не значимо хуже", sig)) if not ok]
    det = [f"{w}: разрыв {' / '.join(fmt(g) for g in gs)} % (h1 / h5 / h22)" for w, gs in gaps.items()] + [f"DM h1 (карточка), {w}: {fmt(r['dm_hln'], 2)}, p = {fmt(r['p2'], 4, False)}, {r['znachimo']}" for w, r in dm.items()]
    return not bad, bad, det


def e2(G) -> tuple:
    viol, det = [], []
    for y in (2020, 2022):
        for w in S.SHORT:
            for h in HS:
                a = float(G[(G["okno"] == w) & (G["h"] == h) & (G["god"] == y)]["m17_goda"].iloc[0])
                b = float(G[(G["okno"] == S.BASE) & (G["h"] == h) & (G["god"] == y)]["m17_goda"].iloc[0])
                if a < b:
                    viol.append(f"{w} {y} h{h}: {fmt(100 * (a / b - 1))} %")
    det.append(f"клеток, где короткое окно ниже базового: {len(viol)} из 18" + (": " + "; ".join(viol) if viol else ""))
    return not viol, ["короткое окно лучше базового в " + str(len(viol)) + " клетках"] if viol else [], det


def e3(T) -> tuple:
    viol = [f"{w} h{h}" for w in S.SHORT for h in HS if float(T[(T["okno"] == w) & (T["h"] == h)]["m17_test2019"].iloc[0]) <= float(T[(T["okno"] == S.BASE) & (T["h"] == h)]["m17_test2019"].iloc[0])]
    det = [f"{w}: " + " / ".join(fmt(float(T[(T['okno'] == w) & (T['h'] == h)]['otkl_ot_bazy_pct'].iloc[0])) for h in HS) + " % к базовому" for w in S.SHORT]
    return not viol, ["не хуже базового: " + ", ".join(viol)] if viol else [], det


def e4(M, DM) -> tuple:
    rng = {1: (-8.0, -3.0), 5: (-6.0, -2.0), 22: (-6.0, -2.0)}
    dev = {h: _m(M, "OK.RAS", h, col="otkl_ot_bazy_pct") for h in HS}
    inside = all(rng[h][0] <= dev[h] <= rng[h][1] for h in HS)
    d = {h: DM[(DM["okno"] == "OK.RAS") & (DM["h"] == h) & (DM["period"] == "A") & (DM["variant"] == "карточка")].iloc[0] for h in HS}
    doubt = all(not r["p2"] < 0.05 for r in d.values())
    bad = [n for n, ok in (("отклонение вне ожидаемых границ", inside), ("DM значим (p < 0,05) хотя бы на одном h", doubt)) if not ok]
    det = ["OK.RAS к базовому: " + " / ".join(fmt(dev[h]) for h in HS) + " % (ожидалось −8…−3 / −6…−2 / −6…−2)", "DM (карточка), p: " + " / ".join(fmt(d[h]["p2"], 4, False) for h in HS)]
    return not bad, bad, det


def e5(M) -> tuple:
    r = {h: (_m(M, "OK.W1", h, col="dolya_zamen_pct"), _m(M, S.BASE, h, col="dolya_zamen_pct")) for h in HS}
    ratio = {h: (a / b if b > 0 else float("inf")) for h, (a, b) in r.items()}
    ok = all(v >= 2.0 for v in ratio.values())
    det = [f"h{h}: доля замен OK.W1 {fmt(a, 2, False)} % против {fmt(b, 2, False)} % у базового, во сколько раз: " + (fmt(ratio[h], 1, False) if np.isfinite(ratio[h]) else "∞") for h, (a, b) in r.items()]
    return ok, [] if ok else ["отношение долей меньше 2 хотя бы на одном h"], det


def sverka(M, DM, G, T) -> list:
    """[(номер, «подтвердилось» | «нет», причины невыполнения, подробности)] — пять ожиданий."""
    out = []
    for i, (ok, bad, det) in enumerate((e1(M, DM), e2(G), e3(T), e4(M, DM), e5(M)), 1):
        out.append((i, "подтвердилось" if ok else "нет", bad, det))
    return out
