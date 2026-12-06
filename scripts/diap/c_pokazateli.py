"""Ц1: показатели этапа «Ц» — шесть показателей портфеля и бумаг, отставания, мера, планка, DSR, доля совпавших знаков, цели.

Контракт: `docs/plany/diap/C_KONTRAKT.md`, раздел 4 и стыки 7–15. Вход — `dni` (результат движка, 2.3): строка на (бумага, день её баров);
бумага без строки на дату — нули, делитель всегда число бумаг (17). Шкала «в год» — календарные годы окна L = дней/365,25.
"""
from __future__ import annotations

import csv
import sys
from math import e as _E, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c_dannye import Otkaz, PREZHNIE_POPYTKI  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
F_CELI = ROOT / "docs/plany/diap/celi_chestnyj.csv"
KLYUCHI = ["sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct", "dolya_pribylnyh_dnej_pct"]
KLYUCHI_OTST = ["sharpe_ew", "dohodnost_pct", "prosadka_pct", "dolya_pribylnyh_dnej_pct"]
EPS_STD = 1e-12  # std ≤ 1e-12 — Шарп 0 (как в печати)
EPS_MERA = 1e-12  # допуск сравнения меры с планкой (рубеж 0,20 не должен ломаться от ошибки арифметики с плавающей точкой)
G_EULER = 0.5772156649
GODOV_DNEJ = 365.25
K_DIV_DLINNAYA, K_DIV_KOROTKAYA = 0.87, 1.0  # дивиденд после налога 13 % у длинной; короткая платит полный (ДОП3, раздел 1; то же в `c_ispolnenie`)
PLANKI_MERY = [(3, 0.20), (4, 0.10), (5, 0.05)]


def celi():
    """Стык 7: {"S5": {ключ: число}, "S6": {…}} из `celi_chestnyj.csv` (числа владельца, не пересчитываются)."""
    out = {}
    with open(F_CELI, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["strategiya"], {})[r["pokazatel"]] = float(r["znachenie"])
    for s in ("S5", "S6"):
        if set(out.get(s, {})) != set(KLYUCHI):
            raise Otkaz("цели %s: ключи %s не равны %s" % (s, sorted(out.get(s, {})), sorted(KLYUCHI)))
    return out


def _okno(dni, okno, bumagi):
    """Матрицы день × бумага (net, eksp, vhody; пропуск = 0), общий календарь дат окна и L — календарные годы окна."""
    a, b = pd.Timestamp(okno[0]), pd.Timestamp(okno[1])
    d = dni[(dni["den"] >= a) & (dni["den"] <= b) & dni["ticker"].isin(list(bumagi))]
    if d.duplicated(["ticker", "den"]).any():
        raise Otkaz("показатели: повтор (ticker, den) в таблице дней")
    kal = pd.DatetimeIndex(np.unique(d["den"].to_numpy()))
    ti = d["ticker"].map({t: i for i, t in enumerate(bumagi)}).to_numpy(dtype="int64")
    di = kal.searchsorted(d["den"].to_numpy())
    m = {}
    for k in ("net", "eksp", "vhody"):
        m[k] = np.zeros((len(kal), len(bumagi)))
        m[k][di, ti] = d[k].to_numpy(dtype="float64")
    return kal, m, ((b - a).days + 1) / GODOV_DNEJ


def po_bumagam(dni, okno, bumagi):
    """Стык 9: показатели по каждой бумаге на общем календаре окна (пять средних портфеля — средние этой таблицы)."""
    kal, m, L = _okno(dni, okno, bumagi)
    n, net, eksp = len(kal), m["net"], m["eksp"]
    akt = eksp > 0
    cum = np.cumsum(net, axis=0)
    dd = (np.maximum.accumulate(cum, axis=0) - cum).max(axis=0) if n else np.full(len(bumagi), np.nan)
    chislo = akt.sum(axis=0)
    pribyl = ((net > 0) & akt).sum(axis=0)
    nn = n if n else np.nan
    return pd.DataFrame({"dohodnost_pct": net.sum(axis=0) / L * 100.0, "prosadka_pct": -dd * 100.0,
                         "dolya_pribylnyh_dnej_pct": np.where(chislo > 0, pribyl / np.maximum(chislo, 1), 0.0) * 100.0,
                         "ekspoziciya_pct": eksp.sum(axis=0) / nn * 100.0, "sdelok_vhodov_v_god": m["vhody"].sum(axis=0) / L,
                         "vhodov": m["vhody"].sum(axis=0).astype("int64"), "dnej_v_pozicii": chislo.astype("int64"),
                         "summa_net": net.sum(axis=0)}, index=list(bumagi))


def ryad_portfelya(dni, stavka, okno, bumagi):
    """Стык 10: ряд портфеля по датам окна: r = Σnet/N, e = min(1, Σeksp/N), kr (ставка), cal (дней от прошлой даты; у первой 1),
    total = r + (1−e)·kr/365·cal, excess = total − kr/365·cal. Ставка не покрывает дату — `Otkaz`."""
    kal, m, _ = _okno(dni, okno, bumagi)
    kr = stavka.reindex(kal).to_numpy(dtype="float64")
    if np.isnan(kr).any():
        raise Otkaz("показатели: ставка не покрывает дату %s" % kal[np.isnan(kr)][0].date())
    cal = np.ones(len(kal))
    cal[1:] = np.diff(kal.to_numpy()).astype("timedelta64[D]").astype("float64")
    r = m["net"].sum(axis=1) / len(bumagi)
    e = np.minimum(1.0, m["eksp"].sum(axis=1) / len(bumagi))
    stav = kr / 365.0 * cal
    total = r + (1.0 - e) * stav
    return pd.DataFrame({"r": r, "e": e, "kr": kr, "cal": cal, "total": total, "excess": total - stav}, index=kal)


def _sharpe(exc, tot, mnozhitel):
    if len(tot) < 2:
        return float("nan")
    s = float(np.std(tot, ddof=1))
    return float(np.mean(exc) * mnozhitel / s) if s > EPS_STD else 0.0


def _momenty(exc):
    """(асимметрия, эксцесс не избыточный — у нормального 3) по моментам с делителем n; NaN при n < 3 или нулевой дисперсии."""
    if len(exc) < 3:
        return float("nan"), float("nan")
    c = exc - np.mean(exc)
    m2 = float(np.mean(c ** 2))
    if m2 <= 0.0:
        return float("nan"), float("nan")
    return float(np.mean(c ** 3) / m2 ** 1.5), float(np.mean(c ** 4) / m2 ** 2)


def pokazateli(dni, stavka, okno, bumagi):
    """Стык 8: шесть ключей раздела 4 (проценты; Шарп — число; просадка ≤ 0) и служебные: sharpe_ew_252 (формула печати), sharpe_den,
    skos, kurtosis (по excess), n_dnej, let, vhodov, dnej_v_pozicii (бумаго-дни с eksp > 0), bumag_s_vhodami. `okno` — включительно."""
    rp = ryad_portfelya(dni, stavka, okno, bumagi)
    pb = po_bumagam(dni, okno, bumagi)
    n = len(rp)
    L = ((pd.Timestamp(okno[1]) - pd.Timestamp(okno[0])).days + 1) / GODOV_DNEJ
    exc, tot = rp["excess"].to_numpy(), rp["total"].to_numpy()
    sk, ku = _momenty(exc)
    out = {k: float(pb[k].mean()) for k in KLYUCHI if k != "sharpe_ew"}
    out["sharpe_ew"] = _sharpe(exc, tot, sqrt(n / L)) if n else float("nan")
    out.update({"sharpe_ew_252": _sharpe(exc, tot, sqrt(252.0)) if n else float("nan"),
                "sharpe_den": _sharpe(exc, tot, 1.0) if n else float("nan"), "skos": sk, "kurtosis": ku, "n_dnej": int(n), "let": L,
                "vhodov": int(pb["vhodov"].sum()), "dnej_v_pozicii": int(pb["dnej_v_pozicii"].sum()),
                "bumag_s_vhodami": int((pb["vhodov"] > 0).sum())})
    return {k: out[k] for k in KLYUCHI + [x for x in out if x not in KLYUCHI]}


def otstavaniya(strategiya, pok):
    """Стык 11: отставание (доля ≥ 0) по четырём показателям: Шарп, доходность, доля прибыльных — (цель − значение)/|цель|;
    просадка — (|значение| − |цель|)/|цель|; превышение цели — 0. Значение NaN — отставание NaN."""
    if strategiya not in ("S5", "S6"):
        raise Otkaz("стратегия %r не S5 и не S6" % (strategiya,))
    c, out = celi()[strategiya], {}
    for k in KLYUCHI_OTST:
        v = float(pok[k])
        if np.isnan(v):
            out[k] = float("nan")
        elif k == "prosadka_pct":
            out[k] = max(0.0, (abs(v) - abs(c[k])) / abs(c[k]))
        else:
            out[k] = max(0.0, (c[k] - v) / abs(c[k]))
    return out


def mera(strategiya, pok):
    """Стык 12: мера стратегии — наибольшее из четырёх отставаний (доля; ×100 — проценты); NaN, если какое-то не определено."""
    o = list(otstavaniya(strategiya, pok).values())
    return float("nan") if any(np.isnan(x) for x in o) else float(max(o))


def mera_pary(pok5, pok6):
    """Мера пары — наибольшая из двух мер стратегий."""
    a, b = mera("S5", pok5), mera("S6", pok6)
    return float("nan") if np.isnan(a) or np.isnan(b) else max(a, b)


def planka(pok5, pok6):
    """Стык 13: −1 — нет; 0 — Шарп обеих > 0; 1 — обеих > 0,5; 2 — обеих > 1,0; 3, 4, 5 — мера пары ≤ 0,20 / 0,10 / 0,05; 6 — мера 0.
    Каждая ступень требует предыдущих; Шарп — строго, мера — нестрого."""
    s = [float(pok5["sharpe_ew"]), float(pok6["sharpe_ew"])]
    if any(np.isnan(x) for x in s):
        return -1
    level = -1
    for nomer, porog in ((0, 0.0), (1, 0.5), (2, 1.0)):
        if not all(x > porog for x in s):
            return level
        level = nomer
    mp = mera_pary(pok5, pok6)
    if np.isnan(mp):
        return level
    for nomer, porog in PLANKI_MERY:
        if mp > porog + EPS_MERA:
            return level
        level = nomer
    return 6 if mp == 0.0 else level


def chislo_popytok(strategiya, popytok_c):
    """N для DSR на разработке: попытки Ц этой стратегии (разные хэши в реестре) + прежние (S5: 62, S6: 74). Добавлено к контракту."""
    if strategiya not in PREZHNIE_POPYTKI:
        raise Otkaz("стратегия %r не S5 и не S6" % (strategiya,))
    return int(popytok_c) + PREZHNIE_POPYTKI[strategiya]


def dsr(sharpe_den, n_dnej, skos, kurtosis, n_popytok, disp_sharpov_den):
    """Стык 14 (Bailey, López de Prado, 2014): DSR = Φ((SR − SR0)·√(T−1)/√(1 − γ3·SR + (γ4−1)/4·SR²)), SR0 = √V·((1−γ)Z(1−1/N) +
    γ·Z(1−1/(N·e))), при N = 1 SR0 = 0. SR — дневной Шарп. NaN при T < 30, нулевом знаменателе или V = NaN при N > 1."""
    if n_dnej < 30 or n_popytok < 1:
        return float("nan")
    z = NormalDist()
    if n_popytok == 1:
        sr0 = 0.0
    elif disp_sharpov_den is None or np.isnan(disp_sharpov_den) or disp_sharpov_den < 0:
        return float("nan")
    else:
        sr0 = sqrt(disp_sharpov_den) * ((1.0 - G_EULER) * z.inv_cdf(1.0 - 1.0 / n_popytok) + G_EULER * z.inv_cdf(1.0 - 1.0 / (n_popytok * _E)))
    znam = 1.0 - skos * sharpe_den + (kurtosis - 1.0) / 4.0 * sharpe_den ** 2
    if np.isnan(znam) or znam <= 0.0:
        return float("nan")
    return float(z.cdf((sharpe_den - sr0) * sqrt(n_dnej - 1) / sqrt(znam)))


def dolya_sovpavshih_znakov(pary):
    """Стык 15: (k, m) — k пар, где знак Шарпа на R и на V один и тот же (ноль и NaN — не совпал), m — всего пар."""
    k = sum(1 for a, b in pary if not (np.isnan(a) or np.isnan(b)) and np.sign(a) == np.sign(b) and np.sign(a) != 0)
    return int(k), len(pary)


def srez_goda(ryad, a, b):
    """Круг 10, раздел 5 (один способ): срез ряда портфеля ПОЛНОГО окна (`ryad_portfelya`) по датам [a, b] → {n_dnej, sharpe_ew, dohodnost_pct}.
    Шкала √(n/L), L = (b − a + 1)/365,25; доходность — Σ r·100 за срез (не в год); `cal` первой даты среза — из полного ряда (дни с прошлой даты).
    Пустой срез — NaN (не ноль)."""
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    s = ryad[(ryad.index >= a) & (ryad.index <= b)]
    n = len(s)
    if n == 0:
        return {"n_dnej": 0, "sharpe_ew": float("nan"), "dohodnost_pct": float("nan")}
    L = ((b - a).days + 1) / GODOV_DNEJ
    return {"n_dnej": int(n), "sharpe_ew": _sharpe(s["excess"].to_numpy(), s["total"].to_numpy(), sqrt(n / L)),
            "dohodnost_pct": float(s["r"].sum()) * 100.0}


def nochnoj_razryv(rynok, pozicii):
    """Ночная часть по бумаго-дням: DataFrame `ticker`, `den`, `n` — по первому бару каждого дня бумаги (кроме первого бара ряда)
    n[t] = poz[t−1]·(ln(open[t]/close[t−1]) + k·div[t]), t−1 — последний бар предыдущего дня этой бумаги; k = 0,87 при poz[t−1] > 0, 1,0 при
    poz[t−1] < 0 (раздел 1 ДОП3; нет столбца `div` — дивиденда нет); у остальных баров n = 0 (в таблицу не идут)."""
    kuski = []
    for tk in rynok["bumagi"]:
        b = rynok["bary"][tk]
        poz = pozicii.loc[pozicii["ticker"] == tk, "poz"].to_numpy(dtype="float64")
        if len(poz) != len(b):
            raise Otkaz("ночной разрыв %s: позиций %d, баров %d" % (tk, len(poz), len(b)))
        den = b["den"].to_numpy()
        t = np.flatnonzero(np.concatenate([[False], den[1:] != den[:-1]]))  # первые бары дней, кроме самого первого бара ряда
        op, cl = b["open"].to_numpy(dtype="float64"), b["close"].to_numpy(dtype="float64")
        div = b["div"].to_numpy(dtype="float64") if "div" in b.columns else np.zeros(len(b))
        k = np.where(poz[t - 1] > 0, K_DIV_DLINNAYA, K_DIV_KOROTKAYA)
        kuski.append(pd.DataFrame({"ticker": tk, "den": den[t], "n": poz[t - 1] * (np.log(op[t] / cl[t - 1]) + k * div[t])}))
    return pd.concat(kuski, ignore_index=True)


def t_nochi(n_po_dnyam, okno):
    """t-статистика по бумаго-дням окна с n ≠ 0: mean/std(ddof=1)·√число; меньше двух значений или std = 0 — NaN."""
    a, b = pd.Timestamp(okno[0]), pd.Timestamp(okno[1])
    x = n_po_dnyam.loc[(n_po_dnyam["den"] >= a) & (n_po_dnyam["den"] <= b) & (n_po_dnyam["n"] != 0.0), "n"].to_numpy(dtype="float64")
    if len(x) < 2 or float(np.std(x, ddof=1)) <= 0.0:
        return float("nan")
    return float(np.mean(x) / np.std(x, ddof=1) * sqrt(len(x)))


def nochnaya_dolya(rynok, rez, okna):
    """Доля ночного разрыва (круг 9, правило S5): `rez` — результат `poschitat(..., s_poziciyami=True)`, `okna` — {"R", "R1", "R2"}.
    {"dolya": Σ n в окне R / Σ net дней того же окна (17 бумаг, тот же размер); "t_R1", "t_R2": `t_nochi` в половинах}."""
    if rez.get("pozicii") is None:
        raise Otkaz("ночной разрыв: нужны позиции (poschitat(..., s_poziciyami=True))")
    n_dni = nochnoj_razryv(rynok, rez["pozicii"])
    a, b = pd.Timestamp(okna["R"][0]), pd.Timestamp(okna["R"][1])
    dni, bumagi = rez["dni"], list(rynok["bumagi"])
    v_okne = (n_dni["den"] >= a) & (n_dni["den"] <= b)
    summa_net = float(dni.loc[(dni["den"] >= a) & (dni["den"] <= b) & dni["ticker"].isin(bumagi), "net"].sum())
    dolya = float(n_dni.loc[v_okne, "n"].sum() / summa_net) if summa_net != 0.0 else float("nan")
    return {"dolya": dolya, "t_R1": t_nochi(n_dni, okna["R1"]), "t_R2": t_nochi(n_dni, okna["R2"])}
