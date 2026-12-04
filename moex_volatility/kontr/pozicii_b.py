"""Подход B: три варианта для S1, S2.

1. «B как напечатано (медиана по периоду оценки)» — формула из `docs/plany/kontr/inv/INV_B.md`, раздел 2:
   s_t = EWM(span=5, min_periods=1)[(median(σ_h5) / σ_h5,t)^0,5] по бумаге на датах 03.01.2022–30.12.2025,
   position_B = round(position_A · s, 6), доход = round(gross_A · s, 8). Медиана берётся по самому периоду
   оценки (заглядывание вперёд); нижняя и верхняя границы множителя не применяются (не срабатывают).
   Нет значения σ_h5 на дату → масштаб 1 (как в сохранённом файле).
2. «B без заглядывания» — те же параметры (h5, γ 0,5, span 5), но медиана σ_h5 на дату d считается только
   по строкам прогнозов строго до d (расширяющаяся, с начала ряда прогнозов бумаги).
3. «B из V4» — стопы в единицах σ, код `approach_b_v4` (сверка с `wf_positions_B_006.parquet`).
"""
import numpy as np
import pandas as pd

from . import dannye, pozicii_a
from .pozicii_c import COLS, stroki, vybor_gorizonta

SPAN = 5
GAMMA = 0.5
MIN_SIGMA = 1e-8


def mnozhitel(sigma, mediana, span=SPAN, gamma=GAMMA):
    """EWM(span, min_periods=1) от (медиана/σ)^γ; mediana — число или массив длины σ.
    σ нет или < 1e-8 → масштаб 1."""
    sigma = np.asarray(sigma, dtype=float)
    med = np.broadcast_to(np.asarray(mediana, dtype=float), sigma.shape)
    bad = np.isnan(sigma) | (sigma < MIN_SIGMA) | np.isnan(med)
    raw = np.where(bad, 1.0, (med / np.where(bad, 1.0, sigma)) ** gamma)
    return pd.Series(raw).ewm(span=span, min_periods=1).mean().to_numpy()


def mediana_perioda(sigma):
    """Медиана σ_h5 по самому периоду оценки (вариант «как напечатано»)."""
    v = np.asarray(sigma, dtype=float)
    v = v[~np.isnan(v) & (v > MIN_SIGMA)]
    return float(np.median(v))


def mediana_do_dnya(daty_prognoza, znach, daty):
    """Для каждой даты d — медиана σ строк прогноза строго до d (расширяющаяся). Нет строк — NaN."""
    dp = pd.to_datetime(daty_prognoza).values
    z = np.asarray(znach, dtype=float)
    good = ~np.isnan(z) & (z > MIN_SIGMA)
    out = np.full(len(daty), np.nan)
    kon = np.searchsorted(dp, pd.to_datetime(daty).values, side="left")   # строки с датой < d
    for i, k in enumerate(kon):
        v = z[:k][good[:k]]
        if len(v):
            out[i] = np.median(v)
    return out


def mnozhiteli_b(ctx, prog_bumagi, bez_zagl):
    """Ряд множителя s по датам периода оценки бумаги (индекс — даты баров)."""
    swf, _ = pozicii_a.zagruzit_kod()
    nach = swf._year_bounds(ctx["dates"], dannye.GODA[0])[0]
    kon = swf._year_bounds(ctx["dates"], dannye.GODA[-1] + 1)[0]
    daty = ctx["dates"][nach:kon]
    sig = ctx["sigma"]["h5"][nach:kon]
    if bez_zagl:
        vp = prog_bumagi.sort_values("date")
        med = mediana_do_dnya(vp["date"].values, vp["sigma_h5"].values, daty)
    else:
        med = mediana_perioda(sig)
    return pd.Series(mnozhitel(sig, med), index=daty)


def primenit_b(a_kadr, s):
    """position_B = round(position_A·s, 6), доход = round(gross_A·s, 8); s — ряд по датам (индекс — даты)."""
    m = a_kadr["date"].map(s).to_numpy(dtype=float)
    out = a_kadr.copy()
    out["position"] = [round(float(p * k), 6) for p, k in zip(a_kadr["position"], m)]
    out["daily_gross_return"] = [round(float(g * k), 8) for g, k in zip(a_kadr["daily_gross_return"], m)]
    return out


def pozicii_b_umnozhitel(ctx, prog_bumagi, bez_zagl):
    """B как напечатано (bez_zagl=False) или без заглядывания (True) для S1, S2."""
    s = mnozhiteli_b(ctx, prog_bumagi, bez_zagl)
    parts = []
    for sid, sname in pozicii_a.STRATEGII:
        a = pd.DataFrame(stroki(ctx["A"][sid][0], ctx, sname), columns=COLS)
        parts.append(primenit_b(a, s))
    return pd.concat(parts, ignore_index=True)


def pozicii_b_v4(ctx):
    """B из V4: (кадр позиций, выбранные горизонты)."""
    _, v4 = pozicii_a.zagruzit_kod()
    rows, vybor = [], []
    for sid, sname in pozicii_a.STRATEGII:
        _, a_par, _, a_exec = ctx["A"][sid]
        res, params, _ = v4.approach_b_v4(sid, "daily", ctx["close"], ctx["high"], ctx["low"], ctx["volume"],
                                          ctx["ind"], ctx["sma"], {}, {}, {}, {}, None, ctx["dates"],
                                          ctx["sigma"], False, ctx["lr"], a_par, a_exec)
        rows += stroki(res, ctx, sname)
        vybor += vybor_gorizonta(params, ctx, v4.STRATEGY_NAMES[sid], "B")
    return pd.DataFrame(rows, columns=COLS), pd.DataFrame(vybor)
