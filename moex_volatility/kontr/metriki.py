"""Собственная реализация метрик по INV_KOD, раздел 5 (не импорт stage5*). Только numpy/pandas.

Комиссия 0,05 % за сторону. Равные веса 1/N. Годовая шкала 252. ddof=1.
Просадка — арифметическая (пик накопленной суммы net минус текущая сумма), в процентах, положительное число.
"""
import numpy as np
import pandas as pd

BPY = 252
KOMISSIYA = 0.0005


def chistaya(pos, gross, comm=KOMISSIYA):
    """net = gross − |Δpos|·comm; позиция до первого бара — 0."""
    pos = np.asarray(pos, dtype=float)
    dp = np.diff(pos, prepend=0.0)
    return np.asarray(gross, dtype=float) - np.abs(dp) * comm


def sharpe(x, ddof=1, bpy=BPY):
    """mean·√bpy / std; нулевой разброс — 0."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return 0.0
    s = np.std(x, ddof=ddof)
    return float(np.mean(x) * np.sqrt(bpy) / s) if s > 1e-12 else 0.0


def metriki_bumagi(pos, net, let=None):
    """Показатели одной бумаги (проценты) по позиции и чистой доходности.

    `let` (K20) — длина периода в годах G по календарным дням (`pokazateli.let_perioda`): год = G вместо n/252, Шарп = mean·√(n/G)/std.
    Без `let` (умолчание) — прежняя шкала 252, числа прежние."""
    pos = np.asarray(pos, dtype=float)
    net = np.asarray(net, dtype=float)
    n = len(net)
    god = max(n / BPY, 0.01) if let is None else let
    vhody = int(np.sum((np.abs(pos[1:]) > 0) & (np.abs(pos[:-1]) == 0)))
    cum = np.cumsum(net)
    dd = float(np.max(np.maximum.accumulate(cum) - cum)) * 100 if n else 0.0
    aktivnye = net[np.abs(pos) > 0]
    return {
        "dohodnost_pct": float(np.sum(net)) / god * 100,
        "ekspoziciya_pct": float(np.mean(np.abs(pos))) * 100,
        "sdelok_v_god": vhody / god,
        "prosadka_pct": dd,
        "pribylnyh_pct": float(np.mean(aktivnye > 0)) * 100 if len(aktivnye) else 0.0,
        "sharpe_torg": sharpe(net) if let is None else sharpe(net, bpy=n / let),
        "n": n,
    }


def portfel(net_wide, abspos_wide, rf_cd, kr_ann):
    """Портфель 1/N. rf_cd — ставка/365·календарные дни за каждый день; kr_ann — годовая ставка (доля).

    ФДР = max(0, 1 − экспозиция)·rf_cd; маржа = max(0, экспозиция − 1)·(ставка + 0,02)/365;
    total = торговая + ФДР − маржа; excess = total − rf_cd.
    """
    rf_cd = np.asarray(rf_cd, dtype=float)
    kr_ann = np.asarray(kr_ann, dtype=float)
    torg = net_wide.fillna(0.0).mean(axis=1).values
    eksp = abspos_wide.fillna(0.0).mean(axis=1).values
    fdr = np.maximum(0.0, 1.0 - eksp) * rf_cd
    marzha = np.maximum(0.0, eksp - 1.0) * (kr_ann + 0.02) / 365.0
    total = torg + fdr - marzha
    return pd.DataFrame({"trading_ret": torg, "total_ret": total, "excess_ret": total - rf_cd,
                         "ekspoziciya": eksp}, index=net_wide.index)


def pokazateli_portfelya(port, let=None):
    """Шарп избыточный (excess / std total), Шарп торговый, экспозиция портфеля, %. `let` — как у `metriki_bumagi` (K20): множитель √(T/G)."""
    bpy = BPY if let is None else len(port) / let
    return {
        "sharpe_izbytochnyj": float(np.mean(port["excess_ret"]) * np.sqrt(bpy)
                                    / np.std(port["total_ret"], ddof=1)),
        "sharpe_torgovyj": sharpe(port["trading_ret"], bpy=bpy),
        "ekspoziciya_portfelya_pct": float(np.mean(port["ekspoziciya"])) * 100,
    }


def korrelyaciya(a, b):
    """Корреляция Пирсона двух рядов торговой доходности."""
    return float(np.corrcoef(np.asarray(a, dtype=float), np.asarray(b, dtype=float))[0, 1])
