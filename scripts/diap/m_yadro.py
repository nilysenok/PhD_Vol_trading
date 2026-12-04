"""M1: числовые ядра движка отбора (numba). Доходность бара t = позиция[t]·lr[t] − комиссия·|позиция[t] − позиция[t−1]|,
lr[t] = ln(C[t+1]/C[t]); на первом баре окна предыдущая позиция 0 (как np.diff(..., prepend=0) в calc_sharpe_v4,
strategies_walkforward_v4.py:359-372). Ядра принимают границы окна [a, b) в номерах баров и не читают ничего за b.
"""
import numpy as np
from numba import njit

KOLONKI = ["sredn", "std", "summa", "prosadka", "vhody", "dni_v_pozicii", "pribylnyh_let", "let"]
MIN_BAROV_GODA = 60  # год в окне считается, если в нём не меньше 60 баров (неполный год — по баров окна)
SQRT252 = np.sqrt(252.0)


@njit(cache=True)
def statistiki_okna(pos, lr, god_id, a, b, comm):
    """По каждому ряду (строка pos): среднее и std (ddof=1) чистой доходности окна, сумма, макс. просадка суммы
    (пик − текущее), входы из нуля, дни в позиции, число прибыльных лет и число лет с ≥ MIN_BAROV_GODA баров."""
    u_n = pos.shape[0]
    out = np.zeros((u_n, 8))
    n = b - a
    if n < 2:
        return out
    g0 = god_id[a]
    ny = god_id[b - 1] - g0 + 1
    ycnt = np.zeros(ny)
    for t in range(a, b):
        ycnt[god_id[t] - g0] += 1.0
    ysum = np.zeros(ny)
    for u in range(u_n):
        prev, s, s2, cum, peak, dd, ent, act = 0.0, 0.0, 0.0, 0.0, -1e300, 0.0, 0.0, 0.0
        ysum[:] = 0.0
        for t in range(a, b):
            p = float(pos[u, t])
            net = p * lr[t] - comm * abs(p - prev)
            s += net
            s2 += net * net
            cum += net
            if cum > peak:
                peak = cum
            if peak - cum > dd:
                dd = peak - cum
            if p != 0.0:
                act += 1.0
                if prev == 0.0:
                    ent += 1.0
            ysum[god_id[t] - g0] += net
            prev = p
        mean = s / n
        var = (s2 - n * mean * mean) / (n - 1)
        out[u, 0], out[u, 1], out[u, 2], out[u, 3] = mean, np.sqrt(var) if var > 0.0 else 0.0, s, dd
        out[u, 4], out[u, 5] = ent, act
        for k in range(ny):
            if ycnt[k] >= 60.0:
                out[u, 7] += 1.0
                if ysum[k] > 0.0:
                    out[u, 6] += 1.0
    return out


@njit(cache=True)
def nakopit_bumagu(pos, lr, comm, kol, acc_net, acc_abs, acc_pok):
    """Одна бумага для набора конфигураций (строки pos — окно W баров бумаги): добавляет чистую доходность и |позицию| к
    дневным накопителям портфеля (бар t бумаги — столбец kol[t] единого календаря; даты без строки бумаги — 0, как
    l2_vesa.wide_net) и пять показателей бумаги (формулы l2_yadro.per_ticker_stats) к acc_pok:
    0 доходность %/год, 1 экспозиция %, 2 входов/год, 3 просадка % (положительная), 4 доля прибыльных дней в позиции %."""
    c_n, w = pos.shape
    yrs = max(w / 252.0, 0.01)
    for c in range(c_n):
        prev, cum, peak, dd, ent, act, win, ab = 0.0, 0.0, -1e300, 0.0, 0.0, 0.0, 0.0, 0.0
        for t in range(w):
            p = float(pos[c, t])
            net = p * lr[t] - comm * abs(p - prev)
            acc_net[c, kol[t]] += net
            acc_abs[c, kol[t]] += abs(p)
            cum += net
            if cum > peak:
                peak = cum
            if peak - cum > dd:
                dd = peak - cum
            ab += abs(p)
            if p != 0.0:
                act += 1.0
                if net > 0.0:
                    win += 1.0
                if t > 0 and prev == 0.0:
                    ent += 1.0
            prev = p
        acc_pok[c, 0] += cum / yrs * 100.0
        acc_pok[c, 1] += ab / w * 100.0
        acc_pok[c, 2] += ent / yrs
        acc_pok[c, 3] += dd * 100.0
        acc_pok[c, 4] += (win / act * 100.0) if act > 0.0 else 0.0


def sharpe_portfelya(acc_net, acc_abs, rf_god, kal_dni, n_bumag):
    """Шарп портфеля равных весов 1/n_bumag (l2_yadro.finish + metrics: excess = total − rf_daily·cal_days,
    mean(excess)·√252 / std(total, ddof=1)); acc_* — (конфигураций, дней); rf_god — годовая ставка по дням окна."""
    ret, e = acc_net / n_bumag, acc_abs / n_bumag
    rf_d = rf_god / 365.0
    fdr = np.maximum(0.0, 1.0 - e) * rf_d * kal_dni
    marzha = np.maximum(0.0, e - 1.0) * (rf_god + 0.02) / 365.0
    total = ret + fdr - marzha
    excess = total - rf_d * kal_dni
    s = np.std(total, axis=1, ddof=1)
    with np.errstate(all="ignore"):
        sh = np.where(s > 1e-12, excess.mean(axis=1) * SQRT252 / s, 0.0)
    return sh


def ocenki(st, n, kriterij):
    """(ключевая оценка, вторичный ключ) конфигураций по статистикам окна `st` (строки — КОЛОНКИ); больше — лучше."""
    sd = np.where(st[:, 1] > 1e-12, st[:, 0] / np.where(st[:, 1] > 1e-12, st[:, 1], 1.0) * SQRT252, 0.0)
    if kriterij == "sharp":
        return sd, np.zeros_like(sd)
    if kriterij == "dohodnost":
        return st[:, 2] / (n / 252.0), sd
    if kriterij == "dohodnost_k_prosadke":
        return st[:, 2] / np.maximum(st[:, 3], 1e-3), sd
    if kriterij == "dolya_pribylnyh_let":
        return st[:, 6] / np.maximum(st[:, 7], 1.0), sd
    raise ValueError(f"критерий {kriterij!r} неизвестен")
