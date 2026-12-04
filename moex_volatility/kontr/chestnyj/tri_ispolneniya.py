"""K6: три исполнения (PRAVILA.md, «Исполнение d+1») и агрегаты ячейки куба. Только numpy.

Строка d таблицы позиций = «день d+1» из PRAVILA: она несёт доход перехода C[d] -> C[d+1].
  e=0 «закрытие d»   : p[d] * ln(C[d+1]/C[d])                              (как напечатано; = metriki.chistaya)
  e=1 «открытие d+1» : p[d-1] * ln(O[d+1]/C[d]) + p[d] * ln(C[d+1]/O[d+1])
  e=2 «закрытие d+1» : p[d-1] * ln(C[d+1]/C[d])
Комиссия: |p[d] - p[d-1]| * c в строке d (для e=0 — ровно metriki.chistaya; PRAVILA строку комиссии для e=1,2 не уточняет:
принята строка исполнения — исполнение сигнала d по открытию/закрытию d+1 лежит внутри/в конце перехода строки d).
«В позиции» q: e=0 — p[d]; e=1 — p[d], а если он 0 — p[d-1] (часть дня позиция была); e=2 — p[d-1].
Позиции p — массив (..., n); цены — векторы длины n; lr[d]=ln(C[d+1]/C[d]) (как у автора, `a_varianty._massivy`), lo, lc — см. выше.
"""
import numpy as np

ISPOLNENIYA = ("zakrytie_d", "otkrytie_d1", "zakrytie_d1")
KOMISSII = (0.0040, 0.0005)          # отбор (COMM_DAILY, strategies_walkforward_v4.py:115), оценка (metriki.KOMISSIYA)
POLYA = ("n", "S", "S2", "dni_poz", "vhody", "vhod_pervaya", "dni_pribyl", "prosadka", "net_posl")
NPOL = len(POLYA)


def ceny_otkrytie(open_, close):
    """lo[d]=ln(O[d+1]/C[d]), lc[d]=ln(C[d+1]/O[d+1]); последняя строка 0."""
    o, c = np.asarray(open_, float), np.asarray(close, float)
    lo, lc = np.zeros(len(c)), np.zeros(len(c))
    lo[:-1] = np.log(o[1:] / np.maximum(c[:-1], 1e-12))
    lc[:-1] = np.log(c[1:] / np.maximum(o[1:], 1e-12))
    return lo, lc


def sdvig(p):
    """p[d-1] по последней оси; p[-1] до первой строки = 0."""
    p = np.asarray(p, float)
    out = np.zeros_like(p)
    out[..., 1:] = p[..., :-1]
    return out


def valovaya(p, e, lr, lo, lc):
    p = np.asarray(p, float)
    if e == 0:
        return p * lr
    pp = sdvig(p)
    if e == 1:
        return pp * lo + p * lc
    if e == 2:
        return pp * lr
    raise ValueError(f"исполнение {e}")


def chistaya(p, e, lr, lo, lc, comm):
    """net по строкам: валовая − |Δp|·comm (позиция до первой строки — 0)."""
    p = np.asarray(p, float)
    return valovaya(p, e, lr, lo, lc) - np.abs(p - sdvig(p)) * comm


def v_pozicii(p, e):
    p = np.asarray(p, float)
    if e == 0:
        return p
    pp = sdvig(p)
    return np.where(p != 0, p, pp) if e == 1 else pp


def yacheyki(net, q, granicy):
    """Агрегаты по годам. net, q: (K, n). granicy: [(a, b)] — строки [a, b) года. Возвращает (K, G, NPOL).

    prosadka — арифметическая, как metriki.metriki_bumagi (пик cumsum внутри года минус текущая, без начального нуля), доля;
    vhody — входы внутри года (строки a+1..b-1, как metriki на срезе), vhod_pervaya — вход на строке a по q[a-1];
    net_posl — net последней строки года (чтобы окно «до года Y без последней сессии» собиралось суммой ячеек).
    """
    k = net.shape[0]
    act = q != 0
    vhod = act & ~(sdvig(act.astype(float)) > 0)
    out = np.zeros((k, len(granicy), NPOL))
    for g, (a, b) in enumerate(granicy):
        x = net[:, a:b]
        cs = np.cumsum(x, axis=1)
        out[:, g, 0] = b - a
        out[:, g, 1] = x.sum(axis=1)
        out[:, g, 2] = (x * x).sum(axis=1)
        out[:, g, 3] = act[:, a:b].sum(axis=1)
        out[:, g, 4] = vhod[:, a + 1:b].sum(axis=1)
        out[:, g, 5] = vhod[:, a]
        out[:, g, 6] = ((x > 0) & act[:, a:b]).sum(axis=1)
        out[:, g, 7] = (np.maximum.accumulate(cs, axis=1) - cs).max(axis=1)
        out[:, g, 8] = x[:, -1]
    return out


def sharpe_iz_summ(n, s, s2, bpy=252):
    """mean·√bpy/std(ddof=1) по суммам; нулевой разброс — 0 (как metriki.sharpe / calc_sharpe_v4)."""
    n, s, s2 = (np.asarray(v, float) for v in (n, s, s2))
    n1 = np.maximum(n, 2.0)
    var = np.maximum((s2 - s * s / np.maximum(n, 1.0)) / (n1 - 1.0), 0.0)
    sd = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = np.where((sd > 1e-12) & (n >= 2), s / np.maximum(n, 1.0) * np.sqrt(bpy) / np.where(sd > 0, sd, 1.0), 0.0)
    return sh
