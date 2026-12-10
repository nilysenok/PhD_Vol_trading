"""Ц111с S6: поправки разом — С (спред по барам, формула c90), В (выход первого правила позже, как c83), Я2 (места 17–32 из 47, c96).
Рынок 47 — c85s_S6/rynok.pkl (бары ≤ 30.12.2021; только чтение). Функции составов, спреда, показателей — копия c110s6_lib/c110s6_met
(своё окно выхода для В); сдвиг выхода — копия логики c95s6_lib.sdvig_vyhoda. Движок scripts/diap — только импорт, счёт в памяти.
Пишет только в c111s_S6."""
from __future__ import annotations
import os, sys, json, pickle, csv
sys.dont_write_bytecode = True
SP = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad"
MY = SP + "/c111s_S6"
os.environ["NUMBA_CACHE_DIR"] = MY + "/numba"
ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap"
sys.path.insert(0, ROOT + "/scripts/diap")
import numpy as np, pandas as pd  # noqa: E402
import c_dannye as D, c_ispolnenie as ISP, c_pokazateli as P, c_posle as PO, c_variant as VAR  # noqa: E402
import c_stress as ST, c_dvizhok as DV  # noqa: E402

GR = pd.Timestamp("2021-12-31")
KONEC = pd.Timestamp("2021-12-31")
R15 = pd.Timestamp("2015-01-01")
GODY = list(range(2015, 2022))
B17 = list(D.BUMAGI)
X_BAZA, X_B = 610, 790  # 10:10 и 13:10
OKNO = {"vhod": (1080, 1120), "vyhod": (600, 630), "vyhodB": (790, 810), "den": (0, 1440)}


def rynok47():
    with open(SP + "/c85s_S6/rynok.pkl", "rb") as f:
        R = pickle.load(f)
    assert len(R["bumagi"]) == 47 and max(b["vremya"].max() for b in R["bary"].values()) < GR
    assert pd.DatetimeIndex(R["dni"]).max() < GR
    return R


def den61(R):
    d = pd.DatetimeIndex(R["dni"]); d15 = d[d.year == 2015]
    return d15[:60], d15[60]


def op355(tc=None):
    rows = {x["nomer"]: x for x in csv.DictReader(open(ROOT + "/docs/plany/diap/cel/reestr.csv", encoding="utf-8"))}
    op = json.loads(rows["355"]["opisanie"]); op["razmer"] = 1.0; assert op["top_n"] == 3
    if tc is not None:
        op["otkl_atr"], op["filtr_obem"], op["top_n"] = tc
    return op


def podnabor(R, bum):
    q = dict(R); q["bumagi"] = sorted(bum); q["bary"] = {t: R["bary"][t] for t in q["bumagi"]}
    return q


def _mn(vr):
    return (vr.dt.hour * 60 + vr.dt.minute).to_numpy()


# ---------- составы (копия c110s6_lib) ----------
def oborot_V(R, bum, d60):
    V = {}
    for t in bum:
        b = R["bary"][t]; den = pd.DatetimeIndex(b["den"].to_numpy()); v = b["close"].to_numpy(float) * b["volume"].to_numpy(float)
        for y in range(2015, 2021):
            m = den.year == y
            if m.any():
                V[(t, y)] = float(v[m].sum())
        m = den.isin(d60)
        if m.any():
            V[(t, 2014)] = float(v[m].sum())
    return V


def mesta(V, bum, a, b, gody=GODY):
    out = {}
    for y in gody:
        k = sorted(((t, V[(t, y - 1)]) for t in bum if (t, y - 1) in V), key=lambda z: (-z[1], z[0]))
        out[y] = sorted(t for t, _ in k[a - 1:b])
    return out


def zapret_tab(R, bum, sost, r0):
    d = pd.DatetimeIndex(R["dni"]); Z = pd.DataFrame(True, index=d, columns=sorted(bum))
    for y, s in sost.items():
        Z.loc[(d.year == y) & (d >= r0), s] = False
    return Z


# ---------- правила, сдвиг выхода, сборка ----------
def pravila(R, bum, N, zapret=None, tc=None):
    """p1 (ночь), p2 (отскок) — `c_posle._pravila` в памяти, N_BUMAG = N."""
    q = podnabor(R, bum); ISP.N_BUMAG = N
    try:
        pr = PO._pravila(q, VAR.normalizovat(op355(tc)), None if zapret is None else zapret.reindex(columns=q["bumagi"]))
    finally:
        ISP.N_BUMAG = 17
    return q, {t: pr[0]["poz"][t].astype(float).copy() for t in q["bumagi"]}, {t: pr[1]["poz"][t].astype(float).copy() for t in q["bumagi"]}


def _otrezki(p):
    nz = p != 0; st = np.flatnonzero(nz & ~np.r_[False, nz[:-1]]); en = np.flatnonzero(nz & ~np.r_[nz[1:], False]) + 1
    return list(zip(st, en))


def sdvig(q, p1, X, mutaciya=False):
    """Выход отрезков p1 — открытие первого бара ≥ X дня выхода базы; нет — первый бар следующего дня (c95s6_lib.sdvig_vyhoda).
    mutaciya — заглядывание: выход на баре с наибольшим открытием среди баров дня выхода от 10:10 до X."""
    out = {}
    for t, p in p1.items():
        b = q["bary"][t]; mn = _mn(b["vremya"]); dn = b["den"].to_numpy(); n = len(p); o = b["open"].to_numpy(float)
        STt = np.flatnonzero(np.r_[True, dn[1:] != dn[:-1]]); ENt = np.r_[STt[1:], n]; r = p.copy()
        for s, e in _otrezki(p):
            if e >= n:
                continue
            di = int(np.searchsorted(STt, e, side="right") - 1)
            if mn[e] < X_BAZA and e == STt[di]:
                di -= 1
            a0, b0 = STt[di], ENt[di]
            if mutaciya:
                k = np.flatnonzero((mn[a0:b0] >= X_BAZA) & (mn[a0:b0] <= X))
                e2 = a0 + int(k[np.argmax(o[a0 + k])]) if len(k) else min(b0, n)
            else:
                k = np.flatnonzero(mn[a0:b0] >= X)
                e2 = a0 + int(k[0]) if len(k) else min(b0, n)
            e2 = max(e2, s + 1)
            r[s:e] = 0.0; r[s:e2] = p[s]
        out[t] = r
    return out


def sobrat(q, p1, p2, N):
    """poz = max(p1, p2) (355 р. 1: razmer 1, ves_pervogo 1); плечо — проверка движка `_plecho` (отказ не обходится); дни и сделки."""
    poz = {t: np.maximum(p1[t], p2[t]) for t in q["bumagi"]}
    ISP.N_BUMAG = N
    try:
        DV._plecho(q, poz)
    finally:
        ISP.N_BUMAG = 17
    return poz, dni_iz(q, poz), sdelki(q, poz)


def sdelki(q, poz):
    kod = {t: np.zeros(len(p), np.int8) for t, p in poz.items()}
    sd = ISP.sdelki_iz_pozicij(q["bary"], poz, kod)
    return sd.sort_values(["vhod", "ticker"], kind="stable").reset_index(drop=True)


def dni_iz(q, poz, adj=None):
    ch = []
    for t in sorted(poz):
        b = q["bary"][t]; y = ISP.v_dni(b, poz[t]).copy()
        if adj is not None:
            dn = b["den"].to_numpy(); nach = np.flatnonzero(np.r_[True, dn[1:] != dn[:-1]])
            y["net"] = y["net"].to_numpy() + np.add.reduceat(adj[t], nach)
        y.insert(0, "ticker", t); ch.append(y)
    return pd.concat(ch, ignore_index=True).sort_values(["ticker", "den"], kind="stable").reset_index(drop=True)


def plecho_max(q, poz):
    S = np.zeros(len(q["setka"]))
    for t, p in poz.items():
        S += np.bincount(q["bary"][t]["i_setki"].to_numpy(), weights=np.diff(np.abs(p), prepend=0.0), minlength=len(S))
    return float(np.cumsum(S).max())


def maska_sezona(sd):
    vh = pd.to_datetime(sd["vhod"]); vy = pd.to_datetime(sd["vyhod"])
    noch = (vy.dt.normalize() > vh.dt.normalize()) | vy.isna()
    md = vh.dt.month * 100 + vh.dt.day
    return (noch & (md >= 515) & (md <= 815)).to_numpy()


def snyat(q, poz, sd, maska):
    out = {t: v.copy() for t, v in poz.items()}
    for t, vh in zip(sd.loc[maska, "ticker"], sd.loc[maska, "vhod"]):
        vr = q["bary"][t]["vremya"].to_numpy(); a = np.searchsorted(vr, np.datetime64(vh)); e = a
        while e < len(vr) and out[t][e] != 0.0:
            e += 1
        out[t][a:e] = 0.0
    return out


# ---------- спред по барам 10 минут (формула c90; окно выхода В — 13:10–13:30) ----------
def spred(q, bum):
    EST = {}
    for t in bum:
        b = q["bary"][t]; mn = _mn(b["vremya"]); den = b["den"].to_numpy(); god = pd.DatetimeIndex(den).year.to_numpy()
        c, h, l = b["close"].to_numpy(float), b["high"].to_numpy(float), b["low"].to_numpy(float)
        lc, eta = np.log(c), 0.5 * (np.log(h) + np.log(l))
        for w, ww in OKNO.items():
            i = np.flatnonzero((den[:-1] == den[1:]) & (mn[:-1] >= ww[0]) & (mn[:-1] <= ww[1]) & (mn[1:] >= ww[0]) & (mn[1:] <= ww[1]))
            x = (lc[i] - eta[i]) * (lc[i] - eta[i + 1])
            for y in range(2014, 2022):
                z = x[god[i] == y]
                EST[(t, y, w)] = 2.0 * np.sqrt(max(0.0, float(np.mean(z)))) if len(z) else np.nan
    return EST


def s_bara(EST, t, y, m, B):
    if 1080 <= m <= 1120:
        w = "vhod"
    elif 600 <= m <= 630:
        w = "vyhod"
    elif B and 790 <= m <= 810:
        w = "vyhodB"
    else:
        w = "den"
    v = EST.get((t, y, w), np.nan)
    if np.isnan(v):
        v = EST.get((t, y, "den"), np.nan)
    return 0.0 if np.isnan(v) else v


def adj_spreda(q, poz, EST, B):
    out = {}
    for t, pp in poz.items():
        b = q["bary"][t]; dp = np.abs(pp - np.r_[0.0, pp[:-1]]); k = np.flatnonzero(dp != 0); adj = np.zeros(len(pp))
        if len(k):
            god = pd.DatetimeIndex(b["den"].to_numpy()[k]).year; mn = _mn(b["vremya"])[k]
            adj[k] = -dp[k] * np.array([s_bara(EST, t, y, m, B) for y, m in zip(god, mn)]) / 2.0
        out[t] = adj
    return out


def sdelki_spred(q, sd, adj):
    sd = sd.copy(); r = sd["rezultat"].to_numpy(float).copy()
    for i, (t, vh, vy) in enumerate(zip(sd["ticker"], sd["vhod"], sd["vyhod"])):
        vr = q["bary"][t]["vremya"].to_numpy(); a = np.searchsorted(vr, np.datetime64(vh))
        e = len(vr) - 1 if pd.isna(vy) else np.searchsorted(vr, np.datetime64(vy))
        r[i] += adj[t][a:e + 1].sum()
    sd["rezultat"] = r
    return sd


def za_vychetom(q, poz, sd, EST, B):
    adj = adj_spreda(q, poz, EST, B)
    return dni_iz(q, poz, adj), sdelki_spred(q, sd, adj)
