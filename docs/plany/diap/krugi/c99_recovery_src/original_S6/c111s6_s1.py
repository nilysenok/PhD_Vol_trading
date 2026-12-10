"""s1: стенд (движок 2,890; тождество X 10:10 у 17 и Я2; c83 13:30 = 2,180; c90 С 2,141 / 1,898; c96 Я2 2,396 / 1,547);
п. 1 (контроль: база, С, В, С + В) и п. 2 (Я2: то же) на R' и на R."""
import sys, time
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S6")
from c111s6_lib import *  # noqa
from c111s6_met import metriki, fmt, bez_rp, sohr, zapis  # noqa

t0 = time.time(); print("старт", pd.Timestamp.now().strftime("%H:%M:%S"), flush=True)
R = rynok47(); st = R["stavka"]; B47 = sorted(R["bumagi"]); d60, r0 = den61(R)
print("макс. бар", max(b["vremya"].max() for b in R["bary"].values()), "r0", r0.date(), flush=True)
# ---- движок
q17 = podnabor(R, B17); ISP.N_BUMAG = 17
e = DV.poschitat(q17, VAR.normalizovat(op355()), s_poziciyami=True)
de = e["dni"].sort_values(["ticker", "den"], kind="stable").reset_index(drop=True)
she = P.pokazateli(de, st, (R15, KONEC), B17)["sharpe_ew"]
EST = spred(R, B47)
OUT = {"r0": r0}


def nabor(nm, bum, N, zapret):
    q, p1, p2 = pravila(R, bum, N, zapret)
    p0 = sdvig(q, p1, X_BAZA); dt = max(float(np.abs(p0[t] - p1[t]).max()) for t in q["bumagi"])
    print("СТЕНД %s тождество X 10:10: max|Δp1| %g" % (nm, dt), flush=True)
    res = {}
    for kl, X in (("baza", None), ("B", X_B), ("B1330", 810)):
        pp = p1 if X is None else sdvig(q, p1, X)
        try:
            poz, d, sd = sobrat(q, pp, p2, N)
        except ISP.OshibkaYadra as ex:
            print("ОТКАЗ ПЛЕЧА %s %s: %s; плечо max %.3f" % (nm, kl, ex, plecho_max(q, {t: np.maximum(pp[t], p2[t]) for t in pp}) / N), flush=True)
            continue
        res[kl] = (poz, d, sd); print("  %s %s плечо max %.3f сделок %d" % (nm, kl, plecho_max(q, poz) / N, len(sd)), flush=True)
    return q, p1, p2, res


# ---- контроль (17)
q, p1K, p2K, rK = nabor("К", B17, 17, None)
dK = rK["baza"][1]
dn = float(np.abs(de["net"].to_numpy() - dK["net"].to_numpy()).max())
print("СТЕНД движок 355 р. 1 на 17: Ш R %.4f; свой путь строк %d/%d max|Δnet| %.1e сделок %d/%d" % (
    she, len(de), len(dK), dn, len(e["sdelki"]), len(rK["baza"][2])), flush=True)
zapis("процедура: стенд — движок 355 р. 1 на 17 рынка 47 Ш R %.4f; свой путь (p1, p2 `c_posle._pravila`, max) max|Δnet| %.1e; тождество "
      "сдвига X 10:10" % (she, dn), "процедура")
TAB = {}
for nm, (q_, rr, bum, N) in {"К": (q, rK, B17, 17)}.items():
    pass
for kl, ops, vid in (("baza", "пересчёт известного: контроль 355 р. 1 на 17", "пересчёт"),
                     ("B1330", "пересчёт известного (стенд c83): контроль, выход первого правила 13:30", "пересчёт"),
                     ("B", "в поправку (п. 1, В): контроль, выход первого правила открытием первого бара ≥ 13:10 вместо 10:10, входы = базы", "точка")):
    poz, d, sd = rK[kl]
    for B in (False, True):
        if B and kl == "B1330":
            continue
        if B:
            d, sd = za_vychetom(q, poz, sd, EST, kl != "baza")
        mR = metriki(d, sd, st, B17, 17, R15); m = metriki(d, sd, st, B17, 17, r0)
        key = ("С+" if B else "") + kl
        print("П1 К %-9s R %.3f | R' %s" % (key, mR["sh"], fmt(m)), flush=True)
        TAB["К " + key] = (bez_rp(mR), bez_rp(m))
        if kl == "baza" and B:
            zapis("пересчёт известного: контроль за вычетом спреда (c90 2,141 на R; c96 1,898 на R')", "пересчёт", m)
        elif B:
            zapis("в поправку (п. 1, С + В): контроль, выход 13:10 и вычет спреда S/2 за сторону (формула c90; окно выхода 13:10–13:30)", "точка", m)
        else:
            zapis(ops + " (Ш R %.3f)" % mR["sh"], vid, m)
OUT["K"] = {"q17": True, "poz": {k: v[0] for k, v in rK.items()}, "sd": {k: v[2] for k, v in rK.items()}}
# ---- Я2
V = oborot_V(R, B47, d60); Y2 = mesta(V, B47, 17, 32); Z = zapret_tab(R, B47, Y2, r0)
for y in GODY:
    print("Я2", y, " ".join(Y2[y]), flush=True)
qY, p1Y, p2Y, rY = nabor("Я2", B47, 16, Z)
for kl in ("baza", "B"):
    if kl not in rY:
        continue
    poz, d, sd = rY[kl]
    for B in (False, True):
        if B:
            d, sd = za_vychetom(qY, poz, sd, EST, kl != "baza")
        m = metriki(d, sd, st, B47, 16, r0)
        key = ("С+" if B else "") + kl
        print("П2 Я2 %-9s R' %s" % (key, fmt(m)), flush=True)
        TAB["Я2 " + key] = (None, bez_rp(m))
        if kl == "baza":
            zapis("пересчёт известного: Я2 (места 17–32 из 47, делитель 16)%s (c96 %s)" % (" за вычетом спреда" if B else "", "1,547" if B else "2,396"),
                  "пересчёт", m)
        else:
            zapis("в поправку (п. 2, Я2 + %s): выход 13:10%s" % ("С + В" if B else "В", " и вычет спреда (окно выхода 13:10–13:30)" if B else ""),
                  "точка", m)
OUT["Y"] = {"Y2": Y2, "poz": {k: v[0] for k, v in rY.items()}, "sd": {k: v[2] for k, v in rY.items()}}
OUT["TAB"] = TAB
sohr("s1", OUT)
print("сек", round(time.time() - t0), "конец", pd.Timestamp.now().strftime("%H:%M:%S"))
