"""s1: стенд; п. 1 (контроль: база, С, В, С+В), п. 2 (Я2: то же), п. 3 (С+В и Я2+С+В без сезона отсечек), п. 4 (по годам).
Пишет только в c111s_S5."""
import sys, time, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S5")
from c111s5_lib import *  # noqa
import c111s5_lib as Z

t0 = time.time(); print("старт", pd.Timestamp.now().strftime("%H:%M:%S"), flush=True)
x47 = syrye(B17, DOPV); assert x47["vremya"].max() < GR1; r47 = rynok(x47); st = r47["stavka"]
print("ДАТЫ ОК: последний бар", x47["vremya"].max(), flush=True)
d60, d61 = den61(r47["dni"]); W = (d61, GR); OKR = D.OKNA["R"]
c8 = pickle.load(open(Z.SP + "/c108s_S5/s1.pkl", "rb")); assert c8["W"] == W; S0 = c8["S"]
V = oborot(x47, d60); Y2 = mesta(V, B47, 17, 32); assert Y2 == c8["Y"][2]; del c8
r17 = rynok(syrye(B17, [])); print("окно W", W[0].date(), W[1].date(), "; окно R", OKR, flush=True)
S13 = spred_slovar(r47, B47, S0, "13:30")
for k in ("vh", "vy"):
    print("медиана S (%%) по 17 бумагам, окно %s: 10:30-база %s | 13:30 %s" % (k, " ".join(
        "%.4f" % (100 * np.nanmedian([S0[(t, k)].get(y, np.nan) for t in B17])) for y in GODY), " ".join(
        "%.4f" % (100 * np.nanmedian([S13[(t, k)].get(y, np.nan) for t in B17])) for y in GODY)), flush=True)
RES, POZ = {}, {}


def chetyre(imya, r, N, bum, ban):
    for vv in ("10:30", "13:30"):
        s_opisaniem(vremya_vyhoda=vv); t1 = time.time()
        try:
            d, sd, pz = progon(r, N, ban)
        except ISP.OshibkaYadra as e:
            vernut(); print("%s %s ОТКАЗ ДВИЖКА: %s" % (imya, vv, e), flush=True); zapis("%s, выход %s — ОТКАЗ ДВИЖКА: %s" % (imya, vv, e), "отказ")
            continue
        vernut(); S = spred_slovar(r, bum, S0, vv); kB = "" if vv == "10:30" else "+В"
        ds = za_spredom(r, d, pz, S, W)
        for nm, dd, SS in ((imya + kB, d, None), (imya + "+С" + kB, ds, S)):
            dm, _ = masht(dd, sd, bum, N) if N != len(bum) else (dd, sd)
            m = svodka(dm, sd, st, bum, W, OKR); sr = sr_sdelka(sd, W, SS); srR = sr_sdelka(sd, OKR, SS)
            m["sr"] = sr; m["srR"] = srR; RES[nm] = m
            print(stroka(nm, m, sr), "| на R ср.сделка %.3f" % srR[0], "(%.0f с)" % (time.time() - t1), flush=True)
        POZ[(imya, vv)] = (d, sd, pz, S)


chetyre("К", r17, 17, B17, None)
chetyre("Я2", r47, 16, B47, maska_vne(r47, Y2, d61))
print("СВЕРКА: К база R %.6f (2,726779); К W %.3f (2,636); К+С R %.3f (c90 1,944) W %.3f (c95 1,799); К+В R %.3f (c83 1,983); Я2 %.6f (2,678637); "
      "Я2+С %.3f (c96 1,664)" % (RES["К"]["shR"], RES["К"]["sh"], RES["К+С"]["shR"], RES["К+С"]["sh"], RES["К+В"]["shR"], RES["Я2"]["sh"],
                                 RES["Я2+С"]["sh"]), flush=True)
for b in ("К", "Я2"):
    if b + "+С+В" not in RES:
        continue
    x = {k: RES[b + k]["sh"] / RES[b]["sh"] for k in ("+С", "+В", "+С+В")}
    print("ДОЛИ %s: С %.3f; В %.3f; произведение %.3f; С+В %.3f; разность (С+В) − произв. %.3f" % (
        b, x["+С"], x["+В"], x["+С"] * x["+В"], x["+С+В"], x["+С+В"] - x["+С"] * x["+В"]), flush=True)
# --- п. 3: без сезона отсечек (сделки с датой бара входа 15.05–15.08 сняты, дни в календаре)
for imya, r, N, bum in (("К", r17, 17, B17), ("Я2", r47, 16, B47)):
    if (imya, "13:30") not in POZ:
        continue
    d, sd, pz, S = POZ[(imya, "13:30")]
    pzb, sv = bez_sdelok(r, pz, sd, sezon(sd)); db = dni_iz(r, pzb); dbs = za_spredom(r, db, pzb, S, W)
    dm, _ = masht(dbs, sd, bum, N) if N != len(bum) else (dbs, sd)
    sdb = sd[~sezon(sd)]; m = svodka(dm, sdb, st, bum, W, OKR); sr = sr_sdelka(sdb, W, S); m["sr"] = sr
    RES[imya + "+С+В без сезона"] = m
    print(stroka(imya + "+С+В−сез", m, sr), "| сборка max|Δ| %.1e; снято сделок %d из %d" % (sv, sezon(sd).sum(), len(sd)), flush=True)
# --- п. 4: по годам
for k in ("К+С+В", "Я2+С+В"):
    if k in RES:
        g = RES[k]["gody"]
        print("П4 %s: %s | лет < 1,0: %d; < 0: %d" % (k, " ".join("%d %.3f" % (y, g[y]) for y in GODY), sum(v < 1 for v in g.values()),
                                                       sum(v < 0 for v in g.values())), flush=True)
sohr("s1", {"RES": RES, "W": W, "Y2": Y2})
for nm, m in RES.items():
    zapis(nm, "точка", m)
print("сек", round(time.time() - t0), "конец", pd.Timestamp.now().strftime("%H:%M:%S"))
