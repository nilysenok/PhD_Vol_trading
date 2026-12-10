"""s2: п. 3 — «С + В» и «Я2 + С + В» без ночей с датой входа 15.05–15.08 (серии обнулены, места top_n не отдаются; как c98);
п. 4 — годы (из s1) и число лет ниже 1,0 / 0; доли (п. 1–2): С/база × В/база против (С + В)/база."""
import sys, time
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S6")
from c111s6_lib import *  # noqa
from c111s6_met import metriki, fmt, bez_rp, sohr, zagr, zapis  # noqa

t0 = time.time(); print("старт", pd.Timestamp.now().strftime("%H:%M:%S"), flush=True)
R = rynok47(); st = R["stavka"]; B47 = sorted(R["bumagi"]); d60, r0 = den61(R)
S1 = zagr("s1"); TAB = S1["TAB"]; EST = spred(R, B47); OUT = {}
for nm, bum, N, poz, sd in (("К", B17, 17, S1["K"]["poz"]["B"], S1["K"]["sd"]["B"]), ("Я2", B47, 16, S1["Y"]["poz"]["B"], S1["Y"]["sd"]["B"])):
    q = podnabor(R, bum); mk = maska_sezona(sd); w = (pd.to_datetime(sd["vhod"]) >= r0).to_numpy()
    pz = snyat(q, poz, sd, mk); sd2 = sdelki(q, pz)
    assert len(sd2) == len(sd) - mk.sum(), (len(sd2), len(sd), mk.sum())
    d, s = za_vychetom(q, pz, sd2, EST, True); m = metriki(d, s, st, bum, N, r0)
    print("П3 %s С+В без сезона: снято %d из %d (на R' %d из %d) | %s" % (nm, mk.sum(), len(sd), (mk & w).sum(), w.sum(), fmt(m)), flush=True)
    zapis("в поправку (п. 3: %s + С + В без ночей с датой входа 15.05–15.08; серии обнулены, места не отдаются; R')" % nm, "точка", m)
    OUT[nm] = (bez_rp(m), int((mk & w).sum()), int(w.sum()))
# п. 4 и доли
for nm in ("К", "Я2"):
    g = TAB[nm + " С+B"][1]["gody"]
    print("П4 %s С+В годы %s; ниже 1,0: %d (%s); ниже 0: %d" % (nm, " ".join("%d %.3f" % (y, g[y]) for y in sorted(g)),
          sum(v < 1 for v in g.values()), " ".join(str(y) for y in sorted(g) if g[y] < 1), sum(v < 0 for v in g.values())), flush=True)
for nm in ("К", "Я2"):
    for j, okn in ((1, "R'"), (0, "R")):
        if TAB[nm + " baza"][j] is None:
            continue
        b, c, v, cv = (TAB[nm + " " + k][j]["sh"] for k in ("baza", "С+baza", "B", "С+B"))
        print("ДОЛИ %s %s: С %.3f; В %.3f; произведение %.3f; С+В %.3f; разность %.3f" % (nm, okn, c / b, v / b, c / b * v / b, cv / b,
              cv / b - c / b * v / b), flush=True)
zapis("таблица (п. 4 и доли п. 1–2): годы «С + В» и «Я2 + С + В», число лет ниже 1,0 и 0; произведение долей против доли «С + В» — из тех же прогонов",
      "таблица")
sohr("s2", OUT)
print("сек", round(time.time() - t0), "конец", pd.Timestamp.now().strftime("%H:%M:%S"))
