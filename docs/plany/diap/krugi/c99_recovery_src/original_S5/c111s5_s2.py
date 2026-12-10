"""s2 <vv>: своя идея — 9 точек сетки (filtr_obem × rost_pct) при выходе vv ∈ {13:20, 13:30, 13:40}, портфель 1401 на 17, каждая за
вычетом спреда (окно выхода — три бара с бара выхода). Сохраняет дни (С+В) по точкам в c111s_S5/setka_<vv>.pkl."""
import sys, time, pickle, itertools
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S5")
from c111s5_lib import *  # noqa
import c111s5_lib as Z

vv = sys.argv[1]; assert vv in ("13:20", "13:30", "13:40")
t0 = time.time(); print("старт", vv, pd.Timestamp.now().strftime("%H:%M:%S"), flush=True)
x17 = syrye(B17, []); assert x17["vremya"].max() < GR1; r17 = rynok(x17); st = r17["stavka"]
print("ДАТЫ ОК: последний бар", x17["vremya"].max(), flush=True)
S0 = pickle.load(open(Z.SP + "/c108s_S5/s1.pkl", "rb"))["S"]; W = (pd.Timestamp("2015-01-01"), GR)
S = spred_slovar(r17, B17, S0, vv); out = {}
for fo, ro in itertools.product((1.5, 2.0, 2.5), (1.0, 1.5, 2.0)):
    s_opisaniem(filtr_obem=fo, rost_pct=ro, vremya_vyhoda=vv)
    try:
        d, sd, pz = progon(r17, 17)
    finally:
        vernut()
    assert d["den"].max() <= GR
    ds = za_spredom(r17, d, pz, S, W)[["ticker", "den", "net", "eksp", "vhody"]]
    vy = pd.to_datetime(sd["vyhod"].dropna()); hm = vy.dt.hour * 100 + vy.dt.minute; h = int(vv.replace(":", ""))
    out[(fo, ro, vv)] = {"d": ds, "vyh": (int((hm == h).sum()), int((hm < h).sum()), int((hm > h).sum()))}
    print((fo, ro, vv), "Ш С+В R %.4f; 18-21 %.4f; выходы в срок / раньше / позже %s (%.0f с)" % (
        shw(ds, st, B17, *D.OKNA["R"]), shw(ds, st, B17, "2018-01-01", "2021-12-31"), out[(fo, ro, vv)]["vyh"], time.time() - t0), flush=True)
sohr("setka_" + vv.replace(":", ""), out)
print("сек", round(time.time() - t0), "конец", pd.Timestamp.now().strftime("%H:%M:%S"))
