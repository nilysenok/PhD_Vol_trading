"""s3: своя идея — честный порядок по годам 2018–2021 на сетке 27 точек «С + В» (setka_*.pkl); заглядывание; проверка выходов Я2 + В.
Пишет только в c111s_S5."""
import sys, time, pickle, math
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S5")
from c111s5_lib import *  # noqa
import c111s5_lib as Z

t0 = time.time(); print("старт", pd.Timestamp.now().strftime("%H:%M:%S"), flush=True)
S = {}
for v in ("1320", "1330", "1340"):
    S.update({k: z["d"] for k, z in pickle.load(open(Z.MY + "/setka_%s.pkl" % v, "rb")).items()})
assert len(S) == 27 and all(d["den"].max() <= GR for d in S.values())
st = pickle.load(open(Z.SP + "/c108s_S5/s1.pkl", "rb"))  # только ставка из рынка — ниже берём из рынка 17
x17 = syrye(B17, []); r17 = rynok(x17); st = r17["stavka"]; print("ДАТЫ ОК: последний бар", x17["vremya"].max(), flush=True)
BAZA = (2.0, 1.5, "13:30"); GT = [2018, 2019, 2020, 2021]; W = (pd.Timestamp("2018-01-01"), pd.Timestamp("2021-12-31"))


def vybor(S, T, mut=False):
    b = "%d-12-31" % (T if mut else T - 1)
    return max(S, key=lambda k: (shw(S[k], st, B17, "2015-01-01", b), str(k)))


def skleika(kuski):
    rp = pd.concat([P.ryad_portfelya(S[k], st, (pd.Timestamp(T, 1, 1), pd.Timestamp(T, 12, 31)), B17) for T, k in kuski])
    L = ((W[1] - W[0]).days + 1) / 365.25
    return P._sharpe(rp["excess"].to_numpy(), rp["total"].to_numpy(), math.sqrt(len(rp) / L)), rp


kuski = [(T, vybor(S, T)) for T in GT]
for T, k in kuski:
    print("T %d: выбрана точка %s (Ш 2015..T−1 %.3f); Ш года T %.3f; точка С+В в году T %.3f" % (
        T, k, shw(S[k], st, B17, "2015-01-01", "%d-12-31" % (T - 1)), shw(S[k], st, B17, "%d-01-01" % T, "%d-12-31" % T),
        shw(S[BAZA], st, B17, "%d-01-01" % T, "%d-12-31" % T)), flush=True)
sh, rp = skleika(kuski); shb_gl, _ = skleika([(T, BAZA) for T in GT]); shb = shw(S[BAZA], st, B17, *W)
vse = {k: shw(d, st, B17, *W) for k, d in S.items()}; best = max(vse, key=vse.get); mesto = sorted(vse, key=lambda k: -vse[k]).index(BAZA) + 1
print("СВОЯ: склейка 2018–2021 Ш %.3f; точка С+В (2,0/1,5/13:30) на 2018–2021 %.3f (склейкой тех же лет %.3f); доля %.3f; лучшая задним числом %s "
      "%.3f; место точки С+В %d из 27; сетка 2018–2021 мин/мед/макс %.3f/%.3f/%.3f" % (
          sh, shb, shb_gl, sh / shb, best, vse[best], mesto, min(vse.values()), np.median(list(vse.values())), max(vse.values())), flush=True)
print("годы склейки:", " ".join("%d %.2f" % (T, P.srez_goda(rp, pd.Timestamp(T, 1, 1), pd.Timestamp(T, 12, 31))["sharpe_ew"]) for T in GT), flush=True)
# заглядывание: порча дней с 01.01.T не меняет выбор года T; мутация «окно включает T» меняет
rng = np.random.default_rng(SEED); izm, mut = 0, 0
for T, k in kuski:
    Sp = {}
    for kk, d in S.items():
        d = d.copy(); m = (d["den"] >= pd.Timestamp(T, 1, 1)).to_numpy()
        d.loc[m, "net"] = d.loc[m, "net"].to_numpy() * rng.uniform(0.5, 1.5, m.sum()) + rng.normal(0, 0.002, m.sum()); Sp[kk] = d
    izm += vybor(Sp, T) != k; mut += vybor(S, T, mut=True) != k
print("ЗАГЛЯДЫВАНИЕ: порча дней с 01.01.T изменила выбор %d из 4; мутация «окно включает T» изменила выбор %d из 4" % (izm, mut), flush=True)
zapis("своя (предзапись 19:36:58): честный порядок по годам 2018–2021 на сетке 27 точек 1401 «С + В» (filtr_obem 1,5/2,0/2,5 × rost_pct "
      "1,0/1,5/2,0 × выход 13:20/13:30/13:40, у всех участников; спред — окно выхода три бара с бара выхода); склейка Ш %.3f против точки С+В "
      "%.3f на 2018–2021 (доля %.3f); выбор по годам %s; заглядывание: порча %d из 4, мутация %d из 4" % (
          sh, shb, sh / shb, "; ".join("%d %s" % (T, k) for T, k in kuski), izm, mut), "точка", {"sh": sh})
pickle.dump({"kuski": kuski, "sh": sh, "shb": shb, "vse": vse, "izm": izm, "mut": mut}, open(Z.MY + "/s3.pkl", "wb"))
# проверка выходов Я2 + В (не новая точка: тот же прогон, что в s1)
x47 = syrye(B17, DOPV); r47 = rynok(x47); d60, d61 = den61(r47["dni"]); Y2 = mesta(oborot(x47, d60), B47, 17, 32)
s_opisaniem(vremya_vyhoda="13:30")
try:
    d, sd, pz = progon(r47, 16, maska_vne(r47, Y2, d61))
finally:
    vernut()
vy = pd.to_datetime(sd["vyhod"].dropna()); hm = vy.dt.hour * 100 + vy.dt.minute
print("ВЫХОДЫ Я2+В: в 13:30 %d, раньше %d, позже %d; сделок %d; Ш W %.3f (s1 1,332)" % (
    (hm == 1330).sum(), (hm < 1330).sum(), (hm > 1330).sum(), len(sd), metriki(*masht(d, sd, B47, 16), st, B47, (d61, GR), korotko=True)["sh"]))
print("сек", round(time.time() - t0), "конец", pd.Timestamp.now().strftime("%H:%M:%S"))
