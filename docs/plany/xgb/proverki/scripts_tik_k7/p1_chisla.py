"""Пункты 1 и 8: М17 dev / full / 2019 для T12_20v100·T2c30 (h5) и T19u25·T2a (h22) из ячеек своим кодом; сверка с krug_7/VYBOR.csv и STUPENI.csv.
Вклад деревьев (п. 8): те же формы у справок T18gp_0 (опора без деревьев) и T12_18gp12 — dev / full / 2019 -> VK7_CHISLA.csv, VK7_VKLAD.csv. Запуск: python3 -W ignore p1_chisla.py"""
from libk7 import *

PAIRS = [(5, "T12_20v100", "T2c30"), (22, "T19u25", "T2a")]
REFS = ["T18gp_0", "T12_18gp12", "T18gp12_5"]


def nums(stage, h, form):
    d = load_stage(stage, h)
    chk = dict(rows=len(d), dup=int(d.duplicated(["ticker", "date"]).sum()), max_tdate=str(d["tdate"].max())[:10], rv_le0=int((d["rv"] <= 0).sum()),
               year_ne_anchor=int((d["date"].dt.year != d["anchor"]).sum()), n_tick=d["ticker"].nunique())
    L = loss_form(d, form)
    return {w: m17(window(L, w)) for w in ("dev", "full", "2019")}, chk, d


rows, chks = [], []
vyb = pd.read_csv(KR7 / "VYBOR.csv", sep=";")
for h, st, form in PAIRS:
    v, chk, _ = nums(st, h, form)
    a = vyb[vyb["h"] == h].iloc[0]
    assert a["stupen"] == st and a["forma"] == form
    aut = {"dev": num(a["M17_dev"]), "full": num(a["M17_full"]), "2019": num(a["M17_2019"])}
    for w in v:
        rows.append(dict(h=h, stupen=st, forma=form, okno=w, moe=round(v[w], 6), avtor=aut[w], delta=round(v[w] - aut[w], 6), sovpalo_4znaka=abs(round(v[w], 4) - aut[w]) < 1e-9))
    chk.update(h=h, stupen=st)
    chks.append(chk)
    print(h, st, form, {k: round(x, 6) for k, x in v.items()}, "автор", aut)
pd.DataFrame(rows).to_csv(OUT / "VK7_CHISLA.csv", index=False)
pd.DataFrame(chks).to_csv(OUT / "VK7_OKNA.csv", index=False)
print(pd.DataFrame(chks).to_string())

# сверка со STUPENI.csv: все пары, которые есть в файле, для двух ступеней (11 форм) — полный перерасчёт
S = pd.read_csv(KR7 / "STUPENI.csv", sep=";")
ver = []
for h in (5, 22):
    for st in ("T12_20v100", "T19u25", "T18gp_0", "T12_18gp12"):
        d = load_stage(st, h)
        for f in FORMS11:
            if f in ("T2v",):
                continue
            L = loss_form(d, f)
            r = S[(S["stupen"] == st) & (S["forma"] == f) & (S["h"] == h)]
            if len(r) != 1:
                ver.append(dict(h=h, stupen=st, forma=f, nstroka=len(r)))
                continue
            r = r.iloc[0]
            mv = {w: m17(window(L, w)) for w in ("dev", "full", "2019")}
            ver.append(dict(h=h, stupen=st, forma=f, nstroka=1, dev=mv["dev"], full=mv["full"], y2019=mv["2019"],
                            d_dev=abs(round(mv["dev"], 4) - num(r["M17_dev"])), d_full=abs(round(mv["full"], 4) - num(r["M17_full"])), d_2019=abs(round(mv["2019"], 4) - num(r["M17_2019"]))))
V = pd.DataFrame(ver)
V.to_csv(OUT / "VK7_STUPENI_SVERKA.csv", index=False)
print(V.to_string())
bad = V[(V.get("d_dev", 0) > 1.5e-4) | (V.get("d_full", 0) > 1.5e-4) | (V.get("d_2019", 0) > 1.5e-4) | (V["nstroka"] != 1)]
print("расхождений > 1,5e-4:", len(bad))
print(bad.to_string())

# п. 8: вклад деревьев
vk = []
for h, st, form in PAIRS:
    for ref in ("T18gp_0", "T12_18gp12"):
        for f in (form, "T2c30"):
            d = load_stage(ref, h)
            L = loss_form(d, f)
            mv = {w: m17(window(L, w)) for w in ("dev", "full", "2019")}
            vk.append(dict(h=h, stupen=ref, forma=f, **{k: round(x, 6) for k, x in mv.items()}))
    v, _, _ = nums(st, h, form)
    vk.append(dict(h=h, stupen=st, forma=form, **{k: round(x, 6) for k, x in v.items()}))
    v2, _, _ = nums(st, h, "T2c30")
    vk.append(dict(h=h, stupen=st, forma="T2c30", **{k: round(x, 6) for k, x in v2.items()}))
pd.DataFrame(vk).to_csv(OUT / "VK7_VKLAD.csv", index=False)
print(pd.DataFrame(vk).to_string())
