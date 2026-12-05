"""Пункт 5: правило выбора круга 7 по krug_7/STUPENI.csv своим кодом (чтение csv через pandas, функций обёртки нет).
Допуск пары: 2019 ≤ порог (h5 0,3741; h22 0,4555) и прежние цели (full h5 ≤ 0,930, h22 ≤ 1,100; 2019 ≤ 0,385; ≤ 0,459). Не-справочные: имя не оканчивается на «_0» (справки «-0» — T18gp_0, T19p_0, T20c_0 …)
и не «_d / _d5» (сверка IRAO — не круг, в выбор не входит). Выбор: допущенная пара с наименьшим М17 dev (ничья — не встретилась; проверяется).
Точные пороги: 2019 прежней версии T12_18gp12·T2c30 из ячеек (0,374111…; 0,455467…) — пары с округлённым 2019 вблизи порога пересчитываются из ячеек (exp-формы с s²-обуч; T2b — s2_val/2; T2v — из ostatki).
Допуск 2019 «≤» применяется к ТОЧНОМУ значению против точного порога. -> VK7_PRAVILO.csv, VK7_PRAVILO_TOP.csv. Запуск: python3 -W ignore p5_pravilo.py"""
from libk7 import *

S = pd.read_csv(KR7 / "STUPENI.csv", sep=";", decimal=",")
TH = {5: dict(t19=0.3741, full=0.930, t19c=0.385), 22: dict(t19=0.4555, full=1.100, t19c=0.459)}
ref = S["stupen"].str.endswith("_0") | S["stupen"].str.contains("_d") | (S["spravka"] == "да")
print("справочных по имени:", int(S["stupen"].str.endswith("_0").sum()), " «_d»:", int(S["stupen"].str.contains("_d").sum()), " spravka==да:", int((S["spravka"] == "да").sum()),
      " сколько по имени «_0/_d», не помеченных spravka:", int(((S["stupen"].str.endswith("_0") | S["stupen"].str.contains("_d")) & (S["spravka"] != "да")).sum()))
S["ref_my"] = S["stupen"].str.endswith("_0") | S["stupen"].str.contains("_d")
S["dop_my"] = [(r.M17_2019 <= TH[r.h]["t19"]) and (r.M17_full <= TH[r.h]["full"]) and (r.M17_2019 <= TH[r.h]["t19c"]) if r.h in TH else False for r in S.itertuples()]
print("допуск: у автора да", int((S["dopusk"] == "да").sum()), " у меня да", int(S["dop_my"].sum()), " расхождений:", int(((S["dopusk"] == "да") != S["dop_my"]).sum()))
print(S[(S["dopusk"] == "да") != S["dop_my"]][["stupen", "forma", "h", "M17_2019", "M17_full", "dopusk"]].head(20).to_string())

# точные пороги: 2019 версии T12_18gp12·T2c30
EX = {}
for h in (5, 22):
    d = load_stage("T12_18gp12", h)
    EX[h] = m17(window(loss_form(d, "T2c30"), "2019"))
print("точные пороги 2019 (T12_18gp12·T2c30):", EX)


def exact_2019(stage, h, form):
    """Точное М17 2019 пары (ступень, форма) из ячеек; None — если форма недоступна моему коду (слои f_*, T2v)."""
    q0 = pd.read_parquet(CELLS / stage / f"AFLT_h{h}_2019.parquet")
    if "yhat" not in q0.columns or form == "T2v":
        return None
    return m17(window(loss_form(load_stage(stage, h, anchors=[2019]), form), "2019"))


rows = []
for h in (5, 22):
    T = S[(S["h"] == h) & ~S["ref_my"]].copy()
    cand = T[T["dop_my"]].sort_values("M17_dev")
    best_a = cand.iloc[0]
    ties = int((cand["M17_dev"] == best_a["M17_dev"]).sum())
    print(f"h{h}: допущенных не-справочных (у меня) {len(cand)}; лучшая по dev: {best_a['stupen']} · {best_a['forma']} dev {best_a['M17_dev']} full {best_a['M17_full']} 2019 {best_a['M17_2019']}; ничьих по dev {ties}")
    print(cand.head(6)[["stupen", "forma", "M17_dev", "M17_full", "M17_2019"]].to_string())
    # точные пороги: кандидаты — пары с округлённым 2019 ≤ порог + 0,0002 (чтобы не потерять пересчитываемые), пересчёт exact для тех, у кого округлённое 2019 в 0,0002 от точного порога
    near = T[(T["M17_2019"] - EX[h]).abs() <= 0.00015].copy()
    print(f"h{h}: пар с округлённым 2019 в ±0,00015 от точного порога {EX[h]:.6f}: {len(near)}")
    exv = []
    for r in near.itertuples():
        exv.append(exact_2019(r.stupen, h, r.forma))
    near["exact_2019"] = exv
    near["dop_exact"] = [(e is not None) and (e <= EX[h] + 1e-12) and (r.M17_full <= TH[h]["full"]) and (e <= TH[h]["t19c"]) for e, r in zip(exv, near.itertuples())]
    print(near[["stupen", "forma", "M17_dev", "M17_2019", "exact_2019", "dop_exact", "dopusk"]].to_string())
    near.to_csv(OUT / f"VK7_PRAVILO_NEAR_h{h}.csv", index=False)
    # выбор при точных порогах: допущенные по округлению, у которых точное 2019 известно и ≤ EX, плюс те, у кого exact не вычислим — остаются по округлённому
    ok = []
    for r in cand.itertuples():
        e = exact_2019(r.stupen, h, r.forma) if abs(r.M17_2019 - EX[h]) <= 0.00015 else None
        ok.append(True if e is None else e <= EX[h] + 1e-12)
    cand2 = cand[np.array(ok)]
    best_e = cand2.iloc[0]
    print(f"h{h}: выбор при точном пороге: {best_e['stupen']} · {best_e['forma']} dev {best_e['M17_dev']}; исключено допущенных: {int((~np.array(ok)).sum())}")
    # запас версии по 2019 до порога
    rows.append(dict(h=h, n_dopusk=len(cand), vybor=f"{best_a['stupen']}·{best_a['forma']}", dev=best_a["M17_dev"], full=best_a["M17_full"], y2019=best_a["M17_2019"], ties=ties,
                     vybor_tochn=f"{best_e['stupen']}·{best_e['forma']}", n_isklyucheno_tochn=int((~np.array(ok)).sum()), tochn_porog=EX[h],
                     vtoroy=f"{cand.iloc[1]['stupen']}·{cand.iloc[1]['forma']}", vtoroy_dev=cand.iloc[1]["M17_dev"], otryv_dev=round(cand.iloc[1]["M17_dev"] - best_a["M17_dev"], 4),
                     n_otkryto=int(len(T)), n_dev_luchshe_vybora=int((T["M17_dev"] < best_a["M17_dev"]).sum())))
    cand.head(15).to_csv(OUT / f"VK7_PRAVILO_TOP_h{h}.csv", index=False)
pd.DataFrame(rows).to_csv(OUT / "VK7_PRAVILO.csv", index=False)
print(pd.DataFrame(rows).T.to_string())
V = pd.read_csv(KR7 / "VYBOR.csv", sep=";")
print(V[["h", "stupen", "forma"]].to_string())
