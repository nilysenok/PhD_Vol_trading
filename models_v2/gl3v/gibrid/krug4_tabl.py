"""Таблицы круга 4 (К07): REZ, ZNACH, SLOI, STRESS, VKLAD_GOD_MES, KONTROL_K2, справочные MYAGKOE_H22 и POTOLKI_T2019, PERIOD_2026, реестры и ряды Г4."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, potolki as POT, pravila_p as PP, pravila_s as SS, pravila_v as V, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie

POMETKA = "отбор по full на уровне семейств"
SPRAV = "справочно, не кандидат; " + POMETKA
VARIANTY = ("A2", "G3", "G3_bez_V", "S_bez_V", "G3_S", "G3_V2", "G4", "G3_S2", "G3_k2")
LESTNICA = (("G3", "G3"), ("+S", "G3_S"), ("+V2", "G4"))
OKNA = {"2020_fev_apr": (2020, (2, 3, 4)), "2022_yan_mar": (2022, (1, 2, 3))}
SREZY_2026 = (("2017_2025", (2017, 2025)), ("2017_2026", (2017, 2026)), ("2026_yan_fev", (2026, 2026)))


def _srez(Pf, Pt, per):
    return Pt if per == "T2019" else Pf


def rez(h, Pf, Pt, komp) -> list:
    """Строки REZ: вариант × срез; к цели, к Г3, к лучшей базовой компоненте среза."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g3 = m17_per(P, "f_G3", per)
        for imya in VARIANTY:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), m17_g3=g3, ot_g3=m - g3, ot_g3_pct=100 * (m / g3 - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г4, Г3 + С, Г3 с В2 и Г3 против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G4", "G3_S", "G3_V2", "G3"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def sloi(h, Pf, Pt, komp) -> list:
    """Лестница Г3 → +С → +В2 (приращение к предыдущей ступени) и справочно В2 без С (к Г3)."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g3, prev = m17_per(P, "f_G3", per), None
        for sloj, imya in LESTNICA + (("V2_bez_S_spravochno", "G3_V2"),):
            m = m17_per(P, f"f_{imya}", per)
            pr = np.nan if sloj == "G3" else (m - g3 if imya == "G3_V2" else m - prev)
            rows.append(dict(h=h, period=per, sloj=sloj, ryad=imya, m17=m, prirashchenie=pr, ot_g3_pct=100 * (m / g3 - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
            prev = m if imya != "G3_V2" else prev
    return rows


def stress(h, Pf, mes) -> pd.DataFrame:
    """Доля строк и дат стресса по годам; w по месяцам (сырой и стянутый), доля строк стресса в месяце."""
    d = Pf.assign(god=Pf["date"].dt.year)
    dd = d.groupby(["god", "date"])["stress"].first().reset_index()
    a = d.groupby("god")["stress"].agg(n_strok="size", n_stress="sum").join(dd.groupby("god")["stress"].agg(n_dat="size", n_stress_dat="sum")).reset_index()
    a = a.assign(razdel="god", h=h, dolya_strok=a["n_stress"] / a["n_strok"], dolya_dat=a["n_stress_dat"] / a["n_dat"])
    if not len(mes):
        return a
    d["mesyac"] = d["date"].dt.strftime("%Y-%m")
    g = d.groupby("mesyac").agg(n_strok=("stress", "size"), n_stress=("stress", "sum"), w_sr_strok_stressa=("w_s", lambda x: float(x[x > 0].mean()) if (x > 0).any() else 0.0)).reset_index()
    b = mes.merge(g, on="mesyac", how="left").assign(razdel="mes", h=h)
    b["dolya_strok"] = b["n_stress"] / b["n_strok"]
    return pd.concat([a, b], ignore_index=True)


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г3, Г3 + С, Э, С без В, Г3 с В2, Г4; разность к Г3; окна фев–апр 2020 и янв–мар 2022 отдельно."""
    v = POT.vklad(Pf, ["f_G3", "f_G3_S", "f_G3_bez_V", "f_S_bez_V", "f_G3_V2", "f_G4"])
    v["ryad"] = v["ryad"].str[2:]
    g3 = v[v["ryad"] == "G3"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G3"] = v["vklad"] - g3.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    v = v.assign(razdel="god_mes", okno="-")
    ok = []
    for nm, (god, mes) in OKNA.items():
        x = v[(v["god"] == god) & v["mes"].isin(mes)].groupby("ryad")[["vklad", "dolya", "dolya_strok", "razn_k_G3"]].sum().reset_index()
        ok.append(x.assign(god=god, mes=np.nan, razdel="okno", okno=nm))
    return pd.concat([v] + ok, ignore_index=True).assign(h=h)[["h", "razdel", "okno", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G3"]]


def kontrol_k2(h, Pf, Pt) -> list:
    """Контроль к2: Г3 + С с флагом стресса, сдвинутым на 250 дат, против Г3; выигрыш настоящего флага и контроля; p по DM (Г3 + С и контроль против Г3)."""
    rows = []
    for per in PERIODY:
        P, god = _srez(Pf, Pt, per), ((2019, 2019) if per == "T2019" else (2017, 2025))
        Q = P[P["date"].dt.year != 2022] if per == "full_bez2022" else P
        m = {k: m17_per(P, f"f_{k}", per) for k in ("G3", "G3_S", "G3_k2")}
        p = {k: Z.dm(metr.d_t(Q, f"f_{k}", "f_G3", god).to_numpy(), h)["p2"] for k in ("G3_S", "G3_k2")}
        rows.append(dict(h=h, period=per, m17_g3=m["G3"], m17_g3_s=m["G3_S"], m17_k2=m["G3_k2"], vyigrysh_s=m["G3"] - m["G3_S"], vyigrysh_k2=m["G3"] - m["G3_k2"],
                         vyigrysh_ischez=bool(m["G3"] - m["G3_k2"] <= 0.0), p2_s_k_g3=p["G3_S"], p2_k2_k_g3=p["G3_k2"], sdvig_dat=SS.SDVIG_K2))
    return rows


def myagkoe(per_res: dict, Pf, Pt) -> list:
    """MYAGKOE_H22 (справочно): Г3 (строгое Д), Г3 с LightGBM без сигнала, Г3 с мягким Д и LightGBM без сигнала — на трёх срезах h22."""
    rows = []
    for per in PERIODY:
        r = per_res["T2019" if per == "T2019" else "full"]
        P, base = r["P"], _srez(Pf, Pt, per)
        for imya, col, src in (("G3_strogoe", "f_G3", base), ("G3_lgbm_bs", "f_G3_lgbm_bs", P), ("G3_myagkoe", "f_G3_myagkoe", P)):
            cel = CELI.get((per, 22), np.nan)
            m = m17_per(src, col, per)
            rows.append(dict(h=22, period=per, pravilo=imya, m17=m, cel=cel, ot_celi_pct=100 * (m / cel - 1), m17_g3=m17_per(base, "f_G3", per), ot_g3_pct=100 * (m / m17_per(base, "f_G3", per) - 1),
                             n_gap_strogoe=r["n_gap_s"], n_gap_myagkoe=r["n_gap_m"], pometka="мягкое правило, справочно"))
    return rows


def potolki_t2019(h, df, cols, P) -> pd.DataFrame:
    """POTOLKI_T2019 (справочно, задним числом): потолки по пулу на исправленных Д рядах, строки 2019 года: выбор по строке, по бумаге; множитель по бумаге; статические веса."""
    m = (df["date"].dt.year == 2019).to_numpy()
    d = df[m].reset_index(drop=True)
    F = V.sloj_d(d[list(cols)].to_numpy(float), d["div_s_gap_tp"], d["div_s_g2"])
    rv, tk = d["rv"].to_numpy(float), d["ticker"].to_numpy()
    ti = pd.Categorical(d["ticker"]).codes
    L = metr.qlike(F, rv[:, None])
    out = {"vybor_stroka": POT.m17_poteri(L.min(axis=1), tk)}
    srednee = pd.DataFrame(L).groupby(tk).transform("mean").to_numpy()
    out["vybor_bumaga"] = POT.m17_poteri(L[np.arange(len(L)), srednee.argmin(axis=1)], tk)
    g = P[P["date"].dt.year == 2019].reset_index(drop=True)
    for nm in ("G3", "A2"):
        f = g[f"f_{nm}"].to_numpy(float)
        c = pd.Series(rv / f).groupby(tk).transform("mean").to_numpy()
        out[f"mnozhitel_bumagi_{nm}"] = POT.m17_poteri(metr.qlike(f * c, rv), tk)
    om = SS.om_bumag(ti)
    for lg in (False, True):
        X = np.log(F) if lg else F
        w = PP.minimum_simpleksa_k(X, rv, om, lg)
        z = np.einsum("ij,j->i", X, w)  # не matmul: на macOS BLAS даёт ложные предупреждения
        out[f"stat_obshchie_{'log' if lg else 'ur'}"] = POT.m17_poteri(metr.qlike(np.exp(z) if lg else z, rv), tk)
        fs = np.empty(len(rv))
        for t in np.unique(ti):
            ix = np.flatnonzero(ti == t)
            ws = PP.minimum_simpleksa_k(X[ix], rv[ix], np.full(len(ix), 1.0 / len(ix)), lg)
            zs = np.einsum("ij,j->i", X[ix], ws)
            fs[ix] = np.exp(zs) if lg else zs
        out[f"stat_svoi_{'log' if lg else 'ur'}"] = POT.m17_poteri(metr.qlike(fs, rv), tk)
    cel, g3 = CELI[("T2019", h)], m17_per(P, "f_G3", "T2019")
    return pd.DataFrame([dict(h=h, potolok=k, m17=v, cel=cel, ot_celi_pct=100 * (v / cel - 1), dostizhim=bool(v <= cel), m17_g3=g3, ot_g3_pct=100 * (v / g3 - 1), n_ryadov=len(cols),
                              pometka="потолок, задним числом, справочно") for k, v in out.items()])


def period_2026(Pf, P26, h) -> list:
    """PERIOD_2026: Г3 и Г4 (и две компоненты) в трёх срезах с урезанным пулом; рядом — полный пул на 2017–2025; цена урезания; шесть чисел второго периода."""
    rows = []
    for pul, P, sr in (("polnyj", Pf, SREZY_2026[:1]), ("urezannyj", P26, SREZY_2026)):
        for srez, god in sr:
            for ryad in ("G3", "G4", "harj", "lgbm"):
                col = f"f_{ryad}"
                if col not in P:
                    continue
                Q = P[(P["date"].dt.year >= god[0]) & (P["date"].dt.year <= god[1])]
                m = metr.m17(Q, col, god)
                cel = CELI[("full", h)] if srez != "2026_yan_fev" else np.nan
                rows.append(dict(h=h, pul=pul, srez=srez, ryad=ryad, m17=m, n_strok=int(len(Q)), cel=cel, ot_celi_pct=100 * (m / cel - 1)))
    d = pd.DataFrame(rows)
    pol = d[(d["pul"] == "polnyj")].set_index("ryad")["m17"]
    d["ot_polnogo_pct"] = [100 * (r.m17 / pol[r.ryad] - 1) if (r.pul == "urezannyj" and r.srez == "2017_2025" and r.ryad in pol.index) else np.nan for r in d.itertuples()]
    return d.to_dict("records")


def sostav_2026(R26) -> pd.DataFrame:
    return pd.DataFrame([dict(h=h, n_ryadov=len(R26[h]["cols"]), ryady=" ".join(c[2:] for c in R26[h]["cols"])) for h in GOR])


def popytki(rez_df, myag, pot, per26) -> pd.DataFrame:
    """Попытки листа: варианты REZ (кроме A2 — она в круге 1), справочные (своя пометка), урезанный пул на full и срезы 2026 года (не full и не T2019 — в открытиях не считаются)."""
    r = rez_df[rez_df["pravilo"] != "A2"]
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=POMETKA))
    m = myag[myag["pravilo"] != "G3_strogoe"]
    b = pd.DataFrame(dict(pravilo=m["pravilo"].to_numpy(), gorizont=m["h"].to_numpy(), period=m["period"].to_numpy(), m17=m["m17"].to_numpy(), pometka=SPRAV + "; мягкое правило"))
    c = pd.DataFrame(dict(pravilo="potolok_" + pot["potolok"].to_numpy(), gorizont=pot["h"].to_numpy(), period="T2019", m17=pot["m17"].to_numpy(), pometka=SPRAV + "; потолок"))
    q = per26[(per26["pul"] == "urezannyj") & per26["ryad"].isin(["G3", "G4"])]
    d = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(),
                          pometka=SPRAV + "; урезанный пул 2026"))
    p = pd.concat([a, b, c, d], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 4)
    p.insert(2, "kartochka", "K07")
    return p


def otkrytiya(pop: pd.DataFrame, reg_dir) -> pd.DataFrame:
    """Нарастающий счёт открытий листа с итога круга 1 (как лист Г круга 3): пара «правило × срез» — full и T2019, число — пара × горизонт; прочие срезы не считаются."""
    k1pop, k1otk = pd.read_csv(reg_dir / "POPYTKI.csv"), pd.read_csv(reg_dir / "OTKRYTIYA.csv")
    k1 = k1pop[(k1pop["krug"] == 1) & k1pop["period"].isin(["full", "T2019"])]
    seen, last = set(zip(k1["pravilo"], k1["period"])), k1otk[k1otk["krug"] == 1].iloc[-1]
    n = {"full": int(last["nakop_pary_full"]), "T2019": int(last["nakop_pary_T2019"])}
    ch = {"full": int(last["nakop_chisla_full"]), "T2019": int(last["nakop_chisla_T2019"])}
    rows = []
    for r in pop[pop["period"].isin(["full", "T2019"])].sort_values(["period", "gorizont"], kind="stable").itertuples():
        if (r.pravilo, r.period) not in seen:
            seen.add((r.pravilo, r.period))
            n[r.period] += 1
        ch[r.period] += 1
        vid = "основное" if r.pravilo == "G4" and r.pometka == POMETKA else ("справочно" if r.pometka.startswith("справочно") else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=4, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def tablicy_vse(R: dict, komp: dict, reg_dir) -> dict:
    """Все таблицы круга 4 по результатам задач `krug4_g4.zadacha`."""
    Pf, Pt, P26 = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019", "y2026"))
    rows = {k: [] for k in ("rez", "znach", "sloi", "k2", "per26")}
    for h in GOR:
        rows["rez"] += rez(h, Pf[h], Pt[h], komp[h])
        rows["znach"] += znach(h, Pf[h], Pt[h])
        rows["sloi"] += sloi(h, Pf[h], Pt[h], komp[h])
        if h > 1:
            rows["k2"] += kontrol_k2(h, Pf[h], Pt[h])
        rows["per26"] += period_2026(Pf[h], P26[h], h)
    myag = pd.DataFrame(myagkoe({"full": R["myagkoe_full"], "T2019": R["myagkoe_T2019"]}, Pf[22], Pt[22]))
    rez_df, per26 = pd.DataFrame(rows["rez"]), pd.DataFrame(rows["per26"])
    pot = R["T2019"]["potolki"]
    pop = popytki(rez_df, myag, pot, per26)
    tab = {"REZ": rez_df, "ZNACH": pd.DataFrame(Z.s_holm(rows["znach"])), "SLOI": pd.DataFrame(rows["sloi"]),
           "STRESS": pd.concat([stress(h, Pf[h], R["full"][h]["mesyacy"]) for h in (1, 5, 22)], ignore_index=True), "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR]),
           "KONTROL_K2": pd.DataFrame(rows["k2"]), "MYAGKOE_H22": myag, "POTOLKI_T2019": pot, "PERIOD_2026": per26, "SOSTAV_2026": sostav_2026(R["y2026"]),
           "POPYTKI_k4": pop, "OTKRYTIYA_k4": otkrytiya(pop, reg_dir)}
    return {k: v.reset_index(drop=True) for k, v in tab.items()}


def ryady(R: dict) -> dict:
    """Ряды Г4: full (все строки), T2019 (год 2019), Y2026 (строки 2026 года урезанного пула) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for per, src, god in (("full", "full", None), ("T2019", "T2019", 2019), ("Y2026", "y2026", 2026)):
        for h in GOR:
            P = R[src][h]["P"]
            P = P if god is None else P[P["date"].dt.year == god]
            d = P[["ticker", "date", "tp"]].assign(f=P["f_G4"].to_numpy(), rv=P["rv"].to_numpy())
            d["loss"] = metr.qlike(d["f"], d["rv"])
            out[f"G4_{per}_h{h}"] = d.reset_index(drop=True)
    return out


def shest_chisel(out_t) -> str:
    """Шесть чисел Г4 (цель / факт / отклонение / Г3 / лучшая компонента / статус) и без 2022 — из записанного `REZ.csv`."""
    r = pd.read_csv(out_t / "REZ.csv")
    g = r[r["pravilo"] == "G4"]
    s = ["Число        Цель   Факт     Откл.   К Г3     К лучш.  Статус"]
    for per in ("full", "T2019", "full_bez2022"):
        for h in (1, 5, 22):
            x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
            cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
            st = ("взята" if x["m17"] <= x["cel"] else "не взята") if x["cel"] == x["cel"] else "цели нет"
            s.append(f"h{h:<2} {per:<7} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {x['ot_g3_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {st}")
    return "\n".join(s)
