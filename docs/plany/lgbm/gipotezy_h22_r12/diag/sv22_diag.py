"""Диагностика листа В19-SV22 (свежий взгляд на h22): одна команда, только dev (date ≤ 2021-11-30, t⁺ ≤ 2021-12-31), без обучения бустинга.

Запуск из корня копии: `python3 docs/plany/lgbm/gipotezy_h22_r12/diag/sv22_diag.py`. Пишет таблицы в каталог этого файла; последняя строка — `OK max_tplus=…`.
A — возраст модели (рычаг «частота переобучения»); B — цель «отношение к уровню»; C — лотерея и монотонность; D — h22 из h5 и уровня;
E — мир BAG: ансамбль против «только MON» под слоями (добавлено после просмотра C1, `PLAN_SV22.md`).
Все числа — «потолок / диагностика»: dev просмотрен многими листами; варианты заданы до счёта (`PLAN_SV22.md`).
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv22_lib as L  # noqa: E402
import sv22_e  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.dirname(os.path.abspath(__file__))
YEARS = (2017, 2018, 2019, 2020, 2021)


def w(name: str, T: pd.DataFrame) -> None:
    T.to_csv(os.path.join(OUT, name), index=False, float_format="%.6g")


def part_a(D, S, P) -> dict:
    """A1: Y1 (обучение до 31.12.(Y−1), возраст m−1 мес.) против F3 (до 31.12.(Y−2), возраст m+11) по кварталам года прогноза.
    A2: отставание моделей от «всегда свежего» PIT-линейного эталона (переоценка раз в месяц) по кварталам: растёт ли с возрастом модели.
    A3: потолок квартальной переоценки с тем же эмбарго — отставание кварталов 2–4 приведено к отставанию Q1 того же года; 2020 год
    не масштабируется (Q1 2020 — квартал шока, где эталон проваливается: артефакт эталона), строка «с 2020» — справочно."""
    q = D["date"].dt.quarter.to_numpy()
    yr = D["date"].dt.year.to_numpy()
    rows = []
    for Y in YEARS:
        for k in (1, 2, 3, 4):
            m = (yr == Y) & (q == k)
            if m.sum() == 0:
                continue
            a, b = L.m17(D, S["F3"], m), L.m17(D, S["Y1"], m)
            rows.append({"год": Y, "квартал": k, "строк": int(m.sum()), "M17_F3": a, "M17_Y1": b, "эффект_Y1_к_F3_%": L.eff(a, b)})
    A1 = pd.DataFrame(rows)
    w("A1_Y1_protiv_F3_kvartaly.csv", A1)
    lin = L.to_frame(D, P, L.pit_lin(P, "ly", ["l_rv_d", "l_rv_w", "l_rv_m", "l_rv_q", "lg504"]))
    S["LIN"] = lin
    rows = []
    for nm in ("ENSK", "BAG", "F3", "MON"):
        for Y in YEARS:
            for k in (1, 2, 3, 4):
                m = (yr == Y) & (q == k)
                if m.sum() == 0:
                    continue
                rows.append({"ряд": nm, "год": Y, "квартал": k, "ln_M17_ряд_к_LIN": np.log(L.m17(D, S[nm], m) / L.m17(D, lin, m))})
    A2 = pd.DataFrame(rows)
    piv = A2.groupby(["ряд", "квартал"])["ln_M17_ряд_к_LIN"].agg(["mean", "median"]).reset_index()
    piv2 = A2[A2["год"] != 2020].groupby(["ряд", "квартал"])["ln_M17_ряд_к_LIN"].mean().rename("mean_без_2020").reset_index()
    piv = piv.merge(piv2, on=["ряд", "квартал"])
    w("A2_otstavanie_ot_svezhego.csv", A2)
    w("A2b_po_kvartalam.csv", piv)
    rows = []
    for nm in ("ENSK", "BAG", "F3"):
        base = L.m17(D, S[nm])
        res = {}
        for tag, skip2020 in (("", True), ("_с_2020", False)):
            alt, sym = [], []
            for Y in YEARS:
                r1 = A2[(A2["ряд"] == nm) & (A2["год"] == Y) & (A2["квартал"] == 1)]["ln_M17_ряд_к_LIN"].iloc[0]
                for k in (1, 2, 3, 4):
                    m = (yr == Y) & (q == k)
                    if m.sum() == 0:
                        continue
                    rk = A2[(A2["ряд"] == nm) & (A2["год"] == Y) & (A2["квартал"] == k)]["ln_M17_ряд_к_LIN"].iloc[0]
                    d = 0.0 if (skip2020 and Y == 2020) else r1 - rk
                    qr, tk = L.ql(D["rv"].to_numpy()[m], S[nm][m]), D["ticker"].to_numpy()[m]
                    alt.append(pd.DataFrame({"ticker": tk, "q": qr * np.exp(min(0.0, d))}))
                    sym.append(pd.DataFrame({"ticker": tk, "q": qr * np.exp(d)}))
            mc = float(pd.concat(alt).groupby("ticker")["q"].mean().mean())
            ms = float(pd.concat(sym).groupby("ticker")["q"].mean().mean())
            res.update({f"оракул{tag}_%": L.eff(base, mc), f"симметрично{tag}_%": L.eff(base, ms)})
        rows.append({"ряд": nm, "M17": base, **res})
    A3 = pd.DataFrame(rows)
    w("A3_potolok_kvartalnoy.csv", A3)
    calm = A1[A1["год"].isin([2017, 2018, 2019])].groupby("квартал")["эффект_Y1_к_F3_%"].mean()
    return {"A1_calm": calm.to_dict(), "A2b": piv, "A3": A3}


def part_b(D, S, P, X, cols) -> dict:
    """B1: дисперсия цели до и после вычитания уровня; B2: доля строк теста вне диапазона обучения (уровень против стационарной формы);
    B3: линейный PIT-аналог «цель − уровень» против абсолютной цели."""
    tst = (P["date"] >= "2017-01-01").to_numpy() & np.isfinite(P["lg504"].to_numpy())
    Q = P.loc[tst].copy()
    Q["yr"] = Q["date"].dt.year
    rows = []
    for nm, v in (("ln RV(t+22)", Q["ly"]), ("ln RV(t+22) − ln g504", Q["ly"] - Q["lg504"]), ("ln RV(t+22) − ln rv_m", Q["ly"] - Q["l_rv_m"])):
        v = v.to_numpy(float)
        g = pd.Series(v).groupby([Q["ticker"].to_numpy(), Q["yr"].to_numpy()]).transform("mean").to_numpy()
        gy = pd.Series(v).groupby(Q["yr"].to_numpy()).transform("mean").to_numpy()
        gd = pd.Series(v).groupby(Q["date"].to_numpy()).transform("mean").to_numpy()
        rows.append({"цель": nm, "дисперсия": v.var(), "доля_бумага×год_%": 100 * g.var() / v.var(), "доля_год_%": 100 * gy.var() / v.var(),
                     "доля_дата_(рынок)_%": 100 * gd.var() / v.var(), "sd_средних_по_годам": pd.Series(v).groupby(Q["yr"].to_numpy()).mean().std()})
    B1 = pd.DataFrame(rows)
    w("B1_dispersiya_celi.csv", B1)
    K = pd.read_csv(L.guard_path(os.path.join(L.ROOT, "docs/plany/lgbm/gipotezy_h22_r11/KLASSIFIKACIYA.csv")))
    base_lv = K.loc[(K["класс"] == "уровень") & K["H22-61"].astype(str).str.contains("__d5"), "признак"].tolist()
    stac = K.loc[K["класс"] == "стационарный", "признак"].tolist()
    if len(base_lv) != 27 or len(stac) != 140:
        raise SystemExit(f"отказ: классификация не совпала с V18 (уровней {len(base_lv)}, стационарных {len(stac)})")
    ci = {c: i for i, c in enumerate(cols)}
    tick = P["ticker"].to_numpy()
    order = np.lexsort((P["date"].to_numpy(), tick))
    d22 = {}
    for c in base_lv:
        x = X[:, ci[c]].astype(float)
        xl = np.log(x) if (x > 0).all() else x
        d22[c] = pd.Series(xl[order], index=order).groupby(tick[order]).diff(22).reindex(range(len(P))).to_numpy(float)
    own_lv = np.log(P["rv_m"].to_numpy(float) + L.EPS)
    own_rel = own_lv - P["lg504"].to_numpy(float)
    rows = []
    for Y in YEARS:
        tr = (P["tp"] <= pd.Timestamp(f"{Y - 2}-12-31")).to_numpy()
        te = (P["date"].dt.year == Y).to_numpy()

        def frac(v):
            a, b = np.nanmin(v[tr]), np.nanmax(v[tr])
            x = v[te]
            x = x[np.isfinite(x)]
            return 100.0 * np.mean((x < a) | (x > b)) if len(x) else np.nan

        rows.append({"год": Y, "уровни_27_вне_диапазона_%": np.mean([frac(X[:, ci[c]]) for c in base_lv]),
                     "уровни_27_приращение22_вне_%": np.nanmean([frac(d22[c]) for c in base_lv]),
                     "стационарные_140_вне_%": np.mean([frac(X[:, ci[c]]) for c in stac]), "close_MOEXTL_вне_%": frac(X[:, ci["close_MOEXTL"]]),
                     "свой_ln_rv_m_вне_%": frac(own_lv), "свой_ln_rv_m−ln_g504_вне_%": frac(own_rel)})
    B2 = pd.DataFrame(rows)
    w("B2_vne_diapazona.csv", B2)
    P2 = P.copy()
    for c in ("l_rv_d", "l_rv_w", "l_rv_m", "l_rv_q"):
        P2["r_" + c] = P2[c] - P2["lg504"]
    P2["r_y"] = P2["ly"] - P2["lg504"]
    f_abs = L.to_frame(D, P2, L.pit_lin(P2, "ly", ["l_rv_d", "l_rv_w", "l_rv_m", "l_rv_q", "lg504"]))
    f_rel = L.to_frame(D, P2, L.pit_lin(P2, "r_y", ["r_l_rv_d", "r_l_rv_w", "r_l_rv_m", "r_l_rv_q"], offset="lg504"))
    yr = D["date"].dt.year.to_numpy()
    rows = []
    for nm, f in (("линейная абсолютная (5 входов)", f_abs), ("линейная «цель − ln g504» (4 входа)", f_rel)):
        rows.append({"ряд": nm, "M17": L.m17(D, f), "к_абсолютной_%": L.eff(L.m17(D, f_abs), L.m17(D, f)),
                     **{f"к_абс_{Y}_%": L.eff(L.m17(D, f_abs, yr == Y), L.m17(D, f, yr == Y)) for Y in YEARS}})
    B3 = pd.DataFrame(rows)
    w("B3_lin_otnoshenie.csv", B3)
    return {"B1": B1, "B2": B2, "B3": B3}


def part_c(D, S, P, X, cols) -> dict:
    """C1: размах М17 одиночных реализаций F3 и MON (16 возмущённых наборов листа BAG, сырые ряды до слоёв); выигрыш усреднения.
    C2: устойчивость знака связи признак — цель по годам t⁺ 2015–2021 (Спирмен, пул бумаг), группы признаков."""
    from models_v2.gl3v.lgbm_irao import probe as PR
    test = {Y: PR.split(P, Y)[2] for Y in YEARS}
    fr = pd.concat([P.loc[t, ["date", "ticker"]].assign(y=P.loc[t, "y"].to_numpy()) for t in test.values()], ignore_index=True)
    pos = pd.MultiIndex.from_frame(fr[["date", "ticker"]]).get_indexer(pd.MultiIndex.from_frame(D[["date", "ticker"]]))
    if (pos < 0).any() or len(fr) != len(D) or not np.allclose(fr["y"].to_numpy()[pos], D["rv"].to_numpy(), rtol=1e-9):
        raise SystemExit("отказ: строки теста BAG не совпали с кадром dev")
    yr = D["date"].dt.year.to_numpy()
    rows, avg, lnF, lnF_b = [], {}, {}, {}
    for mem in ("F3", "MON"):
        lf_b = []
        for b in range(1, 17):
            lf = np.mean([np.concatenate([np.load(L.bag_files(mem, Y, s, b)) for Y in YEARS])[pos] for s in (42, 43, 44)], axis=0)
            lf_b.append(lf)
            rows.append({"член": mem, "b": b, "M17_dev": L.m17(D, np.exp(lf)), **{f"M17_{Y}": L.m17(D, np.exp(lf), yr == Y) for Y in YEARS}})
        Lb = np.array(lf_b)
        lnF[mem], lnF_b[mem] = Lb.mean(axis=0), Lb
        avg[mem] = {"M17_усреднённого": L.m17(D, np.exp(Lb.mean(axis=0))), "ср_дисперсия_lnF_по_b": float(Lb.var(axis=0).mean()),
                    "дисперсия_ошибки_ln(RV/F)": float(np.var(np.log(D["rv"].to_numpy()) - Lb.mean(axis=0))),
                    "M17_полного_набора": L.m17(D, S[mem])}
    C1 = pd.DataFrame(rows)
    sm = C1.groupby("член")[["M17_dev"] + [f"M17_{Y}" for Y in YEARS]].agg(["min", "median", "max", "std"])
    sm.columns = [f"{a}_{b}" for a, b in sm.columns]
    sm = sm.reset_index()
    for mem in ("F3", "MON"):
        for k, v in avg[mem].items():
            sm.loc[sm["член"] == mem, k] = v
        sm.loc[sm["член"] == mem, "среднее_одиночных"] = C1[C1["член"] == mem]["M17_dev"].mean()
        sm.loc[sm["член"] == mem, "ранг_полного_из_17"] = 1 + int((C1[C1["член"] == mem]["M17_dev"] < avg[mem]["M17_полного_набора"]).sum())
    sm["выигрыш_усреднения_%"] = 100 * (sm["среднее_одиночных"] - sm["M17_усреднённого"]) / sm["среднее_одиночных"]
    w("C1_loteria_odinochnye.csv", C1)
    w("C1b_loteria_svodka.csv", sm)
    K = pd.read_csv(os.path.join(L.ROOT, "docs/plany/lgbm/gipotezy_h22_r11/KLASSIFIKACIYA.csv"))
    cls = dict(zip(K["признак"], K["класс"]))
    ly, ty = P["ly"].to_numpy(), P["tp"].dt.year.to_numpy()
    rows = []
    for j, c in enumerate(cols):
        rr = {}
        for Y in range(2015, 2022):
            m = ty == Y
            x = pd.Series(X[m, j])
            rr[Y] = x.rank().corr(pd.Series(ly[m]).rank()) if x.nunique() > 5 else np.nan
        v = np.array([rr[Y] for Y in range(2015, 2022)])
        ok = np.isfinite(v)
        k = "собственный" if c not in cls else ("внешний: " + cls[c])
        vol = ("rv" in c.lower()) or ("vix" in c.lower()) or ("vol22" in c.lower())
        rows.append({"признак": c, "класс": k, "волатильностный": vol, **{f"rho_{Y}": rr[Y] for Y in range(2015, 2022)},
                     "лет_плюс": int((v[ok] > 0).sum()), "лет_минус": int((v[ok] < 0).sum()),
                     "мин_|rho|": float(np.nanmin(np.abs(v))) if ok.any() else np.nan, "размах_rho": float(np.nanmax(v) - np.nanmin(v)) if ok.any() else np.nan})
    C2 = pd.DataFrame(rows)
    C2["знак_устойчив"] = (C2["лет_плюс"] == 7) | (C2["лет_минус"] == 7)
    C2["устойчив_плюс_rho_ge_0_1"] = (C2["лет_плюс"] == 7) & (C2["мин_|rho|"] >= 0.1)
    w("C2_znaki_priznakov.csv", C2)
    grp = [("собственные", C2["класс"] == "собственный"), ("внешние стационарные", C2["класс"] == "внешний: стационарный"),
           ("внешние уровни", C2["класс"] == "внешний: уровень"),
           ("внешние волатильностные (rv/vix/vol22)", C2["волатильностный"] & C2["класс"].str.startswith("внешний"))]
    C2b = pd.DataFrame([{"группа": g, "признаков": int(m.sum()), "знак_устойчив_7_из_7": int(C2.loc[m, "знак_устойчив"].sum()),
                         "плюс_7_из_7_и_мин_rho_ge_0_1": int(C2.loc[m, "устойчив_плюс_rho_ge_0_1"].sum()),
                         "знак_меняется": int((~C2.loc[m, "знак_устойчив"]).sum()), "медиана_размаха_rho": float(C2.loc[m, "размах_rho"].median())} for g, m in grp])
    w("C2b_znaki_svodka.csv", C2b)
    return {"C1b": sm, "C2b": C2b, "lnF": lnF, "lnF_b": lnF_b}


def part_d(D, S, P) -> dict:
    """D1: h22 из прогноза h5 (UPR8.LG5.GF175 dev, 3 зерна) и долгого уровня — PIT-МНК раз в месяц; отдельно и как поправка ENS.K.
    Строки d ≥ 2018-01-01 (ряд h5 начинается 2017-01-03: раньше закрытых пар с h5 мало); ENS.K — на тех же строках."""
    Q = P.merge(D[["date", "ticker"]].assign(lh5=np.log(S["H5"]), lens=np.log(S["ENSK"])), on=["date", "ticker"], how="left")
    Q["r_y"], Q["r_h5"], Q["r_g"] = Q["ly"] - Q["lens"], Q["lh5"] - Q["lens"], Q["lg504"] - Q["lens"]
    f_rec = L.to_frame(D, Q, L.pit_lin(Q, "ly", ["lh5", "lg504"]), allow_nan=True)
    f_cor = L.to_frame(D, Q, L.pit_lin(Q, "r_y", ["r_h5", "r_g"], offset="lens"), allow_nan=True)
    yr = D["date"].dt.year.to_numpy()
    mk = (D["date"] >= "2018-01-01").to_numpy() & np.isfinite(f_rec) & np.isfinite(f_cor)
    base = L.m17(D, S["ENSK"], mk)
    rows = []
    for nm, f in (("h5 + уровень g504 (возврат к уровню), сама", f_rec), ("ENS.K + поправка (h5 − ENS.K, g504 − ENS.K)", f_cor),
                  ("справочно: PIT-линейная HAR (эталон A2)", S["LIN"]), ("справочно: h5 как есть", S["H5"])):
        rows.append({"ряд": nm, "строк": int(mk.sum()), "M17_2018_2021": L.m17(D, f, mk), "к_ENS.K_%": L.eff(base, L.m17(D, f, mk)),
                     "без_2020_к_ENS.K_%": L.eff(L.m17(D, S["ENSK"], mk & (yr != 2020)), L.m17(D, f, mk & (yr != 2020))),
                     "лет_лучше_из_4": int(sum(L.m17(D, f, mk & (yr == Y)) < L.m17(D, S["ENSK"], mk & (yr == Y)) for Y in YEARS[1:]))})
    D1 = pd.DataFrame(rows)
    w("D1_h5_uroven.csv", D1)
    return {"D1": D1}


def main() -> None:
    D = L.frame()
    m = L.m17(D, D["f"].to_numpy())
    print(f"ENS.K М17 dev: пересчёт {m:.6f} (известный 0.434424); строк {len(D)}; max date {D['date'].max().date()}; max t⁺ {D['tpan'].max().date()}")
    if abs(m - 0.434424) > 5e-7:
        raise SystemExit("отказ: база не воспроизведена")
    S = L.series(D)
    print(f"BAG {L.m17(D, S['BAG']):.6f} (известный 0.459742); F3 {L.m17(D, S['F3']):.6f} (0.526468); MON {L.m17(D, S['MON']):.6f} (0.456629); Y1 {L.m17(D, S['Y1']):.6f}")
    P, X, cols = L.panel()
    pd.set_option("display.width", 250)
    a = part_a(D, S, P)
    print("A1 Y1 к F3, 2017–2019, эффект по кварталам %:", {k: round(v, 2) for k, v in a["A1_calm"].items()})
    print(a["A2b"].to_string(index=False))
    print(a["A3"].to_string(index=False))
    b = part_b(D, S, P, X, cols)
    for k in ("B1", "B2", "B3"):
        print(b[k].to_string(index=False))
    c = part_c(D, S, P, X, cols)
    print(c["C1b"][["член", "M17_полного_набора", "ранг_полного_из_17", "M17_dev_min", "M17_dev_median", "M17_dev_max", "M17_dev_std", "M17_2020_min",
                    "M17_2020_max", "M17_2020_std", "M17_усреднённого", "выигрыш_усреднения_%", "ср_дисперсия_lnF_по_b"]].to_string(index=False))
    print(c["C2b"].to_string(index=False))
    d = part_d(D, S, P)
    print(d["D1"].to_string(index=False))
    e = sv22_e.part_e(D, c["lnF"], c["lnF_b"])
    w("E1_bag_tolko_MON.csv", e["E1"])
    w("E2_bag_odinochnye_MON.csv", e["E2"])
    print(e["E1"].to_string(index=False))
    print(e["E2"].describe().loc[["min", "50%", "max", "std"]].to_string())
    pd.DataFrame({"прочитано": L.READ}).to_csv(os.path.join(OUT, "READ_FILES_SV22.csv"), index=False)
    mx = max(P["tp"].max(), D["tpan"].max())
    if mx > L.CUT_T:
        raise SystemExit("отказ: t⁺ позже 2021-12-31")
    print(f"OK max_tplus={mx.date()}")


if __name__ == "__main__":
    main()
