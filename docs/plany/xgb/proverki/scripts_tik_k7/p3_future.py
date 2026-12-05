"""Пункт 3: «будущее не влияет» по всему пути обеих ступеней, своим кодом.
Шум (логнормальный в rv, rsv_*, volume; нормальный с большим масштабом в прочих признаках; poison_fn) в данных с даты S подставляется в панель ДО расчёта компонентов, сдвигов и целей;
затем весь путь (опора: пол, границы, МНК; деревья; s²-обуч, s²-вал; ŷ) пересчитывается моим кодом.
 T12_20v100 (h5, якоря 2020 и 2022; 17 бумаг, пул): (a) шум на ВСЕХ бумагах со 2-го торгового дня Y — ŷ первого дня Y (у всех 17), s²-обуч, s²-вал — те же побитно; ŷ последующих дней — меняются;
   (b) шум только на ЧУЖИХ бумагах (все кроме SBER) с 1 января Y, в том числе в первый день — ŷ SBER первого дня, s², все прежние дни — те же (строки чужих бумаг из будущего не входят в пул);
   (c) контроль: шум на чужих бумагах с 1 ноября Y−1 (строки внутри обучающей области: t⁺ < 1.01.Y) — модель меняется (ŷ SBER первого дня другой).
 T19u25 (h22, якоря 2020 и 2022; SBER, LSRG): (a) и (c) для своей бумаги (деревья источника своей бумаги, 25 % усадки).
Деревья и признаки: список признаков и n берутся из json ячейки (их отбор по total_gain моделей T6_5a якоря Y−1 и выбор n по кривым якорей ≤ Y проверены на шуме в VERIFY_TIK_T18 п. 7 и — для n — в п. 4 этого файла по составу окон).
-> VK7_FUTURE.csv. Запуск: python3 -W ignore p3_future.py"""
from libk7 import *

grid = setka()
p = grid[32]
base_df = panel(cols=OWN23)
rows = []


def with_noise(since, only_not=None):
    """Панель с шумом с даты since на всех бумагах (only_not — кроме этой бумаги)."""
    f = poison_fn(since)

    def tr(a):
        keep = a.copy() if only_not else None
        a2 = f(a)
        if only_not:
            m = (keep["ticker"] == only_not).to_numpy()
            a2.loc[m] = keep.loc[m]
        return a2
    return panel(cols=OWN23, transform=tr)


def second_day(Y):
    ds = np.sort(base_df.loc[base_df["date"] >= j1(Y), "date"].unique())
    return pd.Timestamp(ds[1])


def first_te(res_t):
    d, te = res_t["d"], res_t["te"]
    return d.loc[te].reset_index(drop=True)


def diff(a, b, ticker, label, case, h, Y, stage):
    """Сравнение двух результатов бумаги: первый прогнозный день и все дни; s²."""
    ya, yb = a["yhat"], b["yhat"]
    da, db = first_te(a)["date"], first_te(b)["date"]
    rows.append(dict(stage=stage, h=h, Y=Y, case=case, ticker=ticker, first_day=str(da.iloc[0])[:10], d_first=float(abs(ya[0] - yb[0])), d_s2_tr=abs(a["s2_tr"] - b["s2_tr"]),
                     d_s2_val=abs(a["s2_val"] - b["s2_val"]), frac_later_changed=float((np.abs(ya[1:] - yb[1:]) > 0).mean()), n_te=len(ya),
                     same_dates=bool((da.to_numpy() == db.to_numpy()).all()) if len(da) == len(db) else False))


for Y in (2020, 2022):
    h = 5
    cols, n = read_cols("T12_20v100", h, Y), int(json.loads((CELLS / "T12_20v100" / f"AFLT_h{h}_{Y}.json").read_text())["n_estimators"])
    ref = refit_pool(base_df, h, Y, cols, n, p)
    for t in TK:  # sanity: мой пересчёт = ячейка
        q, js = stored("T12_20v100", t, h, Y)
        assert np.abs(ref[t]["yhat"] - q["yhat"].to_numpy(float)).max() < 1e-5
    s2 = second_day(Y)
    for case, dfx in (("a_vse_bumagi_s_2go_dnya", with_noise(s2)), ("b_chuzhie_s_1_yanv", with_noise(j1(Y), only_not="SBER")), ("c_kontrol_chuzhie_s_1_noyab", with_noise(pd.Timestamp(year=Y - 1, month=11, day=1), only_not="SBER"))):
        res = refit_pool(dfx, h, Y, cols, n, p)
        for t in (TK if case.startswith("a") else ["SBER"]):
            diff(ref[t], res[t], t, "", case, h, Y, "T12_20v100")
        print("T12_20v100", h, Y, case, "готово", flush=True)

for Y in (2020, 2022):
    h = 22
    for t in ("SBER", "LSRG"):
        js = json.loads((CELLS / "T12_18gp12" / f"{t}_h{h}_{Y}.json").read_text())
        cols, n, pt = js["cols"], int(js["n_estimators"]), grid[js["point"]]
        ref = refit_shrunk(base_df, t, h, Y, cols, n, pt)
        q, _ = stored("T19u25", t, h, Y)
        assert np.abs(ref["yhat"] - q["yhat"].to_numpy(float)).max() < 1e-5
        s2 = second_day(Y)
        for case, dfx in (("a_vse_s_2go_dnya", with_noise(s2)), ("c_kontrol_s_1_noyab", with_noise(pd.Timestamp(year=Y - 1, month=11, day=1)))):
            diff(ref, refit_shrunk(dfx, t, h, Y, cols, n, pt), t, "", case, h, Y, "T19u25")
        print("T19u25", t, h, Y, "готово", flush=True)

V = pd.DataFrame(rows)
V.to_csv(OUT / "VK7_FUTURE.csv", index=False)
pd.set_option("display.width", 250)
print(V.groupby(["stage", "h", "Y", "case"]).agg(n=("ticker", "count"), max_d_first=("d_first", "max"), max_s2_tr=("d_s2_tr", "max"), max_s2_val=("d_s2_val", "max"),
                                                 min_frac_later=("frac_later_changed", "min")).to_string())
