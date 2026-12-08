"""X032-П п. 3: ряды ryady_x032/ своим кодом.
(1) файлы версии XGB_BAZA_* = ryady_x026/XGB_X026_* побайтно (sha256 пара за парой, оба формата); SHA256SUMS.txt = фактические sha256 всех файлов каталога;
(2) опора без деревьев: f ряда = мой прогноз из ячеек T28lxc62g_0 в форме версии горизонта (f_dev на h22 - T2v); потери - мои из (f, rv); М17 по потерям (чтение А и Б, 2019) =
    VKLAD.csv и моему счёту; 39492 строки на горизонт; ключи (ticker, date, tp) и rv = ряды K14 (HAR-J); схема столбцов; csv = parquet.
Запуск: cd <копия>; OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/x032/x32_p3_ryady.py"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

D32 = L.ROOT + "/data/regen/gl3v/XGBTIK/ryady_x032"
D26 = L.ROOT + "/data/regen/gl3v/XGBTIK/ryady_x026"
FORM = {1: "T2v", 5: "T2a", 22: "T2a"}
bad = 0


def chk(ok, msg):
    global bad
    if not ok:
        bad += 1
    print(("ok   " if ok else "РАСХОЖДЕНИЕ ") + msg)


def main() -> int:
    # (1) версия побайтно
    n_eq = 0
    for f in sorted(glob.glob(D32 + "/XGB_BAZA_*")):
        src = D26 + "/" + os.path.basename(f).replace("XGB_BAZA_", "XGB_X026_")
        eq = os.path.exists(src) and L.sha(f) == L.sha(src)
        n_eq += eq
        if not eq:
            chk(False, f"версия {os.path.basename(f)} != {os.path.basename(src)}")
    chk(n_eq == 24 == len(glob.glob(D32 + "/XGB_BAZA_*")), f"версия: {n_eq} из 24 файлов побайтно = ryady_x026")
    # SHA256SUMS
    sums = {}
    for ln in open(D32 + "/SHA256SUMS.txt", encoding="utf-8"):
        if " — " in ln:
            n, s = ln.strip().split(" — ")
            sums[n] = s
    files = sorted(os.path.basename(f) for f in glob.glob(D32 + "/*") if not f.endswith("SHA256SUMS.txt"))
    chk(sorted(sums) == files and len(files) == 48, f"SHA256SUMS: {len(sums)} записей, файлов {len(files)}")
    wrong = [n for n in files if sums.get(n) != L.sha(D32 + "/" + n)]
    chk(not wrong, f"SHA256SUMS = фактические sha256: несовпавших {len(wrong)} {wrong[:3]}")
    vk = {(r["tip"], int(r["h"]), r["ryad"], r["okno"]): float(r["m17"]) for r in L.read_semi(L.TIK + "/itog_x026/VKLAD.csv")}
    vk_op = [k for k in vk if "опор" in k[2]]
    print("ключи VKLAD с «опор»:", sorted(set((k[0], k[2]) for k in vk_op)))
    for h in L.HS:
        k14 = L.k14_rows(h)
        a = pd.read_parquet(f"{D32}/OPORA_LOGHAR_h{h}.parquet")
        c = pd.read_csv(f"{D32}/OPORA_LOGHAR_h{h}.csv")
        cols = ["ticker", "date", "tp", "f", "rv", "step", "repl"] + (["f_dev"] if h == 22 else [])
        chk(list(a.columns) == cols, f"h{h}: столбцы ряда {list(a.columns)}")
        chk(len(a) == 39492 == len(k14), f"h{h}: строк {len(a)}, K14 {len(k14)}")
        a["date"], a["tp"] = pd.to_datetime(a["date"]), pd.to_datetime(a["tp"])
        chk((a["ticker"].to_numpy() == k14["ticker"].to_numpy()).all() and (a["date"].to_numpy() == k14["date"].to_numpy()).all() and (a["tp"].to_numpy() == k14["tp"].to_numpy()).all(),
            f"h{h}: ключи (ticker, date, tp) = K14, 0 расхождений")
        rel = np.abs(a["rv"].to_numpy() - k14["rv"].to_numpy()) / np.abs(k14["rv"].to_numpy()).clip(1e-300)
        chk(float(np.nanmax(rel)) <= 1e-12 and (a["rv"].isna() == k14["rv"].isna()).all(), f"h{h}: rv = K14, макс. отн. расхождение {np.nanmax(rel):.2e}")
        chk(np.allclose(c["f"], a["f"], rtol=1e-12), f"h{h}: csv = parquet по f")
        # мой прогноз опоры из ячеек
        cells = L.fill_targets(L.read_cells("T28lxc62g_0", h), h)
        mine = cells[["ticker", "date"]].copy()
        mine["f_my"] = L.forecast(cells, "T28lxc62g_0", h, FORM[h])
        if h == 22:
            mine["fdev_my"] = L.forecast(cells, "T28lxc62g_0", h, "T2v")
        m = a.merge(mine, on=["ticker", "date"], how="left")
        chk(m["f_my"].notna().all(), f"h{h}: все строки ряда найдены в моих ячейках опоры ({int(m['f_my'].isna().sum())} не найдено)")
        rr = np.abs(m["f"] - m["f_my"]) / m["f_my"]
        chk(float(rr.max()) <= 1e-9, f"h{h}: f ряда = мой прогноз опоры (форма {FORM[h]}), макс. отн. расхождение {rr.max():.2e}")
        if h == 22:
            rr2 = np.abs(m["f_dev"] - m["fdev_my"]) / m["fdev_my"]
            chk(float(rr2.max()) <= 1e-9, f"h22: f_dev = мой прогноз T2v, макс. отн. {rr2.max():.2e}")
        # repl = дата-выходной
        chk(bool((a["repl"].astype(bool) == (a["date"].dt.weekday >= 5)).all()) and int(a["repl"].sum()) == 1201, f"h{h}: repl = дата-выходной, строк {int(a['repl'].sum())}")
        # потери и М17
        for win, fn in (("full", "POTERI_full"), ("T2019", "POTERI_T2019")):
            p = pd.read_parquet(f"{D32}/OPORA_LOGHAR_{fn}_h{h}.parquet")
            exp_cols = ["ticker", "date", "tp", "f", "rv", "step", "repl", "loss", "god", "v_m17", "tp_le_2025"]
            chk(list(p.columns) == exp_cols + (["rol"] if win == "T2019" else []), f"h{h} {win}: столбцы потерь {list(p.columns)} (у T2019 ещё rol, как у ряда версии)")
            p["date"] = pd.to_datetime(p["date"])
            pos = (p["rv"] > 0).to_numpy()
            r = p["rv"].to_numpy(float)[pos] / p["f"].to_numpy(float)[pos]
            my_loss = r - np.log(r) - 1
            ok_l = np.allclose(my_loss, p["loss"].to_numpy(float)[pos], rtol=1e-9, atol=1e-12) and p["loss"][~pos].isna().all()
            chk(ok_l, f"h{h} {win}: loss = r - ln r - 1 по (f, rv) на строках rv > 0; на rv <= 0 ({int((~pos).sum())} строк) loss пуст; строк {len(p)}")
            chk((p["god"].to_numpy() == p["date"].dt.year.to_numpy()).all(), f"h{h} {win}: god = год даты прогноза")
            vm = p["v_m17"].astype(bool)
            tp_ok = (pd.to_datetime(p["tp"]) <= pd.Timestamp("2025-12-31")).to_numpy()
            chk((p["tp_le_2025"].astype(bool).to_numpy() == tp_ok).all(), f"h{h} {win}: tp_le_2025 = цель не позже 31.12.2025")
            chk((vm.to_numpy() == (p["rv"].to_numpy() > 0)).all(), f"h{h} {win}: v_m17 = (rv > 0)")
            if win == "full":
                A = p[vm].groupby("ticker")["loss"].mean().mean()
                B = p[vm & p["tp_le_2025"].astype(bool)].groupby("ticker")["loss"].mean().mean()
                print(f"     h{h} М17 по потерям: А {A:.6f}  Б {B:.6f}")
                mine_w = L.windows(cells, mine["f_my"].to_numpy())
                chk(round(A, 6) == round(mine_w["full"], 6) and round(B, 6) == round(mine_w["fullB"], 6), f"h{h}: М17 А/Б по потерям = мой счёт из ячеек ({mine_w['full']:.6f} / {mine_w['fullB']:.6f})")
                vA = vk.get(("uroven", h, "опора", "full"))
                chk(vA is not None and round(A, 6) == round(vA, 6), f"h{h}: М17 А = VKLAD.csv ({vA})")
            else:
                T = p[vm].groupby("ticker")["loss"].mean().mean()
                vT = vk.get(("uroven", h, "опора", "2019"))
                print(f"     h{h} М17 2019 по потерям: {T:.6f}; строк в файле 2019: {len(p)}; даты {p['date'].min().date()}..{p['date'].max().date()}")
                chk(vT is not None and round(T, 6) == round(vT, 6), f"h{h}: М17 2019 = VKLAD.csv ({vT})")
                chk(set(p["date"].dt.year) == {2019}, f"h{h}: файл T2019 содержит только 2019")
    print("расхождений:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
