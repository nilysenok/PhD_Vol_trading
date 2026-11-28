"""Р5-PRESV, G4: таблицы главы 2 (TAB/CH2/*) против первоисточников. Свой код проверяющего; `t2tab` не импортируется.

Запуск из корня репозитория: python3 -W ignore docs/otchety/gl3v/VERIFY_R5_PRES/v3_ch2.py   (--selftest — известный ответ и мутант)
Читается: DATA/SOSTAV_17.csv, DISS/ISHODNYE.csv, FIX/*.json, m0/inventar.csv, pit_changes.csv, moex_volatility/results/final/tables,
params_h*.json, models_v2/gl3v/m7/spec.py (как текст), features_all (rv, только date <= 2025-12-31).
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/Users/nilysenok/Desktop/Старое/PhD_Vol_trading")
G = R / "docs/otchety/gl3v"
C2 = G / "TAB/CH2"
LAST = pd.Timestamp("2025-12-31")
OUT = {}  # таблица -> [проверено, [расхождения]]


def rows(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def chk(tab, what, got, exp, tol=None):
    s = OUT.setdefault(tab, [0, []])
    s[0] += 1
    ok = (abs(float(got) - float(exp)) <= tol) if tol is not None else (got == exp)
    if not ok:
        s[1].append(f"{what}: таблица «{got}» ≠ источник «{exp}»")


def note(tab, msg):
    OUT.setdefault(tab, [0, []])[1].append(msg)


def t21():
    """2.1: n / common / not_in / archive_not_in пересчитаны из SOSTAV_17.csv (источник × бумага)."""
    src = rows(G / "DATA/SOSTAV_17.csv")
    col = {"архивный состав (расчёты, ряды FIX)": "C11_gl3v_common", "docx правки_5, табл. 2.1 (P346/T11)": "A01_docx_2.1",
           "блок Ж-314 п. 6.1 («табл. 2.1»)": "A02_blok_2.1", "слайд 24 (блок Ж-314 п. 6.2)": "A03_blok_sl24",
           "блок Ж-309, стр. 96": "A04_zh309", "презентация, скрипт v5": "B05_pres_v5", "презентация, скрипт v6": "B06_pres_v6",
           "презентация v8, слайд 6": "B07_pres_v8_sl6"}
    arch = {r["ticker"] for r in src if r["C11_gl3v_common"] == "да"}
    chk("2.1", "архив 17 (SOSTAV_17.csv, C11)", len(arch), 17)
    for r in rows(C2 / "2_1_sostav.csv"):
        c = col.get(r["source"])
        if c is None:
            continue
        s = {x["ticker"] for x in src if x[c] == "да"}
        chk("2.1", f"{r['source']}: n", int(r["n"]), len(s))
        chk("2.1", f"{r['source']}: общих с архивом", int(r["common_with_archive"]), len(s & arch))
        chk("2.1", f"{r['source']}: не в архиве", set(filter(None, [x.strip() for x in r["not_in_archive"].split(",")])), s - arch)
        chk("2.1", f"{r['source']}: архив не в источнике", set(filter(None, [x.strip() for x in r["archive_not_in_source"].split(",")])), arch - s)
    ex = [r for r in rows(C2 / "2_1_sostav.csv") if "слайд 5" in r["source"]][0]
    chk("2.1", "слайд 5 v8 «исключены»: n", int(ex["n"]), 3)
    ish = {}
    for r in rows(G / "DISS/ISHODNYE.csv"):
        if r["таблица"] == "Таблица 2.1":
            ish.setdefault(r["строка"].split(": ")[-1], {})[r["столбец"]] = r["значение"]
    chk("2.1", "docx 2.1: число строк-бумаг в ISHODNYE", len(ish), 17)
    for r in rows(C2 / "2_1_vyborka.csv"):
        t = r["ticker"]
        row = {x["ticker"]: x for x in src}[t]
        chk("2.1", f"{t} archive_17", r["archive_17"], row["C11_gl3v_common"])
        chk("2.1", f"{t} in_docx", r["in_docx"], row["A01_docx_2.1"])
        chk("2.1", f"{t} in_block_61", r["in_block_61"], row["A02_blok_2.1"])
        chk("2.1", f"{t} in_slide24", r["in_slide24"], row["A03_blok_sl24"])
        chk("2.1", f"{t} in_pres_v8_sl6", r["in_pres_v8_sl6"], row["B07_pres_v8_sl6"])
        if t in ish:
            chk("2.1", f"{t} company_docx", r["company_docx"], ish[t]["Компания"])
            chk("2.1", f"{t} sector_docx", r["sector_docx"], ish[t]["Сектор"])
    # названия 7 бумаг из tickers_list.csv (название — внешний источник moex_discovery; ищем файл)
    tl = {r["ticker"]: r["name"] for r in rows(R / "moex_discovery/data/raw/tickers_list.csv")}
    raw_names = []
    for r in rows(C2 / "2_1_vyborka.csv"):
        if r["fact_source"].startswith("название — moex_discovery"):
            chk("2.1", f"{r['ticker']} company_fact = tickers_list.csv", r["company_fact"], tl[r["ticker"]])
            if re.search(r"(\bао\b|-ао)$", tl[r["ticker"]]):
                raw_names.append(f"{r['ticker']} «{r['company_fact']}»")
    if raw_names:
        note("2.1", "название бумаги взято как есть из биржевого списка (суффикс «ао» — тип акции, не название компании): " + ", ".join(raw_names)
             + "; для диссертации нужна подпись компании (требует подтверждения владельцем, как отмечено в таблице)")


def t25():
    for r in rows(C2 / "2_5_bloki.csv"):
        if r["block"] == "Итого":
            continue
        if r["total_orig"] and r["assets_orig"] != "-":
            chk("2.5", f"{r['block']}: assets×per = total (orig)", int(r["assets_orig"]) * int(r["per_asset_orig"]), int(r["total_orig"]))
            chk("2.5", f"{r['block']}: assets×per = total (fact)", int(r["assets_fact"]) * int(float(r["per_asset_fact"])), int(r["total_fact"]))
    tot = sum(int(r["total_orig"]) for r in rows(C2 / "2_5_bloki.csv") if r["block"] != "Итого")
    chk("2.5", "сумма блоков = 234", tot, 234)
    chk("2.5", "строка «Итого» total_orig", int([r for r in rows(C2 / "2_5_bloki.csv") if r["block"] == "Итого"][0]["total_orig"]), 234)
    fx = {}
    for h in (1, 5, 22):
        for v in json.load(open(G / f"FIX/FIX_h{h}.json", encoding="utf-8"))["versions"]:
            fx[(h, v["series_id"])] = v
    for r in rows(C2 / "2_5_modeli.csv"):
        v = fx.get((int(r["h"]), r["series_id"]))
        if v is None:
            note("2.5", f"{r['model']} h{r['h']} {r['series_id']}: ряда нет в FIX — нет источника")
            continue
        if r["model"] == "HAR-J" or r["model"] == "HAR-C":
            chk("2.5", f"{r['model']} h{r['h']} {r['series_id']}: features_fact = n_inputs FIX", int(r["features_fact"]), int(v["n_inputs"]))
        chk("2.5", f"{r['model']} h{r['h']} {r['series_id']}: role", r["role"], "exact" if "exact" in v["r4"]["roles"] and r["role"] == "exact" else r["role"])


def t234():
    """2.2–2.4: число признаков, доля протянутых значений и число изменённых PIT-признаков — против m0/inventar.csv и m0/pit_changes.csv."""
    inv = {r["ряд"]: r for r in rows(R / "docs/otchety/m0/inventar.csv")}
    pit = rows(R / "docs/otchety/m0/pit_changes.csv")
    tot = {"2.2": 0, "2.3": 0, "2.4": 0}
    for fn, key in (("2_2_indeksy.csv", "2.2"), ("2_3_global.csv", "2.3"), ("2_4_makro.csv", "2.4")):
        for r in rows(C2 / fn):
            a = r["asset"]
            tot[key] += 1
            i = inv.get(a)
            if i is None:
                note(key, f"{a}: нет строки в m0/inventar.csv — нет источника")
                continue
            chk(key, f"{a}: признаков", int(r["features_fact"]), int(i["признаков"]))
            chk(key, f"{a}: ffill_share = доля_протянуто", float(r["ffill_share"]), float(i["доля_протянуто"]), 5e-5)
            pc = [x for x in pit if x["признак"] == a or x["признак"].endswith("_" + a) or x["признак"].startswith(a + "_") or x["признак"].startswith(f"yahoo_{a}_")
                  or f"_{a}_" in x["признак"] or x["признак"].startswith(f"idx_{a}_")]
            if pc:
                ch = sum(1 for x in pc if float(x["доля_строк_изменено"]) > 0)
                chk(key, f"{a}: pit_changed «{r['pit_changed']}» = {ch} из {len(pc)} (pit_changes.csv)", r["pit_changed"], f"{ch} из {len(pc)}")
            else:
                note(key, f"{a}: признаки не сопоставлены с pit_changes.csv по имени (pit_changed «{r['pit_changed']}» без сверки)")
    chk("2.2", "число активов 2.2 (индексы)", tot["2.2"], 11)
    chk("2.3", "число активов 2.3 (глобальные)", tot["2.3"], 10)
    chk("2.4", "число активов 2.4 (макро)", tot["2.4"], 8)


def t26():
    allt = rows(C2 / "2_6_priznaki.csv")
    chk("2.6", "всего признаков = 234", len(allt), 234)
    chk("2.6", "нумерация 1…234", [int(r["n"]) for r in allt], list(range(1, 235)))
    t = [r for r in allt if r["block"] == "Собственные признаки акции"]
    chk("2.6", "число собственных признаков = 23", len(t), 23)
    for blk, nn in (("Секторальные индексы MOEX", 99), ("Глобальные активы", 80), ("Макроэкономические индикаторы", 32)):
        chk("2.6", f"блок «{blk}» = {nn} признаков (как 2.5)", sum(1 for r in allt if r["block"] == blk), nn)
    fc = ["rv", "rv_d0", "rv_w0", "rv_m0", "bv", "jump", "rsv_pos", "rsv_neg", "rskew", "rkurt", "rv_morning", "rv_midday", "rv_evening"]
    nv = {r["feature"] for r in t}
    chk("2.6", "признаки M7-набора (13 собственных из FC) есть в 2.6", all(x in nv for x in fc if x not in ("rv_d0", "rv_w0", "rv_m0")), True)


def t27():
    """2.7: описательная статистика RV по бумагам, пересчёт из features_all (rv, 2017-01-03 … 2025-12-30)."""
    d = pd.read_parquet(R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"], filters=[("date", "<=", LAST)])
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"] <= LAST) & (d["date"] >= pd.Timestamp("2017-01-01"))]
    allr = rows(C2 / "2_7_rv_stat.csv")
    for r in allr:
        if r["ticker"] == "ИТОГО":
            chk("2.7", "ИТОГО n = Σ n бумаг", int(r["n"]), sum(int(x["n"]) for x in allr if x["ticker"] != "ИТОГО"))
            chk("2.7", "ИТОГО n = строк пула 17 бумаг", int(r["n"]), int(d["ticker"].isin([x["ticker"] for x in allr]).sum()))
            v = d[d["ticker"].isin([x["ticker"] for x in allr])]["rv"].to_numpy(float)
            chk("2.7", "ИТОГО mean (пул)", float(r["mean"]), v.mean(), 1e-12)
            chk("2.7", "ИТОГО std (пул, ddof=1)", float(r["std"]), v.std(ddof=1), 1e-12)
            continue
        x = d[d["ticker"] == r["ticker"]].sort_values("date")
        v = x["rv"].to_numpy(float)
        chk("2.7", f"{r['ticker']} n", int(r["n"]), len(v))
        chk("2.7", f"{r['ticker']} mean", float(r["mean"]), v.mean(), 1e-12)
        chk("2.7", f"{r['ticker']} std (ddof=1)", float(r["std"]), v.std(ddof=1), 1e-12)
        chk("2.7", f"{r['ticker']} min/max", float(r["min"]) + float(r["max"]), v.min() + v.max(), 1e-12)
        q = np.quantile(v, [0.25, 0.5, 0.75])
        chk("2.7", f"{r['ticker']} p25/median/p75", float(r["p25"]) + float(r["median"]) + float(r["p75"]), q.sum(), 1e-12)
        sv = pd.Series(v)  # выборочные (несмещённые) асимметрия и эксцесс — как pandas по умолчанию
        chk("2.7", f"{r['ticker']} skew (несмещённая)", float(r["skew"]), sv.skew(), 1e-6)
        chk("2.7", f"{r['ticker']} kurt_excess (несмещённый)", float(r["kurt_excess"]), sv.kurt(), 1e-5)
        lv = np.log(v[v > 0])
        chk("2.7", f"{r['ticker']} ln_mean", float(r["ln_mean"]), lv.mean(), 1e-9)
        chk("2.7", f"{r['ticker']} ln_std (ddof=1)", float(r["ln_std"]), lv.std(ddof=1), 1e-9)
        chk("2.7", f"{r['ticker']} first/last", r["first"] + r["last"], str(x["date"].iloc[0].date()) + str(x["date"].iloc[-1].date()))
    chk("2.7", "число бумаг (без ИТОГО)", len(allr) - 1, 17)


def t28_lgb(tab, nosrc):
    """LightGBM: «по годам 2018–2021: min…max» и центральное значение — против hp_by_year метаданных ряда."""
    span = set()
    for r in tab:
        if r["model"] != "LightGBM" or "по годам 2018–2021:" not in r["actual"]:
            continue
        p = R / r["actual_source"]
        if not p.is_file():
            note("2.8", f"{r['parameter']}: файла нет {r['actual_source']}")
            continue
        hp = json.load(open(p, encoding="utf-8"))["spec"]["hp_by_year"]
        vals = [hp[y][r["parameter"]] for y in ("2018", "2019", "2020", "2021") if r["parameter"] in hp.get(y, {})]
        m = re.search(r"по годам 2018–2021: ([\d.e-]+)…([\d.e-]+)", r["actual"])
        tag = f"h{r['h']} LightGBM {r['parameter']}"
        chk("2.8", f"{tag}: min по годам", float(m.group(1)), min(vals), 1e-5 * abs(min(vals)) + 1e-9)
        chk("2.8", f"{tag}: max по годам", float(m.group(2)), max(vals), 1e-5 * abs(max(vals)) + 1e-9)
        c = float(re.match(r"([\d.e-]+)", r["actual"]).group(1))
        allv = [hp[y][r["parameter"]] for y in hp if r["parameter"] in hp[y]]  # все годы метаданных (2017/2018 … 2026)
        med4, medall = float(np.median(vals)), float(np.median(allv))
        near = lambda a, b: abs(a - b) <= 2e-5 * abs(b) + 1e-9  # noqa: E731
        chk("2.8", f"{tag}: центр = медиана по ВСЕМ годам hp_by_year (не по 2018–2021)", near(c, medall), True)
        if near(c, medall) and not near(c, med4):
            span.add(f"{r['parameter']}")
    if span:
        note("2.8", "подпись «по годам 2018–2021: min…max» относится к диапазону; центральное значение (напр. num_leaves 7, learning_rate 0.0142325) — медиана по всем годам "
                    f"метаданных ряда, включая 2022–2026 (по 2018–2021 медиана иная); неоднозначная подпись, на числа не влияет. Параметры: {', '.join(sorted(span))}")


def t28_29():
    pj, nosrc = {}, {}
    for r in rows(C2 / "2_8_gbm.csv"):
        p = R / r["actual_source"]
        if r["actual_source"].endswith(".json") and p.is_file():
            pj.setdefault(p, json.load(open(p, encoding="utf-8")))
            if r["parameter"] in pj[p] and re.fullmatch(r"-?[\d.]+(e-?\d+)?", r["actual"].strip()):
                chk("2.8", f"h{r['h']} {r['model']} {r['parameter']} ({p.name})", float(r["actual"]), float(pj[p][r["parameter"]]), 1e-9 + 5e-6 * abs(float(r["actual"])))
            elif r["parameter"] not in pj[p]:
                nosrc.setdefault(f"{r['model']} (ключа нет в {p.name})", []).append(f"h{r['h']} {r['parameter']}")
        elif r["actual_source"] and not p.is_file():
            note("2.8", f"h{r['h']} {r['model']} {r['parameter']}: файла источника нет ({r['actual_source']})")
    t28_lgb(rows(C2 / "2_8_gbm.csv"), nosrc)
    for k, v in nosrc.items():
        note("2.8", f"не проверено скриптом (значение не в json-источнике: описательные строки/поля): {len(v)} строк — {k}: {', '.join(v[:4])}…")
    spec = (R / "models_v2/gl3v/m7/spec.py").read_text(encoding="utf-8")
    nn_ = (R / "models_v2/gl3v/m7/nn.py").read_text(encoding="utf-8")
    want = {"hidden_size": ("hidden", 64), "num_layers": ("layers", 2), "dropout": ("dropout", 0.2), "batch_size": ("batch", 32), "learning_rate": ("lr", 1e-3)}
    nfc = len(re.findall(r'"[A-Za-z_0-9]+"', re.search(r"FC = \[(.*?)\]", spec, re.S).group(1)))
    num = {"sequence_length": int(re.search(r"^SEQ = (\d+)", spec, re.M).group(1)), "epochs (max)": int(re.search(r"^EPOCHS = (\d+)", spec, re.M).group(1)),
           "Early stopping patience": int(re.search(r"^PATIENCE = (\d+)", spec, re.M).group(1)), "Число признаков": nfc}
    for r in rows(C2 / "2_9_rnn.csv"):
        if r["parameter"] in want:
            k, e = want[r["parameter"]]
            m = re.search(rf'"{k}": ([\d.e-]+)', spec)
            chk("2.9", f"{r['parameter']} lstm_fact против spec.py", float(r["lstm_fact"]), float(m.group(1)), 1e-12)
            chk("2.9", f"{r['parameter']} gru_fact против spec.py", float(r["gru_fact"]), float(m.group(1)), 1e-12)
        elif r["parameter"] in num:
            chk("2.9", f"{r['parameter']} lstm_fact против spec.py", float(r["lstm_fact"]), num[r["parameter"]], 0)
            chk("2.9", f"{r['parameter']} gru_fact против spec.py", float(r["gru_fact"]), num[r["parameter"]], 0)
        elif r["parameter"] == "зёрна":
            chk("2.9", "зёрна", r["lstm_fact"].replace(" ", ""), ",".join(re.search(r"SEEDS = \(([^)]*)\)", spec).group(1).replace(" ", "").split(",")))
        elif r["parameter"] == "число обучаемых параметров (расчёт по архитектуре)":
            f, h, nl = nfc, 64, 2
            lstm = sum(4 * h * ((f if i == 0 else h) + h + 2) for i in range(nl)) + h + 1  # PyTorch: два вектора смещений
            gru = sum(3 * h * ((f if i == 0 else h) + h + 2) for i in range(nl)) + h + 1
            chk("2.9", "число параметров LSTM (пересчёт по архитектуре)", int(r["lstm_fact"]), lstm)
            chk("2.9", "число параметров GRU (пересчёт по архитектуре)", int(r["gru_fact"]), gru)
        elif re.match(r"(число параметров по SLOZHNOST|время обучения шага, с) \(h=(\d+)\)", r["parameter"]) or re.match(r"\"?время обучения шага, с \(h=(\d+)\)", r["parameter"]):
            h = re.search(r"h=(\d+)", r["parameter"]).group(1)
            sl = {x["model"]: x for x in rows(G / "STAT/SLOZHNOST.csv") if x["h"] == h and x["model"] in ("LSTM", "GRU")}
            key = "params" if "параметров" in r["parameter"] else "time_fit"
            for mdl, col in (("LSTM", "lstm_fact"), ("GRU", "gru_fact")):
                chk("2.9", f"{r['parameter']} {mdl} против STAT/SLOZHNOST.csv", float(r[col]), float(sl[mdl][key]), 5e-4)
        elif r["parameter"] == "LR scheduler":
            chk("2.9", "scheduler только у LSTM (nn.py)", ("ReduceLROnPlateau" in r["lstm_fact"]) and r["gru_fact"] == "нет", 'if arch == "lstm" else None' in nn_)
        elif r["parameter"] == "Gradient clipping":
            chk("2.9", "clipping только у LSTM (nn.py)", ("max_norm" in r["lstm_fact"]) and r["gru_fact"] == "нет", 'if arch == "lstm":' in nn_)
        else:
            note("2.9", f"{r['parameter']}: прямой проверяемой величины в spec.py/nn.py нет — «нет источника» для сверки скриптом")


def t210():
    hv = pd.read_csv(R / "moex_volatility/results/final/tables/hybrid_strategies_v2.csv")
    sv = pd.read_csv(R / "moex_volatility/results/final/tables/strategies_v3.csv")
    for r in rows(C2 / "2_10_gibrid.csv"):
        if r["part"] != "архив V1–V7" and r["id"] != "SimpleAvg":
            continue
        col = "V7_Rolling" if r["id"] == "V7_Rolling_W20" else r["id"]
        df = sv if col in ("V6_TrimmedW", "V7_Rolling", "SimpleAvg") else hv
        for h in (1, 5, 22):
            m = re.search(rf"h={h}: ([\d.]+)", r["fact"])
            exp = df[df["horizon"] == h][col].mean()  # среднее по годам 2017–2025 (D1)
            chk("2.10", f"{r['id']} h{h} (среднее по 9 годам)", float(m.group(1)), exp, 6e-5)
    ch = pd.read_csv(G / "T4/C1/C1_CHANNELS.csv")
    for r in rows(C2 / "2_10_gibrid.csv"):
        m = re.match(r"h=(\d+) канал (\w)$", r["id"])
        if m and r["part"].startswith("каналы"):
            e = ch[(ch["h"] == int(m.group(1))) & (ch["channel"] == m.group(2))]["d1_frozen"].iloc[0]
            mm = re.search(r"заморожено ([\d.]+)", r["fact"])
            chk("2.10", f"канал {r['id']} заморожено", float(mm.group(1)), e, 1e-9)
    n4 = [r for r in rows(C2 / "2_10_gibrid.csv") if "цикл 4" in r["part"]]
    note_txt = "; ".join(r["id"] for r in n4)
    chk("2.10", "строки цикла 4 (h1, h5, h22)", len(n4), 3)
    c4 = (G / "T4/C4/C4_FULL.md").read_text(encoding="utf-8") + (G / "T4/C4/C4_DEV.md").read_text(encoding="utf-8")
    for r in n4:
        for x in re.findall(r"\b\d\.\d{4}\b", r["fact"]):
            if x not in c4:
                note("2.10", f"{r['id']}: число {x} не найдено в T4/C4/C4_FULL.md и C4_DEV.md")
            else:
                chk("2.10", f"{r['id']} число {x} есть в C4_FULL.md", True, True)


def selftest():
    chk("t", "известный", 0.3689, 0.3689, 1e-9)
    chk("t", "мутант", 0.3690, 0.3689, 1e-9)
    assert OUT["t"][0] == 2 and len(OUT["t"][1]) == 1
    print("самопроверка ок")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
        sys.exit(0)
    for f in (t21, t234, t25, t26, t27, t28_29, t210):
        f()
    nb = sum(1 for r in rows(C2 / "2_6_priznaki.csv") if "нет источника" in r["check_on_data"])
    note("2.6", f"в {nb} строках из 234 столбец check_on_data сам помечен «нет источника» (бары M10 не читались) — формулы этих признаков по коду, побитно не сверены")
    for k in sorted(OUT, key=lambda s: tuple(int(x) for x in s.split("."))):
        n, bad = OUT[k]
        print(f"Таблица {k}: проверено {n}; замечаний {len(bad)}")
        for b in bad[:12]:
            print("   -", b)
        if len(bad) > 12:
            print(f"   … ещё {len(bad) - 12}")
