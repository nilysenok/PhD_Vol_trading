"""В12-H5R3: диагностика одной командой. `--all` пишет diag/*.csv; `--check-base|--check-order|--check-guard|--check-reads|--check-tables|--check-t19|--check-cards` — гейты.

Порядок (`../PORYADOK.md`): база → кандидаты по одному → ансамбли (время первого счёта — ENS_TIME.txt, не перезаписывается) → вердикт → тест 2019 заморожен (у принятых; прочим — справочно).
Только строки t⁺ ≤ 2021-12-31 (dev; отказ `h5lib.guard`) и ряды теста 2019 отдельного прогона (цель ≤ 2020-02-10). Обучений нет. Эффект % = (1 − М17 канд / М17 база) · 100.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5r3lib as R  # noqa: E402

K = R.K
OUT = Path(__file__).resolve().parent
DOC = OUT.parent
BAR5 = 0.3906
PIT_ID = "PIT-выбор (из GF175 и 26 ансамблей)"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def base() -> dict:
    """База: М17 dev GF175; тест 2019 заморожен — кодом h5lib (ряды отдельного прогона) и кодом этого листа из строк 2017–2019 dev-рядов (известный ответ)."""
    P = K.panel()
    dev = K.dev_frames(P)
    Lb = K.losses(dev, "F")
    tail = ((dev[0]["date"].dt.year == 2019) & (dev[0]["tp"] > R.LAST19)).to_numpy()
    raw = R.t19_raw()
    test_k, _, _ = K.t19_frames()
    dev_raw = [d[d["date"].dt.year <= 2019].assign(year=lambda x: x["date"].dt.year)[["date", "ticker", "tp", "rv", "f", "year"]].reset_index(drop=True) for d in dev]
    own, cs = R.t19_frozen(dev_raw, None)
    dln = 0.0
    for r, d in zip(raw, dev_raw):
        m = r[["date", "ticker", "f"]].merge(d[["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("", "_d"), validate="one_to_one")
        assert len(m) == len(r) == len(d), "ряд отдельного прогона не совпал по ключам с dev 2017–2019"
        dln = max(dln, float(np.abs(np.log(m["f"] / m["f_d"])).max()))
    return {"P": P, "dev": dev, "Lb": Lb, "m17": K.m17(Lb), "m17_s": [K.m17(K.losses([f], "F")) for f in dev], "tail": tail, "raw": raw,
            "t19_h5lib": K.m17(K.losses(test_k, "F")), "t19_own": K.m17(K.losses(own, "F")), "c_frozen": cs, "dln_t19_dev": dln, "keys": dev[0][["date", "ticker", "rv", "tp"]]}


def complexity(c: dict) -> dict:
    """Сложность из паспорта ряда (только шаги dev 2017–2021): входы, деревья и листья (среднее по моделям якорей), моделей на dev (якоря × зёрна), переобучение (лет на якорь)."""
    if c["id"] == "S0.print.h5":
        return {"входов": 234, "деревьев (ср. по якорям)": "≤ 634 (ES; не записано)", "листьев (ср.)": "≤ 634 × 44 (dart; не записано)", "моделей dev": 5,
                "переоценка, лет": 1, "листья": "не записано"}
    p = Path(c["json"].format(s=c["seeds"][0]))
    K.READS.append(str(p))
    d = json.loads(p.read_text())
    ms = [m for m in (d.get("models") or d.get("steps")) if int(m["year"]) <= 2021]
    by = {}
    for m in ms:
        by.setdefault(m.get("model_year", m["year"]), []).append(m)
    first = [v[0] for v in by.values()]
    tr = [int(m["n_trees"]) for m in first]
    lv = [int(m["leaves"]) for m in first if "leaves" in m]
    nin = [int(m["n_inputs"]) for m in first if "n_inputs" in m]
    feats = d.get("features") or d.get("features_all") or []
    return {"входов": max(nin) if nin else len(feats), "деревьев (ср. по якорям)": round(float(np.mean(tr)), 1),
            "листьев (ср.)": round(float(np.mean(lv)), 1) if lv else "не записано", "моделей dev": len(by) * len(c["seeds"]),
            "переоценка, лет": max(len(v) for v in by.values()), "листья": "паспорт" if lv else "не записано"}


def candidates(B: dict) -> tuple:
    mp = R.nfit_map(R.CANDS)
    rows, data = [], {}
    eb = K.losses(B["dev"], "F")["e"].to_numpy()
    lfb = np.log(np.mean([f["f"].to_numpy(float) for f in B["dev"]], axis=0))
    for c in R.CANDS:
        fr, drv = R.load_cand(c, B["keys"])
        dup = next((k for k, v in data.items() if len(v) == len(fr) and all(np.array_equal(a["f"].to_numpy(), b["f"].to_numpy()) for a, b in zip(v, fr))), "")
        dup42 = next((k for k, v in data.items() if np.array_equal(v[0]["f"].to_numpy(), fr[0]["f"].to_numpy())), "")
        data[c["id"]] = fr
        La = K.losses(R.alone(fr), "F")
        rows.append({"id": c["id"], "откуда": c["src"], "зёрен": len(c["seeds"]), "М17 dev (сам, КЛ1 PIT)": K.m17(La), "к GF175, %": R.eff(K.m17(La), B["m17"]),
                     "корр. ошибки ln(RV/F) с GF175": float(np.corrcoef(La["e"].to_numpy(), eb)[0, 1]),
                     "корр. ln f с GF175": float(np.corrcoef(np.log(np.mean([f["f"].to_numpy(float) for f in fr], axis=0)), lfb)[0, 1]),
                     "дубль ряда (все зёрна)": dup, "зерно 42 совпадает с": "" if dup else dup42, "max |Δ ln RV| к панели": drv}
                    | complexity(c) | R.step19(c, mp))
    return pd.DataFrame(rows), data


def ensembles(B: dict, data: dict) -> tuple:
    if not (OUT / "ENS_TIME.txt").exists():
        (OUT / "ENS_TIME.txt").write_text(f"первый счёт ансамблей: {now()}\n")
    rows, ctrl, frames, shifts = [], [], {}, {}
    tk = B["dev"][0]["ticker"].to_numpy()
    for i in R.IDS:
        fr = R.ens_frames(B["dev"], data[i])
        frames[i] = fr
        r = {"id": i} | R.score(B, fr)
        sh = R.ens_frames(B["dev"], data[i], R.shift_fun(tk))
        shifts[i] = sh
        es = R.eff(K.m17(K.losses(sh, "F")), B["m17"])
        ep = [R.eff(K.m17(K.losses(R.ens_frames(B["dev"], data[i], R.perm_fun(tk, k)), "F")), B["m17"]) for k in range(1, R.NPERM + 1)]
        ctrl += [{"id": i, "контроль": "сдвиг 252", "эффект, %": es}] + [{"id": i, "контроль": f"перестановка {k}", "эффект, %": e} for k, e in enumerate(ep, 1)]
        r |= {"контроль: сдвиг 252, %": es, "контроль: перестановки, средний %": float(np.mean(ep)), "контроль: перестановки, макс %": float(np.max(ep)),
              "p перестановки": (1 + sum(e >= r["эффект dev, %"] for e in ep)) / (R.NPERM + 1)}
        c, ok = R.verdict(r)
        rows.append(r | {k: ("да" if v else "нет") for k, v in c.items()} | {"вердикт": "принять" if ok else "отказ", "не выполнено": " ".join(k for k, v in c.items() if not v)})
    E = pd.DataFrame(rows)
    models = [B["dev"]] + [frames[i] for i in R.IDS]
    sel, picks = R.pit_select(models)
    r = {"id": PIT_ID} | R.score(B, sel)
    sc, _ = R.pit_select([B["dev"]] + [shifts[i] for i in R.IDS])
    r |= {"контроль: сдвиг 252, %": R.eff(K.m17(K.losses(sc, "F")), B["m17"])}
    c, ok = R.verdict({**r, "контроль: перестановки, средний %": -np.inf})
    r |= {k: ("да" if v else "нет") for k, v in c.items()} | {"вердикт": "принять" if ok else "отказ", "не выполнено": " ".join(k for k, v in c.items() if not v),
                                                               "примечание": "контроль (vii) — тот же выбор из ансамблей контроля «сдвиг 252»; перестановки не считались"}
    best = E.sort_values("эффект dev, %", ascending=False).iloc[0]
    o = best.to_dict() | {"id": f"оракул: {best['id']} (лучший по всему dev)", "вердикт": "оракул, не гипотеза"}
    E = pd.concat([E, pd.DataFrame([r, o])], ignore_index=True)
    names_all = np.array(["GF175"] + R.IDS)
    pk = []
    for s, p in zip(K.SEEDS, picks):
        names = names_all[p.to_numpy()]
        for y in range(2017, 2022):
            v = pd.Series(names[p.index.year == y]).value_counts()
            pk.append({"зерно": s, "год d": y, "выбрано (дней)": "; ".join(f"{k} {n}" for k, n in v.items())})
    at = R.pit_pick_at(models, K.D_STAR)
    pk.append({"зерно": "42 / 43 / 44", "год d": "на 2018-12-31", "выбрано (дней)": " / ".join(names_all[a] for a in at)})
    return E, pd.DataFrame(ctrl), pd.DataFrame(pk), at


def t19(B: dict, data: dict, Kd: pd.DataFrame, E: pd.DataFrame, at: list) -> pd.DataFrame:
    rows = [{"id": "GF175 (база)", "статус": "база"} | R.t19_row(R.t19_frozen(B["raw"], None)[0])]
    V, Kx = E.set_index("id"), Kd.set_index("id")
    for i in R.IDS:
        acc = V.loc[i, "вердикт"] == "принять"
        if not Kx.loc[i, "шаг 2019 пригоден"]:
            rows.append({"id": i, "статус": f"нужен отдельный прогон, {Kx.loc[i, 'нужно обучений']} обуч. ({'принят' if acc else 'не гипотеза'})", "основание": Kx.loc[i, "основание"]})
            continue
        fr, cs = R.t19_frozen(B["raw"], data[i])
        rows.append({"id": i, "статус": "принят: тест заморожен" if acc else "справочно, не гипотеза", "КЛ1 заморожен": " / ".join(f"{x:.4f}" for x in cs)} | R.t19_row(fr))
    names = ["GF175"] + R.IDS
    rows.append({"id": "PIT-выбор: модель на 2018-12-31", "статус": ("принят" if V.loc[PIT_ID, "вердикт"] == "принять" else "справочно, не гипотеза")
                 + f"; выбрано по зёрнам: {' / '.join(names[a] for a in at)} (тест — строка выбранного ряда)"})
    T = pd.DataFrame(rows)
    T["планка 0,3906 достигнута"] = T["тест 2019 заморожен"].map(lambda v: "" if pd.isna(v) else ("да" if v <= BAR5 else "нет"))
    return T


def mtlr(B: dict) -> pd.DataFrame:
    """Описательно: печатный прогноз против GF175 (заморожен, геом. среднее зёрен) на 2019 годе, декабре, 85 строках хвоста и MTLR; входы на d (панель ≤ 2019-12-31)."""
    test, _, _ = K.t19_frames()
    G = test[0][["date", "ticker", "rv", "tp"]].assign(F=np.exp(np.mean([np.log(f["F"].to_numpy(float)) for f in test], axis=0)))
    Pr = K.printed()
    m = G.merge(Pr[["date", "ticker", "F"]], on=["date", "ticker"], suffixes=("", "_p"), validate="one_to_one")
    m["lr"] = np.log(m["F_p"] / m["F"])
    m = m.merge(m.groupby("date")["lr"].mean().rename("lr_market"), on="date")
    X = K._read(K.FEATURES_DISS, columns=["date", "ticker", "rv", "rv_w", "rv_m", "rv_q", "volume"], filters=[("date", "<=", pd.Timestamp("2019-12-31")), ("date", ">=", pd.Timestamp("2019-01-01"))])
    m = m.merge(X.rename(columns={"rv": "rv_d"}), on=["date", "ticker"], how="left", validate="one_to_one")
    rows = []
    for name, msk in (("2019 весь год, MTLR", m["ticker"] == "MTLR"), ("2019 весь год, все 17", m["ticker"].notna()),
                      ("декабрь 2019 (d), MTLR", (m["ticker"] == "MTLR") & (m["date"].dt.month == 12)), ("декабрь 2019 (d), все 17", m["date"].dt.month == 12),
                      ("хвост 85 строк, все 17", m["tp"] > R.LAST19), ("хвост, MTLR (5 строк)", (m["tp"] > R.LAST19) & (m["ticker"] == "MTLR")),
                      ("хвост, 16 бумаг без MTLR", (m["tp"] > R.LAST19) & (m["ticker"] != "MTLR"))):
        q = m[msk.to_numpy()]
        rows.append({"срез": name, "строк": len(q), "ln(F_печ/F_GF175)": q["lr"].mean(), "общая часть даты (17 бумаг)": q["lr_market"].mean(),
                     "собственная часть бумаги": (q["lr"] - q["lr_market"]).mean(), "ln(RV/F_GF175)": np.log(q["rv"] / q["F"]).mean(),
                     "ln(RV/F_печ)": np.log(q["rv"] / q["F_p"]).mean(), "ln(F_GF175/rv_m на d)": np.log(q["F"] / q["rv_m"]).mean(),
                     "ln(F_печ/rv_m на d)": np.log(q["F_p"] / q["rv_m"]).mean(), "ln(rv_d/rv_m на d)": np.log(q["rv_d"] / q["rv_m"]).mean()})
    t = m[((m["tp"] > R.LAST19) & (m["ticker"] == "MTLR")).to_numpy()][["date", "tp", "rv", "F", "F_p", "lr", "lr_market", "rv_d", "rv_w", "rv_m", "rv_q", "volume"]]
    t.to_csv(OUT / "MTLR_HVOST_STROKI.csv", index=False, float_format="%.6g")
    return pd.DataFrame(rows)


def run_all() -> None:
    B = base()
    print(f"М17 dev GF175 {B['m17']:.6f} (ref {K.REF_DEV:.10f}); тест 2019 заморожен {B['t19_h5lib']:.6f} (h5lib, ряды t19) / {B['t19_own']:.6f} (этот код, строки dev 2017–2019); "
          f"max |Δ ln f| t19 к dev 2017–2019 {B['dln_t19_dev']:.1e}; строк хвоста dev {int(B['tail'].sum())}", flush=True)
    (OUT / "BAZA.txt").write_text(f"{B['m17']:.10f}\n{B['t19_h5lib']:.10f}\n{B['t19_own']:.10f}\n{B['dln_t19_dev']:.3e}\n{int(B['tail'].sum())}\n")
    Kd, data = candidates(B)
    Kd.to_csv(OUT / "KANDIDATY.csv", index=False, float_format="%.6g")
    print(f"кандидаты: {len(Kd)} — {now()}", flush=True)
    E, C, PK, at = ensembles(B, data)
    E.to_csv(OUT / "ENSAMBLI.csv", index=False, float_format="%.6g")
    C.to_csv(OUT / "KONTROL.csv", index=False, float_format="%.6g")
    PK.to_csv(OUT / "PIT_VYBOR.csv", index=False)
    print(f"ансамбли: {len(E)} — {now()}", flush=True)
    t19(B, data, Kd, E, at).to_csv(OUT / "T19_ENS.csv", index=False, float_format="%.6g")
    mtlr(B).to_csv(OUT / "MTLR_DEK2019.csv", index=False, float_format="%.6g")
    pd.DataFrame({"path": sorted(set(K.READS))}).to_csv(OUT / "READS.csv", index=False)
    print("записано:", ", ".join(sorted(p.name for p in OUT.glob("*.csv"))))


ALLOWED_RE = re.compile(r"^(" + "|".join(re.escape(str(p)) for p in (K.FEATURES_DISS, K.PRINT, R.PRINT_WF))
                        + "|" + re.escape(str(R.EXT)) + r"/UPR8/UPR8\.LG5\.\w+_dev_s4[234]\.(parquet|json)"
                        + "|" + re.escape(str(R.EXT)) + r"/(T3|U)/(T3S[234][\w.]*|Us\.L4|T3c5\.U5)\.h5\.s4[234]\.(parquet|json)"
                        + "|" + re.escape(str(K.T19.parent)) + r"/UPR8\.LG5\.GF175\.t19\.s4[234]\.parquet)$")
BAD = re.compile(r"_add_|\.full\.|_full|FULL|/vorota/|ITOG_YEARS|ITOG_SUMMARY|/srav/|ZHURNAL|/proverka/|gipotezy_h5_r2|fwd|OTL|PROTOKOL_OTLOZH|XG|HJ|HARJ|harj|gru|GRU|hyb")
CARD_NEED = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей", "## Критерий успеха", "## Критерий остановки",
             "## Число обучений", "## Проверки утечек", "## Пометка о full")


def _ck_order() -> bool:
    txt = (DOC / "PORYADOK.md").read_text()
    t0 = re.search(r"Записано: (\S+ \S+)", txt).group(1)
    t1 = re.search(r"первый счёт ансамблей: (\S+ \S+)", (OUT / "ENS_TIME.txt").read_text()).group(1)
    ids = [i for i in pd.read_csv(OUT / "ENSAMBLI.csv")["id"] if not i.startswith(("PIT", "оракул"))]
    miss = [i for i in ids if i.split(".")[-1] not in txt or i.split(".")[0] not in txt]
    ok_ids = sorted(ids) == sorted(R.IDS) and not miss
    print(f"время PORYADOK.md {t0} < время первого счёта ансамблей {t1}: {'ok' if t0 < t1 else 'НЕТ'}; кандидатов в счёте {len(ids)} = в перечне {len(R.IDS)}: {'ok' if ok_ids else miss}")
    return t0 < t1 and ok_ids


def _ck_t19() -> bool:
    T, Kd, E = pd.read_csv(OUT / "T19_ENS.csv").set_index("id"), pd.read_csv(OUT / "KANDIDATY.csv").set_index("id"), pd.read_csv(OUT / "ENSAMBLI.csv").set_index("id")
    bad = []
    for i in R.IDS:
        st = str(T.loc[i, "статус"]) if i in T.index else ""
        if not Kd.loc[i, "шаг 2019 пригоден"]:
            good = st.startswith("нужен отдельный прогон")
        elif E.loc[i, "вердикт"] == "принять":
            good = st.startswith("принят") and pd.notna(T.loc[i, "тест 2019 заморожен"])
        else:
            good = st.startswith("справочно, не гипотеза")
        bad += [] if good else [i]
    print(f"у каждого кандидата ({len(R.IDS)}): статус шага 2019 из паспорта; принятые — тест заморожен посчитан; прочие — помечены: {'ok' if not bad else bad}")
    return not bad


def check(a: str) -> int:
    if a == "--check-base":
        B = base()
        ok = abs(B["m17"] - K.REF_DEV) <= 1e-9 and abs(B["t19_h5lib"] - K.REF_T19) <= 1e-6 and abs(B["t19_own"] - B["t19_h5lib"]) <= 1e-9 and B["dln_t19_dev"] == 0
        print(f"М17 dev GF175 {B['m17']:.6f} (|Δ| к 0.3693627562 {abs(B['m17'] - K.REF_DEV):.1e}); тест 2019 заморожен {B['t19_h5lib']:.6f} (|Δ| {abs(B['t19_h5lib'] - K.REF_T19):.1e}); "
              f"тот же тест из dev-рядов: |Δ| {abs(B['t19_own'] - B['t19_h5lib']):.1e}; max |Δ ln f| t19 к dev {B['dln_t19_dev']:.1e}: {'ok' if ok else 'РАСХОЖДЕНИЕ'}")
        return 0 if ok else 1
    if a == "--check-order":
        return 0 if _ck_order() else 1
    if a == "--check-guard":
        B = base()
        mx = [f["tp"].max() for f in B["dev"]]
        for c in R.CANDS:
            mx += [f["tp"].max() for f in R.load_cand(c, B["keys"])[0]]
        try:
            K.guard(B["dev"][0].head(1).assign(tp=pd.Timestamp("2022-01-03")))
            caught = False
        except K.Leak:
            caught = True
        print(f"отказ на строке t⁺ > 2021-12-31: {'ok' if caught else 'НЕТ'}; max t⁺ всех рядов ({len(mx)} кадров) {max(mx).date()} ≤ 2021-12-31: {'ok' if max(mx) <= K.CUT else 'НЕТ'}")
        return 0 if caught and max(mx) <= K.CUT else 1
    if a == "--check-reads":
        r = pd.read_csv(OUT / "READS.csv")["path"].tolist()
        bad = [p for p in r if not ALLOWED_RE.match(p) or BAD.search(p)]
        print(f"чтений {len(r)}, все в списке разрешённых: {'ok' if not bad else bad}; запрещённых {sum(bool(BAD.search(p)) for p in r)}")
        return 0 if not bad else 1
    if a == "--check-tables":
        Kd, E = pd.read_csv(OUT / "KANDIDATY.csv"), pd.read_csv(OUT / "ENSAMBLI.csv")
        need = ["М17 dev (сам, КЛ1 PIT)", "корр. ошибки ln(RV/F) с GF175", "входов", "деревьев (ср. по якорям)", "моделей dev"]
        ok1 = sorted(Kd["id"]) == sorted(R.IDS) and Kd[need].notna().all().all()
        core = E[E["id"].isin(R.IDS)]
        ok2 = sorted(core["id"]) == sorted(R.IDS) and core[["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)", "(vii)", "вердикт"]].notna().all().all()
        ok3 = E["id"].str.startswith("PIT").any() and E["id"].str.startswith("оракул").any()
        print(f"KANDIDATY: все из перечня ({len(Kd)}): {'ok' if ok1 else 'НЕТ'}; ENSAMBLI: все из перечня, 7 критериев и вердикт у каждого: {'ok' if ok2 else 'НЕТ'}; "
              f"PIT-выбор и оракул есть: {'ok' if ok3 else 'НЕТ'}")
        return 0 if ok1 and ok2 and ok3 else 1
    if a == "--check-t19":
        return 0 if _ck_t19() else 1
    if a == "--check-cards":
        cards = sorted(DOC.glob("H5-1*.md"))
        miss = [(c.name, n) for c in cards for n in CARD_NEED if n not in c.read_text()]
        nums = {f"{v:+.2f}".replace(".", ",").replace("-", "−") for v in pd.read_csv(OUT / "ENSAMBLI.csv")["эффект dev, %"]}
        lack = [c.name for c in cards if not any(n in c.read_text() for n in nums)]
        ok = len(cards) >= 3 and not miss and not lack
        print(f"карточек {len(cards)} ≥ 3; у каждой 9 разделов: {'ok' if not miss else miss}; числа найдены в diag/ENSAMBLI.csv: {'ok' if not lack else lack}")
        return 0 if ok else 1
    print("использование: --all | --check-base | --check-order | --check-guard | --check-reads | --check-tables | --check-t19 | --check-cards", file=sys.stderr)
    return 2


def main(argv: list) -> int:
    a = argv[0] if argv else "--all"
    if a == "--all":
        run_all()
        return 0
    return check(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
