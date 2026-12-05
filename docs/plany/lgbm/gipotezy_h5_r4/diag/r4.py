"""В13-H5R4: диагностика одной командой. `--diag` — п. 1 (описательный, до плана); `--all` — ступени H5-15…17 над H5-7 по правилу (i)–(vii);
`--check-base|-order|-guard|-reads|-leak|-nest|-tables|-frozen|-cards` — гейты GATES.md. Только t⁺ ≤ 2021-12-31 и ряды теста 2019; обучений нет.
"""
from __future__ import annotations

import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r4lib as R4  # noqa: E402
import r4diag  # noqa: E402
from r4lib import K, R, S, Ly  # noqa: E402
from models_v2.gl3v.common import stats  # noqa: E402

OUT = Path(__file__).resolve().parent
PLAN = OUT.parent / "PORYADOK.md"
R2 = OUT.parents[1] / "gipotezy_h5_r2" / "diag" / "STUPENI.csv"
FMT = "%.6g"
BOOST = 1000.0
TEST_PARTS = ("тест: вклад головы", "тест: вклад хвоста MTLR", "тест: вклад хвоста прочих")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now().strftime("%d.%m.%Y %H:%M:%S")


def stamp(key: str) -> None:
    p = OUT / "RUN.csv"
    r = pd.read_csv(p).iloc[0].to_dict() if p.exists() else {}
    t = now()
    r.setdefault(f"первый {key}", t)
    r[f"последний {key}"] = t
    if key == "запуск --all":
        r.setdefault("sha256 PORYADOK.md при первом --all", sha(PLAN))
        r["sha256 PORYADOK.md при последнем --all"] = sha(PLAN)
    pd.DataFrame([r]).to_csv(p, index=False)


def bases(D: dict) -> dict:
    r2 = pd.read_csv(R2).set_index("ступень").loc["H5-7"]
    return {"М17 dev GF175": K.m17(K.losses(D["base"], "F0")), "М17 dev H5-7": K.m17(K.losses(D["base"], "F")),
            "эффект H5-7 к GF175, %": S.eff(K.m17(K.losses(D["base"], "F")), K.m17(K.losses(D["base"], "F0"))),
            "тест 2019 GF175": S.test_m17(D["basez"], "F0")["тест 2019 заморожен"], "тест 2019 H5-7": S.test_m17(D["basez"], "F")["тест 2019 заморожен"],
            "ref dev GF175": K.REF_DEV, "ref тест GF175": K.REF_T19, "ref dev H5-7 (r2)": float(r2["М17 dev"]), "ref тест H5-7 (r2)": float(r2["тест 2019 заморожен"])}


def base_ok(b: dict) -> bool:
    return (abs(b["М17 dev GF175"] - b["ref dev GF175"]) <= 1e-9 and abs(b["тест 2019 GF175"] - b["ref тест GF175"]) <= 1e-6
            and abs(b["М17 dev H5-7"] - b["ref dev H5-7 (r2)"]) <= 5e-7 and abs(b["тест 2019 H5-7"] - b["ref тест H5-7 (r2)"]) <= 5e-7)


def print_base(b: dict) -> None:
    print(f"М17 dev GF175 {b['М17 dev GF175']:.6f} (ref {b['ref dev GF175']:.10f}); М17 dev H5-7 {b['М17 dev H5-7']:.6f} (ref {b['ref dev H5-7 (r2)']}, "
          f"{b['эффект H5-7 к GF175, %']:+.2f} %); тест 2019 заморожен GF175 {b['тест 2019 GF175']:.6f} (ref {b['ref тест GF175']}), "
          f"H5-7 {b['тест 2019 H5-7']:.6f} (ref {b['ref тест H5-7 (r2)']}): {'ok' if base_ok(b) else 'РАСХОЖДЕНИЕ'}")


# ---- п. 1: диагноз -------------------------------------------------------------------------------------------------------------------------
def run_diag() -> None:
    stamp("диагноз")
    D = R4.load()
    b = bases(D)
    print_base(b)
    pd.DataFrame([b]).to_csv(OUT / "BAZA.csv", index=False, float_format="%.10g")
    r = r4diag.run_diag(D)
    r["DIAG"].to_csv(OUT / "DIAG.csv", index=False, float_format=FMT)
    r["KV"].to_csv(OUT / "DIAG_KVINTILI.csv", index=False, float_format=FMT)
    r["HV"].to_csv(OUT / "DIAG_HVOST.csv", index=False, float_format=FMT)
    print(f"доля дисперсии ошибки строки, объяснённая средним даты: {r['share']:.3f}; дат с разными t⁺ у бумаг: {r['multi_tp']}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(r["DIAG"][r["DIAG"]["год d"].astype(str) == "все"].to_string(index=False))
        print(r["DIAG"][r["DIAG"]["выборка"] == "все даты"][["окно W", "год d", "дат", "наклон e на Z", "t NW (Z)", "наклон e на D", "корр(e, Z)"]].to_string(index=False))
        print(r["KV"].to_string(index=False))
        print(r["HV"].to_string(index=False))
    pd.DataFrame({"path": sorted(set(K.READS))}).to_csv(OUT / "READS.csv", index=False)


# ---- ступени -------------------------------------------------------------------------------------------------------------------------------
def par_summary(name: str, par: list, mask=None) -> dict:
    p = np.concatenate([q["p1"] if mask is None else q["p1"][mask] for q in par])
    on = np.isfinite(p) & (p != 0)
    return {"доля строк ступень вкл": float(on.mean()), "ср. параметр (где вкл)": float(p[on].mean()) if on.any() else np.nan}


def test_row(t: dict, tb: dict) -> dict:
    return t | {f"тест: снято, {k.split('вклад ')[1]}": tb[k] - t[k] for k in TEST_PARTS} | {"тест: снято всего": tb["тест 2019 заморожен"] - t["тест 2019 заморожен"]}


def tail_desc(base: list, cand: list, name: str, ряд: str) -> dict:
    """Описательно (после вердикта): средний множитель G'/F на 85 строках хвоста 2019 и на 5 строках хвоста MTLR."""
    f0 = base[0]
    tl = R.tail_mask(f0) if ряд == "dev" else ((f0["part"] == "test") & (pd.to_datetime(f0["tp"]) > S.LAST19)).to_numpy()
    mt = tl & (f0["ticker"] == "MTLR").to_numpy()
    lr = np.mean([np.log(c["G"].to_numpy() / b["F"].to_numpy()) for b, c in zip(base, cand)], axis=0)
    return {"ступень": name, "ряд": ряд, "строк хвоста": int(tl.sum()), "ср. множитель хвоста": float(np.exp(lr[tl].mean())),
            "ср. множитель хвоста MTLR": float(np.exp(lr[mt].mean())), "ср. множитель всех строк": float(np.exp(lr.mean()))}


def stage_metrics(D: dict, name: str, LM) -> tuple:
    C, par = R4.run(D["base"], name, LM)
    m = S.metrics(D["base"], C) | R4.extra(D["base"], C) | par_summary(name, par)
    return C, par, m


def run_all() -> None:
    stamp("запуск --all")
    D = R4.load()
    b = bases(D)
    print_base(b)
    tb = S.test_m17(D["basez"], "F")
    LM = D["LM"][R4.W_MAIN]
    rows, ctrl, neigh, years, tick, tails = [], [], [], [], [], []
    for name in R4.STAGES:
        C, par, m = stage_metrics(D, name, LM)
        es = S.metrics(D["base"], R4.run(D["base"], name, LM, ctrl="сдвиг")[0])["эффект dev, %"]
        ep = [S.metrics(D["base"], R4.run(D["base"], name, LM, ctrl="перестановка", perm_seed=s)[0])["эффект dev, %"] for s in range(1, R4.NPERM + 1)]
        pp = (1 + sum(x >= m["эффект dev, %"] for x in ep)) / (R4.NPERM + 1)
        half = S.HALF * m["эффект dev, %"]
        ctrl += [{"ступень": name, "контроль": "сдвиг на 252 даты", "эффект dev, %": es, "половина эффекта ступени, %": half},
                 {"ступень": name, "контроль": f"перестановка внутри года (среднее {R4.NPERM})", "эффект dev, %": float(np.mean(ep)),
                  "мин, %": float(np.min(ep)), "макс, %": float(np.max(ep)), "p перестановки": pp, "половина эффекта ступени, %": half}]
        cond = S.conditions(m, [es, float(np.mean(ep))])
        v = S.verdict(cond)
        Cz, parz = R4.run(D["basez"], name, LM, frozen=True)
        tst = S.test_m17(Cz, "G")
        tmask = [(z["part"] == "test").to_numpy() for z in D["basez"]]
        pz = par_summary(name, [{"p1": q["p1"][t]} for q, t in zip(parz, tmask)])
        rows.append({"ступень": name, "вид": "гипотеза"} | m | {"контроль сдвиг, %": es, "контроль перестановка (среднее), %": float(np.mean(ep)), "p перестановки": pp}
                    | {k: ("да" if x else "нет") for k, x in cond.items()} | {"вердикт": v, "тест 2019 статус": "принятая" if v == "принята" else "справочно, не гипотеза"}
                    | test_row(tst, tb) | {f"тест: {k}": x for k, x in pz.items()})
        on = [{"вкл (доля)": (np.isfinite(q["p1"]) & (q["p1"] != 0)).astype(float)} for q in par]
        years.append(S.by_year(D["base"], C, on, name))
        tick.append(S.tickers(D["base"], C, name))
        tails += [tail_desc(D["base"], C, name, "dev"), tail_desc(D["basez"], Cz, name, "тест 2019 заморожен")]
        for W in R4.W_NEIGH:
            neigh.append({"ступень": name, "окно уровня рынка": W} | stage_metrics(D, name, D["LM"][W])[2])
    Cr, parr, mr = stage_metrics(D, "H5-15", None)
    Crz, _ = R4.run(D["basez"], "H5-15", None, frozen=True)
    rows.append({"ступень": "H5-15o", "вид": "справочно: усадка к своему уровню прогноза (без RV рынка)"} | mr | {"вердикт": "справочно", "тест 2019 статус": "справочно, не гипотеза"}
                | test_row(S.test_m17(Crz, "G"), tb))
    years.append(S.by_year(D["base"], Cr, [{"вкл (доля)": (q["p1"] != 0).astype(float)} for q in parr], "H5-15o"))
    hyp = [r for r in rows if r["вид"] == "гипотеза"]
    for r, ph in zip(hyp, stats.holm([r["p DM"] for r in hyp])):
        r["p DM Холм (3)"] = float(ph)
    pd.DataFrame(rows).to_csv(OUT / "STUPENI.csv", index=False, float_format=FMT)
    pd.DataFrame(ctrl).to_csv(OUT / "KONTROLI.csv", index=False, float_format=FMT)
    pd.DataFrame(neigh).to_csv(OUT / "SOSEDI.csv", index=False, float_format=FMT)
    pd.concat(years).to_csv(OUT / "GODY_RISK.csv", index=False, float_format=FMT)
    pd.concat(tick).to_csv(OUT / "BUMAGI.csv", index=False, float_format=FMT)
    pd.DataFrame(tails).to_csv(OUT / "HVOST_MNOZH.csv", index=False, float_format=FMT)
    pd.DataFrame({"path": sorted(set(K.READS))}).to_csv(OUT / "READS.csv", index=False)
    for r in rows:
        print(f"{r['ступень']}: эффект {r['эффект dev, %']:+.3f} %; годы " + " / ".join(f"{r[f'год {y}, %']:+.2f}" for y in S.YEARS)
              + f"; бумаг {r['бумаг лучше из 17']}; p DM {r['p DM']:.3g}; без хвоста {r['эффект без хвоста 2019, %']:+.3f}; без MTLR {r['эффект без MTLR, %']:+.3f}; "
              f"вне 2020-02…04 {r['эффект вне t⁺ 2020-02…04, %']:+.3f}; строк {r['доля строк меняет']:.3f}, множ. {r['ср. множитель G/F (изменённые)']:.3f}; "
              f"{r['вердикт']}; тест 2019 {r['тест 2019 заморожен']:.6f} ({r['тест 2019 статус']})")
    for c in ctrl:
        print(f"  контроль {c['ступень']} {c['контроль']}: {c['эффект dev, %']:+.3f} % (половина {c['половина эффекта ступени, %']:+.3f})")
    for n in neigh:
        print(f"  сосед {n['ступень']} W={n['окно уровня рынка']}: {n['эффект dev, %']:+.3f} %; лет {n['лет лучше из 5']}, худший {n['худший год, %']:+.2f}; "
              f"бумаг {n['бумаг лучше из 17']}; p {n['p DM']:.3g}; без хвоста {n['эффект без хвоста 2019, %']:+.3f}; без MTLR {n['эффект без MTLR, %']:+.3f}")


# ---- гейты ---------------------------------------------------------------------------------------------------------------------------------
ALLOWED = (str(K.FEATURES_DISS),) + tuple(str(K.DEV).format(s=s) for s in K.SEEDS) + tuple(str(K.T19).format(s=s) for s in K.SEEDS)
BAD = re.compile(r"_add_|\.full\.|_full|/vorota/|ITOG_YEARS|ITOG_SUMMARY|/srav/|fwd|OTL|PROTOKOL_OTLOZH|ZHURNAL|/proverka/")
CARD_NEED = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей", "## Критерий успеха", "## Критерий остановки",
             "## Число обучений", "## Проверки утечек", "## Пометка о full")


def _fmt(v: float) -> str:
    return f"{v:+.2f}".replace(".", ",").replace("-", "−")


def corrupt_frames(D: dict, X0: pd.Timestamp, lead: int, cbd: bool) -> list:
    """Зерно 42: G ступеней на чистых и испорченных (RV × BOOST после X0) данных; H5-7 считается честно, мутант — только в ступени круга 4."""
    sys.path.insert(0, str(R2.parent))
    import r2  # noqa: E402  (функция corrupt круга 2, импорт без правки)
    r2.BOOST = BOOST
    P2 = D["P"].assign(rv=np.where(D["P"]["date"] > X0, D["P"]["rv"] * BOOST, D["P"]["rv"]))
    out = []
    for fr, P in zip(r2.corrupt(D, X0, 0), (D["P"], P2)):
        g = R.run_frames([fr], R.STAGES["H5-7"])[0][0]
        base = fr[["date", "ticker", "rv", "tp", "f"]].assign(F=g["G"].to_numpy())
        LM = R4.market(P, R4.W_MAIN, lead=lead)
        out.append({n: R4.run([base], n, LM, close_by_d=cbd)[0][0]["G"].to_numpy() for n in R4.STAGES} | {"date": base["date"]})
    return out


def check(a: str) -> int:
    if a == "--check-order":
        r = pd.read_csv(OUT / "RUN.csv").iloc[0]
        f = "%d.%m.%Y %H:%M:%S"
        t_plan = datetime.strptime(re.search(r"по `date`: (\d\d\.\d\d\.\d{4} \d\d:\d\d:\d\d)", PLAN.read_text()).group(1), f)
        t_d, t_run = datetime.strptime(r["первый диагноз"], f), datetime.strptime(r["первый запуск --all"], f)
        ok = t_d < t_plan < t_run and r["sha256 PORYADOK.md при первом --all"] == sha(PLAN) == r["sha256 PORYADOK.md при последнем --all"]
        print(f"время диагноза {t_d} < время плана {t_plan} < время первого запуска --all {t_run}; sha256 PORYADOK.md при запуске = текущему: {'ok' if ok else 'НЕТ'}")
        return 0 if ok else 1
    if a == "--check-reads":
        r = pd.read_csv(OUT / "READS.csv")["path"].tolist()
        bad = [p for p in r if p not in ALLOWED or BAD.search(p)]
        print(f"чтений {len(r)}, все в списке разрешённых: {'ok' if not bad else bad}; запрещённых — {sum(bool(BAD.search(p)) for p in r)}")
        return 0 if not bad else 1
    if a == "--check-tables":
        dg, st, kc, so = (pd.read_csv(OUT / f) for f in ("DIAG.csv", "STUPENI.csv", "KONTROLI.csv", "SOSEDI.csv"))
        hyp = st[st["вид"] == "гипотеза"]
        conds = ["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)", "(vii)"]
        okd = {"66", "252"} <= set(dg["окно W"].astype(str)) and "вне t⁺ 2020-02…04" in set(dg["выборка"]) and set(dg["год d"].astype(str)) >= {"2017", "2021", "все"}
        oks = len(hyp) >= 3 and hyp[conds + ["вердикт"]].notna().all().all()
        okk, oko = len(kc) == 2 * len(hyp), len(so) == 2 * len(hyp)
        print(f"DIAG {'ok' if okd else 'НЕТ'}; STUPENI: гипотез {len(hyp)} ≥ 3, у каждой (i)…(vii) и вердикт: {'ok' if oks else 'НЕТ'}; "
              f"KONTROLI {len(kc)} {'ok' if okk else 'НЕТ'}; SOSEDI {len(so)} {'ok' if oko else 'НЕТ'}")
        return 0 if okd and oks and okk and oko else 1
    if a == "--check-cards":
        st = pd.read_csv(OUT / "STUPENI.csv").set_index("ступень")
        ids = list(st[st["вид"] == "гипотеза"].index)
        miss, lack = [], []
        for i in ids:
            p = OUT.parent / f"{i}.md"
            txt = p.read_text() if p.exists() else ""
            miss += [(i, n) for n in CARD_NEED if n not in txt]
            if _fmt(st.loc[i, "эффект dev, %"]) not in txt:
                lack.append(i)
        ok = not miss and not lack
        print(f"карточек {sum((OUT.parent / f'{i}.md').exists() for i in ids)}; у каждой 9 разделов: {'ok' if not miss else miss}; числа эффекта найдены: {'ok' if not lack else lack}")
        return 0 if ok else 1
    D = R4.load()
    if a == "--check-base":
        b = bases(D)
        print_base(b)
        return 0 if base_ok(b) else 1
    if a == "--check-guard":
        mx = max(pd.to_datetime(f["tp"]).max() for f in D["base"])
        try:
            R4.run([D["base"][0].tail(200).assign(tp=pd.Timestamp("2022-01-03"))], "H5-15", D["LM"][R4.W_MAIN])
            caught = False
        except K.Leak:
            caught = True
        print(f"отказ на строке t⁺ > 2021-12-31: {'ok' if caught else 'НЕТ'}; max t⁺ dev {mx.date()} ≤ 2021-12-31: {'ok' if mx <= K.CUT else 'НЕТ'}")
        return 0 if caught and mx <= K.CUT else 1
    if a == "--check-leak":
        X0 = pd.Timestamp("2019-06-28")
        res = {}
        for mode, lead, cbd in (("реальный код", 0, False), ("мутант окна (+1 день)", 1, False), ("мутант закрытия (по d)", 0, True)):
            c0, c2 = corrupt_frames(D, X0, lead, cbd)
            m = (c0["date"] <= X0).to_numpy()
            res[mode] = {n: float(np.abs(c0[n][m] - c2[n][m]).max()) for n in R4.STAGES}
            print(f"{mode}: max |Δ G| строк d ≤ {X0.date()} — " + "; ".join(f"{n} {v:.2e}" for n, v in res[mode].items()))
        ok = all(v == 0.0 for v in res["реальный код"].values()) and max(res["мутант окна (+1 день)"].values()) > 0 and max(res["мутант закрытия (по d)"].values()) > 0
        print(f"реальный код: max |Δ| = 0 для всех ступеней; мутант окна: Δ > 0; мутант закрытия: Δ > 0: {'ok' if ok else 'НЕТ'}")
        return 0 if ok else 1
    if a == "--check-nest":
        w0 = early = rel = 0.0
        ne = 0
        for fr in D["base"]:
            G, cx = fr["F"].to_numpy(float), R.Cx(fr)
            lv = R4.level_dev(fr, "F", D["LM"][R4.W_MAIN])
            for n, (fn, grid, off) in R4.STAGES.items():
                w0 = max(w0, float(np.abs(fn(G, off, lv["Dr"]) - G).max()))
                G2, _ = R4.apply(n, cx, G, lv["Dr"])
                e = cx.npairs < Ly.MINP
                ne = int(e.sum())
                early = max(early, float(np.abs(G2[e] - G[e]).max()))
                c, k = lv["codes"], np.bincount(lv["codes"])
                r0 = np.log(G) - (np.bincount(c, np.log(G)) / k)[c]
                r1 = np.log(G2) - (np.bincount(c, np.log(G2)) / k)[c]
                rel = max(rel, float(np.abs(r1 - r0).max()))
        ok = w0 == 0.0 and early == 0.0 and rel <= 1e-12
        print(f"вложение {w0:.1e}; ранние строки ({ne}) {early:.1e}; относительная часть {rel:.1e} ≤ 1e-12: {'ok' if ok else 'НЕТ'}")
        return 0 if ok else 1
    if a == "--check-frozen":
        bad = []
        LM = D["LM"][R4.W_MAIN]
        for n in R4.STAGES:
            _, parz = R4.run(D["basez"], n, LM, frozen=True)
            for z, p in zip(D["basez"], parz):
                t = (z["part"] == "test").to_numpy()
                cx = R.Cx(z, frozen=True)
                n_star = int(((pd.to_datetime(z["tp"]) <= K.D_STAR) & (z["rv"] > 0)).sum())
                if not (np.ptp(cx.npairs[t]) == 0 and cx.npairs[t][0] == n_star):
                    bad.append((n, "пары"))
                if np.unique(p["p1"][t]).size != 1:
                    bad.append((n, "параметр"))
                zl = R4.level_dev(z, "F", LM)
                zb_star = zl["Zb"][int(np.searchsorted(zl["ud"], np.datetime64(K.D_STAR, "ns"), side="right")) - 1]
                if np.unique(p["Zb"][t]).size != 1 or p["Zb"][t][0] != zb_star:
                    bad.append((n, "Z̄"))
        print(f"параметры и Z̄ на строках 2019 постоянны и равны значению на 2018-12-31; закрытых пар у строк 2019 = на 2018-12-31: {'ok' if not bad else bad}")
        return 0 if not bad else 1
    print("использование: --diag | --all | --check-base | --check-order | --check-guard | --check-reads | --check-leak | --check-nest | --check-tables | --check-frozen | --check-cards",
          file=sys.stderr)
    return 2


def main(argv: list) -> int:
    a = argv[0] if argv else "--all"
    if a == "--diag":
        run_diag()
        return 0
    if a == "--all":
        run_all()
        return 0
    return check(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
