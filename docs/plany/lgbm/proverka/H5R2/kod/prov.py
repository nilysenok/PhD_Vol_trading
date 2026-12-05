"""Проверка H5-7: режимы --reads --base --step --t19 --pit --rule (остальные — prov2.py). Запуск из корня копии: python3 prov.py --режим."""
from __future__ import annotations

import re
import sys

from common import *  # noqa: F403,E402
import common as C
import plib as Q

TOL = {"m17": 2e-6, "eff": 2e-4, "p": 5e-4, "t19": 2e-6}
BAD = re.compile(r"_add_|\.full\.|_full|/vorota/|ITOG_YEARS|ITOG_SUMMARY|/srav/|fwd|OTL|PROTOKOL_OTLOZH|ZHURNAL|models_v2/gl3v/lgbm_h5a|\.env")


def row(name, a, b, tol) -> dict:
    return {"величина": name, "автор": a, "проверяющий": b, "Δ": b - a, "допуск": tol, "в допуске": bool(abs(b - a) <= tol)}


def show(rows: list, fn: str) -> bool:
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.8g}"))
    df.to_csv(C.OUTD / fn, index=False, float_format="%.10g")
    return bool(df["в допуске"].all())


def step_numbers(S: dict) -> dict:
    Lb, Lc, fr = S["Lb"], S["Lc"], S["fr"]
    yb, yc = Q.year_m17(Lb), Q.year_m17(Lc)
    seeds = [Q.eff(Q.m17(Q.loss_frame(fr[i], [S["Gs"][i]])), Q.m17(Q.loss_frame(fr[i], [S["Fs"][i]]))) for i in range(3)]
    tb, tc = Lb.groupby("ticker")["L"].mean(), Lc.groupby("ticker")["L"].mean()
    return {"mb": Q.m17(Lb), "mc": Q.m17(Lc), "e": Q.eff(Q.m17(Lc), Q.m17(Lb)), "years": {int(y): Q.eff(yc[y], yb[y]) for y in yb.index},
            "seeds": seeds, "tick": {t: Q.eff(tc[t], tb[t]) for t in tb.index}, "nb": int((tc < tb).sum()), "p": Q.dm_p1(Lb, Lc)}


def mode_reads() -> bool:
    S = C.setup()
    P = S["P"]
    C.t19_raw(P)
    allowed = {str(Q.FEATURES), *(Q.DEV.format(s=s) for s in Q.SEEDS), *(Q.T19.format(s=s) for s in Q.SEEDS)}
    bad = [p for p in Q.READS if p not in allowed or BAD.search(p)]
    fr = S["fr"][0].tail(200).assign(tp=pd.Timestamp("2022-01-03"))
    try:
        Q.guard(fr)
        caught = False
    except Q.Leak:
        caught = True
    mx = max(pd.to_datetime(f["tp"]).max() for f in S["fr"])
    print(f"чтений {len(Q.READS)}; вне списка/запрещённых: {bad}; отказ на t⁺ 2022-01-03: {caught}; max t⁺ dev {mx.date()}; max дата панели {P['date'].max().date()}")
    return not bad and caught and mx <= Q.CUT


def mode_base() -> bool:
    S = C.setup()
    raw = C.t19_raw(S["P"])
    fz = C.frozen_all(raw, S["A"])
    # база теста: те же F зерна, КЛ1 заморожен
    L = C.test_losses(fz, "F")
    rows = [row("М17 dev GF175 (decisions_LG5.json)", 0.3693627561804216, Q.m17(S["Lb"]), 1e-9),
            row("М17 dev GF175 (BAZA.csv)", float(pd.read_csv(C.AUTH / "BAZA.csv")["М17 dev GF175"].iloc[0]), Q.m17(S["Lb"]), TOL["m17"]),
            row("тест 2019 GF175, КЛ1 заморожен (T19.md 0,404545)", 0.404545, Q.m17(L), TOL["t19"]),
            row("КЛ1 заморожен, зерно 42", 1.3246, round(fz[0]["c"], 4), 1e-4), row("КЛ1 заморожен, зерно 43", 1.3231, round(fz[1]["c"], 4), 1e-4),
            row("КЛ1 заморожен, зерно 44", 1.3236, round(fz[2]["c"], 4), 1e-4)]
    return show(rows, "SVERKA_BAZA.csv")


def mode_step() -> bool:
    S = C.setup()
    n = step_numbers(S)
    a, ay, at = C.author("STUPENI.csv").iloc[0], C.author("GODY_RISK.csv"), C.author("BUMAGI.csv")
    rows = [row("М17 dev база", float(a["М17 база"]), n["mb"], TOL["m17"]), row("М17 dev ступень", float(a["М17 dev"]), n["mc"], TOL["m17"]),
            row("эффект dev, %", float(a["эффект dev, %"]), n["e"], TOL["eff"])]
    rows += [row(f"зерно {s}, %", float(a[f"зерно {s}, %"]), v, TOL["eff"]) for s, v in zip(Q.SEEDS, n["seeds"])]
    rows += [row(f"год {y}, %", float(a[f"год {y}, %"]), v, TOL["eff"]) for y, v in n["years"].items()]
    rows += [row("бумаг лучше базы из 17", float(a["бумаг лучше из 17"]), float(n["nb"]), 0.0), row("p DM (односторонний)", float(a["p DM"]), n["p"], TOL["p"])]
    rows += [row(f"бумага {t}, %", float(at.loc[at["бумага"] == t, "эффект, %"].iloc[0]), v, TOL["eff"]) for t, v in n["tick"].items()]
    ok = show(rows, "SVERKA_DEV.csv")
    # ансамбль (геометрическое среднее зёрен) — справочно: потеря строки от среднего ln по зёрнам
    fr = S["fr"]
    ens = lambda X: np.exp(np.mean([np.log(x) for x in X], axis=0))  # noqa: E731
    Lb, Lc = Q.loss_frame(fr[0], [ens(S["Fs"])]), Q.loss_frame(fr[0], [ens(S["Gs"])])
    print(f"справочно, ансамбль (геом. среднее 3 зёрен до оценки): М17 база {Q.m17(Lb):.6f}, ступень {Q.m17(Lc):.6f}, эффект {Q.eff(Q.m17(Lc), Q.m17(Lb)):+.3f} %")
    print(f"w по строкам: среднее {np.mean([w.mean() for w in S['Ws']]):.3f}; доля w = 0,5: {np.mean([(w == 0.5).mean() for w in S['Ws']]):.3f}")
    print(f"средний |ln G/F| {np.mean([np.abs(np.log(g / f)).mean() for g, f in zip(S['Gs'], S['Fs'])]):.4f}; "
          f"дрейф среднего ln по дате {max(np.abs(np.bincount(S['fr'][0]['date'].factorize()[0], np.log(g / f)) / np.bincount(S['fr'][0]['date'].factorize()[0])).max() for g, f in zip(S['Gs'], S['Fs'])):.2e}")
    return ok


def mode_t19() -> bool:
    S = C.setup()
    raw = C.t19_raw(S["P"])
    fz = C.frozen_all(raw, S["A"])
    Lb, Lc = C.test_losses(fz, "F"), C.test_losses(fz, "G")
    a = C.author("STUPENI.csv").iloc[0]
    rows = [row("тест 2019 замороженный, ступень (0,386889)", float(a["тест 2019 заморожен"]), Q.m17(Lc), TOL["t19"]),
            row("тест 2019, база", 0.404545, Q.m17(Lb), TOL["t19"])]
    tail, mt = C.tail_masks(Lb)
    for nm, key, m in (("снято головой", "тест: снято, головы", ~tail), ("снято хвостом MTLR", "тест: снято, хвоста MTLR", tail & mt), ("снято хвостом прочих", "тест: снято, хвоста прочих", tail & ~mt)):
        rows.append(row(nm, float(a[key]), C.contrib(Lb, m) - C.contrib(Lc, m), TOL["t19"]))
    w = np.array([np.unique(r["w"][r["isT"]]) for r in fz]).ravel()
    npairs = [np.unique(r["npairs"][r["isT"]]) for r in fz]
    brute = [int(((pd.to_datetime(r["z"]["tp"]) <= Q.DSTAR) & (r["z"]["y"] > 0)).sum()) for r in fz]
    rows.append(row("w на 2019 (все зёрна = 0,5)", 0.5, float(w.mean()) if len(w) == 3 and (w == w[0]).all() else float("nan"), 0.0))
    rows.append(row("закрытых пар у строк 2019 = на 2018-12-31 (брутфорс)", float(brute[0]), float(npairs[0][0]) if all(len(n) == 1 for n in npairs) else float("nan"), 0.0))
    print(f"w по зёрнам {w}; пар {[int(n[0]) for n in npairs]}; брутфорс {brute}; строк теста {len(Lb)}")
    return show(rows, "SVERKA_T19.csv")


# ---- PIT ------------------------------------------------------------------------------------------------------------------------------------
def scramble_future(P: pd.DataFrame, d0: pd.Timestamp, k: float = 1000.0) -> pd.DataFrame:
    """Панель с будущим после d0: RV × k и в обратном порядке по времени (по бумаге)."""
    out = []
    for t, g in P.groupby("ticker", sort=False):
        g = g.copy()
        m = (g["date"] > d0).to_numpy()
        g.loc[m, "rv"] = g.loc[m, "rv"].to_numpy()[::-1] * k
        out.append(g)
    return pd.concat(out, ignore_index=True)


def pipeline(Pn: pd.DataFrame, frs: list, y_from_panel: bool, lead: int = 0, closure: str = "tp"):
    """Полный счёт ступени на данных (панель Pn, кадры frs: date, ticker, tp, f, y). y_from_panel — цели берутся из панели Pn по (бумага, t⁺)."""
    A = Q.anchor_col(Pn[["date", "ticker", "rv"]], lead=lead)
    outs = []
    fr0 = None
    for fr in frs:
        if y_from_panel:
            m = fr[["ticker", "tp"]].merge(Pn[["ticker", "date", "rv"]].rename(columns={"date": "tp", "rv": "yy"}), on=["ticker", "tp"], how="left")
            fr = fr.assign(y=m["yy"].to_numpy())
        fr0 = fr if fr0 is None else fr0
        outs.append(fr)
    la = Q.la_of(outs[0], A)
    return Q.run_dev(outs, la, closure=closure), la


def truncated(S: dict, d0: pd.Timestamp) -> tuple:
    P2 = S["P"][S["P"]["date"] <= d0]
    frs = []
    for fr in S["fr"]:
        t = fr[fr["date"] <= d0].copy()
        t["y"] = np.where(pd.to_datetime(t["tp"]) > d0, np.nan, t["y"])
        frs.append(t.reset_index(drop=True))
    return P2, frs


def pit_dates(S: dict, n: int = 48) -> list:
    ud = np.sort(S["fr"][0]["date"].unique())
    idx = np.linspace(300, len(ud) - 1, n).astype(int)
    extra = [pd.Timestamp("2019-06-28"), pd.Timestamp("2019-12-24"), pd.Timestamp("2020-03-16")]
    return sorted(set(pd.to_datetime(ud[idx]).tolist() + extra))


def compare_prefix(S: dict, base: tuple, res: tuple, d0: pd.Timestamp) -> float:
    """max |Δ| по ln F, ln G, w строк d ≤ d0: полный счёт той же версии (base = (Fs, Gs, Ws)) против счёта на усечённых / испорченных входах."""
    (Fs, Gs, Ws), _ = res
    F0s, G0s, W0s = base
    m = (S["fr"][0]["date"] <= d0).to_numpy()
    cut = lambda x: x[m] if len(x) == len(m) else x  # noqa: E731  (усечённый счёт уже содержит только d ≤ d0)
    return max(max(float(np.abs(np.log(cut(g)) - np.log(G0[m])).max()), float(np.abs(np.log(cut(f)) - np.log(F0[m])).max()), float(np.abs(cut(w) - W0[m]).max()))
               for g, f, w, G0, F0, W0 in zip(Gs, Fs, Ws, G0s, F0s, W0s))


def mode_pit() -> bool:
    S = C.setup()
    ds = pit_dates(S)
    rows = []
    honest = (S["Fs"], S["Gs"], S["Ws"])
    mut_lead = pipeline(S["P"], S["fr"], False, lead=5)[0]  # мутант якоря: окно заканчивается днём d + 5 сессий (t⁺), полный счёт
    mut_close = pipeline(S["P"], S["fr"], False, closure="d")[0]  # мутант закрытия: пара закрыта по дате d, полный счёт
    for d0 in ds:
        P2, frs = truncated(S, d0)
        Pc = scramble_future(S["P"], d0)
        frc = [f.assign(f=np.where(f["date"] > d0, f["f"] * 3.0, f["f"])) for f in S["fr"]]
        r1 = compare_prefix(S, honest, pipeline(P2, frs, False), d0)
        r2 = compare_prefix(S, honest, pipeline(Pc, frc, True), d0)
        r3 = compare_prefix(S, mut_lead, pipeline(P2, frs, False, lead=5), d0)
        r5 = compare_prefix(S, mut_lead, pipeline(Pc, frc, True, lead=5), d0)
        r4 = compare_prefix(S, mut_close, pipeline(P2, frs, False, closure="d"), d0)
        r6 = compare_prefix(S, mut_close, pipeline(Pc, frc, True, closure="d"), d0)
        rows.append({"d0": d0.date(), "усечение входов": r1, "переворот будущего ×1000": r2, "мутант якоря +5 (усечение)": r3, "мутант якоря +5 (переворот)": r5,
                     "мутант закрытия по d (усечение)": r4, "мутант закрытия по d (переворот)": r6})
    df = pd.DataFrame(rows)
    df.to_csv(C.OUTD / "PIT_USECHENIE.csv", index=False, float_format="%.6g")
    mx = df.drop(columns="d0").max()
    print(f"дат усечения: {len(df)}\n{mx.to_string()}")
    print("мутанты: на скольких датах Δ > 0:", {c: int((df[c] > 0).sum()) for c in df.columns[3:]})
    ok = mx["усечение входов"] == 0 and mx["переворот будущего ×1000"] == 0 and len(df) >= 40
    # замороженный 2019: порча целей с t⁺ > 2018-12-31 (×1000, обратный порядок) не меняет w, КЛ1, число пар и G строк теста
    raw = C.t19_raw(S["P"])
    fz0 = C.frozen_all(raw, S["A"])
    bad = []
    for kk in (1000.0, 0.001):
        rc = []
        for d in raw:
            m = (pd.to_datetime(d["tp"]) > Q.DSTAR).to_numpy()
            y = d["y"].to_numpy(float).copy()
            y[m] = y[m][::-1] * kk
            rc.append(d.assign(y=y))
        fzc = C.frozen_all(rc, S["A"])
        for a, b in zip(fz0, fzc):
            t = a["isT"]
            bad.append(max(float(np.abs(a["G"][t] - b["G"][t]).max()), float(np.abs(a["w"][t] - b["w"][t]).max()), abs(a["c"] - b["c"]), float(np.abs(a["npairs"][t] - b["npairs"][t]).max())))
    print(f"замороженный тест 2019: порча целей t⁺ > 2018-12-31 (×1000 и ×0,001, обратный порядок): max |Δ| по G, w, КЛ1, числу пар = {max(bad):.2e}")
    A2 = Q.anchor_col(S["P"][S["P"]["date"] <= pd.Timestamp("2019-12-30")][["date", "ticker", "rv"]])  # якоря только по панели ≤ 2019-12-30 (протокол T19)
    fz2 = C.frozen_all(raw, A2)
    dA = max(float(np.abs(a["G"][a["isT"]] - b["G"][b["isT"]]).max()) for a, b in zip(fz0, fz2))
    print(f"замороженный тест 2019: якоря по панели ≤ 2019-12-30 вместо ≤ 2021-12-30: max |Δ G| = {dA:.2e}")
    bad.append(dA)
    # брутфорс закрытых пар и PIT-выбора по маске для 30 дат (медленный путь)
    fr = S["fr"][0]
    F = S["Fs"][0]
    la = S["la"]
    st = Q.Step(fr["date"], fr["tp"], fr["y"])
    C_fast = st.costs(F, la)
    rng = np.random.default_rng(1)
    err = 0.0
    for k in rng.choice(len(st.ud), 30, replace=False):
        d = st.ud[k]
        closed = (fr["tp"].to_numpy("datetime64[ns]") <= d) & st.ok
        c_slow = [float(Q.qlike(st.y1[closed], Q.xs(F, la, v, st.codes, st.k)[closed]).sum()) for v in Q.GW]
        err = max(err, float(np.abs(np.array(c_slow) - C_fast[k]).max() / max(1.0, np.abs(c_slow).max())))
        assert int(closed.sum()) == int(st.npairs_d[k])
    print(f"брутфорс (маска tp ≤ d) против накопленных сумм на 30 датах: max относительное расхождение {err:.2e}")
    return ok and max(bad) == 0.0 and err < 1e-9


# ---- правило (i)–(vii) ------------------------------------------------------------------------------------------------------------------
def effect_of(S: dict, la_alt, F_list=None, grid=Q.GW) -> tuple:
    """Эффект dev (%) и кадры потерь ступени с якорем la_alt; F и Step считаются заново по зёрнам."""
    Fs, Gs, Ws = Q.run_dev(S["fr"], la_alt)
    Lc = Q.loss_frame(S["fr"][0], Gs)
    return Q.eff(Q.m17(Lc), Q.m17(S["Lb"])), Lc, Gs, Ws


def neighbor_la(fr: pd.DataFrame, A: pd.DataFrame) -> np.ndarray:
    W = A.pivot(index="date", columns="ticker", values="a").reindex(columns=list(Q.TICKERS))
    j = (np.array([Q.TICKERS.index(t) for t in fr["ticker"]]) + 1) % 17
    return W.to_numpy()[W.index.get_indexer(fr["date"]), j]


def shifted_A(A: pd.DataFrame, lag: int = 252) -> pd.DataFrame:
    B = A.sort_values(["ticker", "date"]).reset_index(drop=True)
    B["a"] = B.groupby("ticker", sort=False)["a"].shift(lag)
    return B


def mode_rule() -> bool:
    S = C.setup()
    n = step_numbers(S)
    Lb, Lc = S["Lb"], S["Lc"]
    tailb = ((Lb["date"].dt.year == 2019) & (pd.to_datetime(Lb["tp"]) > pd.Timestamp("2019-12-31"))).to_numpy()
    assert int(tailb.sum()) == 85
    e_tail = Q.eff(Q.m17(Lc[~tailb]), Q.m17(Lb[~tailb]))
    m16 = lambda L: float(L[L["ticker"] != "MTLR"].groupby("ticker")["L"].mean().mean())  # noqa: E731
    e_mt = Q.eff(m16(Lc), m16(Lb))
    ctrl = {"перестановка": effect_of(S, neighbor_la(S["fr"][0], S["A"]))[0], "сдвиг на 252": effect_of(S, C.Q.la_of(S["fr"][0], shifted_A(S["A"])))[0],
            "без якоря": effect_of(S, np.zeros(len(S["la"])))[0]}
    e = n["e"]
    yrs = n["years"]
    cond = {"(i) эффект ≥ 0,5 %": e >= 0.5, "(ii) ≥ 3 лет и худший ≥ −2 %": sum(v > 0 for v in yrs.values()) >= 3 and min(yrs.values()) >= -2.0,
            "(iii) ≥ 10 бумаг": n["nb"] >= 10, "(iv) p DM < 0,10": n["p"] < 0.10, "(v) плюс на каждом зерне": all(s > 0 for s in n["seeds"]),
            "(vi) без хвоста ≥ 0 и без MTLR ≥ 0": e_tail >= 0 and e_mt >= 0, "(vii) контроли < ½ эффекта": all(v < 0.5 * e for v in ctrl.values())}
    for k, v in cond.items():
        print(f"{k}: {'да' if v else 'НЕТ'}")
    print(f"эффект {e:.4f} %; лет лучше {sum(v > 0 for v in yrs.values())}/5, худший год {min(yrs.values()):.4f} % (запас {min(yrs.values()) + 2:.4f} п. п.); "
          f"бумаг {n['nb']} (запас {n['nb'] - 10}); p DM {n['p']:.5f}; без хвоста {e_tail:.4f} %; без MTLR {e_mt:.4f} %")
    print(f"контроли, %: {({k: round(v, 4) for k, v in ctrl.items()})}; порог ½ эффекта {0.5 * e:.4f}; запас (vii) по худшему контролю {0.5 * e - max(ctrl.values()):.4f} п. п.")
    pd.DataFrame([{"условие": k, "выполнено": v} for k, v in cond.items()]).to_csv(C.OUTD / "PRAVILO_I_VII.csv", index=False)
    C.save_json("rule.json", {"e": e, "e_tail": e_tail, "e_mt": e_mt, "ctrl": ctrl, "years": yrs, "nb": n["nb"], "p": n["p"]})
    return all(cond.values())


MODES = {"--reads": mode_reads, "--base": mode_base, "--step": mode_step, "--t19": mode_t19, "--pit": mode_pit, "--rule": mode_rule}

if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else ""
    if a in MODES:
        ok = MODES[a]()
        print("РЕЗУЛЬТАТ", a, "ok" if ok else "НЕ СОВПАЛО")
        sys.exit(0 if ok else 1)
    import prov2
    sys.exit(prov2.run(a))
