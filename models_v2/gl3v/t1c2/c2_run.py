"""T1 цикл 2: запуск (dev). python3 -m models_v2.gl3v.t1c2.c2_run --reg | --all
--reg — регистрация всех id фазы А (81 пара) одной пачкой ДО расчёта; --all — фазы А, Б, В: таблицы в docs/otchety/gl3v/T1/C2/."""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t1 import engine, rules
from models_v2.gl3v.t1c2 import c2_cycle as C, c2_engine, c2_runner as R, c2_spec as S

warnings.filterwarnings("ignore", message=".*matmul.*")
MCOLS = ["Qa", "Qb", "delta", "better_years", "worst_pct", "ticker_better", "p1"]
YEARS_NAMES = ["K0", "B0", "K1r", "K1m", "B0m", "K7a", "K4-R1", "K4-R2", "K4-R3", "K4-R5", "K4-EW2", "K4-EW4", "K6x0", "K6a", "K6e", "K6c", "K6d", "C-K3a-PIT", "D-K3c-B0"]


def met(L, base, alt, h, **tag) -> dict:
    m = rules.metrics(L, base, alt, h)
    return {**tag, "h": h, "base": base, "alt": alt, **{k: m[k] for k in MCOLS}}


def k6_data() -> pd.DataFrame:
    """Данные о блоке скачков по годам (dev-панель после заполнения медианой): доля J>0, доля значимых дней BNS, средняя доля J/RV,
    корреляция ln(J+ε) с ln RV_t; строка 'до 2017' — даты 2014–2016 (обучение шага 2017)."""
    p, s = engine.panel("dev"), c2_engine.shares("dev")
    d = p.assign(s=s, eps=np.log(p["jump"] + S.EPS_J), lr=np.log(p["rv"]), share=p["jump"] / p["rv"])
    rows = []
    for name, m in [("до 2017", d["date"] < "2017-01-01")] + [(str(y), d["date"].dt.year == y) for y in range(2017, 2022)]:
        x = d[m]
        rows.append({"период": name, "n": len(x), "доля J>0": float((x["jump"] > 0).mean()), "доля значимых дней BNS": float((x["s"] > 0).mean()),
                     "средняя J/RV": float(x["share"].mean()), "corr ln(J+ε), ln RV_t": float(x["eps"].corr(x["lr"]))})
    return pd.DataFrame(rows)


def k7_diag() -> pd.DataFrame:
    """Почему K7a хуже МНК вне выборки: по шагам Y и h — сумма наклонов RV-блока, доля крайних прогнозов, QLIKE на обучении и на тесте (МНК и QLIKE-оценка).
    Читает тот же dev, те же cfg, что ряд K7a; новых конфигураций не создаёт."""
    from models_v2.gl3v.common import data, wf
    from models_v2.gl3v.t1 import fit
    from models_v2.gl3v.t1c2 import c2_feat, c2_fit
    p = engine.panel("dev")
    X, ok = c2_feat.build(p, S.cfg_of("K7", "K7a"))
    tk = p["ticker"].to_numpy()
    ql = lambda y, f: float(np.mean(y / np.exp(f) - np.log(y / np.exp(f)) - 1))
    rows = []
    for h in R.H3:
        pr = data.pairs(p, h)
        for Y in wf.STEPS["dev"]:
            st = wf.split(pr, Y, 0, "diss", "Y", None, 0)
            tr, te = st.train[ok[st.train]], st.test
            yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
            mo, mq = fit.fit(X[tr], yt, tk[tr], "fe"), c2_fit.fit_qlike(X[tr], yt, tk[tr])
            r = {"h": h, "step": Y, "n_train": len(tr), "iters_newton": mq["iters"]}
            for nm, m in (("ols", mo), ("qlike", mq)):
                ftr, fte = fit.predict(m, X[tr], tk[tr]), fit.predict(m, X[te], tk[te])
                r.update({f"sum_slopes_rv_{nm}": float(m["pool"][0][:3].sum()), f"qlike_train_{nm}": ql(pr.loc[tr, "y"].to_numpy(), ftr),
                          f"qlike_test_{nm}": ql(pr.loc[te, "y"].to_numpy(), fte), f"max_lnf_test_{nm}": float(fte.max())})
            rows.append(r)
    return pd.DataFrame(rows)


def per_h(h: int) -> dict:
    fa = C.frames_a(h)
    tab, chosen, L, cd = C.stage_a(h, fa)
    chain, on, f2, f2id = C.phase_b(h, chosen, cd, fa)
    dg = C.diag_f2(h, on, f2, fa)
    out = {"tab": tab, "chosen": chosen, "chain": chain, "on": on}
    ctr = [{"control": "C-K3a-PIT", "serves": "K7a", "h": h, "delta_ctrl": cd["K7a"], "delta_effect": float(tab[tab.variant == "K7a"]["delta"].iloc[0])}]
    ctr += [{"control": f"C-K4-R{k}", "serves": f"K4-R{k}", "h": h, "delta_ctrl": cd[f"K4-R{k}"],
             "delta_effect": float(tab[tab.variant == f"K4-R{k}"]["delta"].iloc[0])} for k in (1, 2, 3, 5)]
    ctr += [{"control": f"C-K6{v}-sh", "serves": f"K6{v}", "h": h, "delta_ctrl": cd[f"K6{v}"], "delta_effect": float(tab[tab.variant == f"K6{v}"]["delta"].iloc[0])} for v in "aecd"]
    out["ctrl"] = pd.DataFrame(ctr)
    out["k1"] = pd.DataFrame([met(L, "K0", "K1r", h), met(L, "K0", "K1m", h), met(L, "K0", "B0", h), met(L, "K0", "B0m", h), met(L, "B0", "B0m", h)])
    k3 = [met(L, "B0", "D-K3c-B0", h), met(L, "B0", "C-K3a-PIT", h), met(L, "C-K3a-PIT", "D-K3c-B0", h), met(L, "B0", "K7a", h), met(L, "C-K3a-PIT", "K7a", h)]
    if on:
        L2 = rules.losses({"F2": dg["F2"], "D": dg["D-K3c-F2"], "C": dg["C-K3a-PIT-F2"]})
        k3 += [{**met(L2, "F2", "D", h), "base": "F2", "alt": "D-K3c-F2"}, {**met(L2, "F2", "C", h), "base": "F2", "alt": "C-K3a-PIT-F2"},
               {**met(L2, "C", "D", h), "base": "C-K3a-PIT-F2", "alt": "D-K3c-F2"}]
    out["k3"] = pd.DataFrame(k3)
    out["k6"] = pd.DataFrame([met(L, "B0", n, h) for n in ("K6x0", "K6a", "K6e", "K6c", "K6d")])
    out["years"] = C.table_years(L, YEARS_NAMES, h)
    Lf = rules.losses({"K0": fa["K0"], "B0": fa["B0"], "FINAL2": f2})
    out["years_final"] = C.table_years(Lf, ["K0", "B0", "FINAL2"], h)
    tk = evalq.by_ticker(L, ["K0", "B0", "K7a"]).join(evalq.by_ticker(Lf, ["FINAL2"]))
    out["tick"] = tk.assign(h=h).rename_axis("ticker").reset_index()
    return out


def main(argv: list) -> int:
    C.DOCS.mkdir(parents=True, exist_ok=True)
    if "--reg" in argv:
        n = R.register_all(C.all_items())
        print("зарегистрировано новых пар:", n)
    if "--all" in argv:
        res = {h: per_h(h) for h in R.H3}
        cat = lambda key: pd.concat([r[key] for r in res.values()], ignore_index=True)
        cat("tab").to_csv(C.DOCS / "phaseA_stages.csv", index=False)
        cat("chain").to_csv(C.DOCS / "phaseB_chain.csv", index=False)
        for key, name in (("ctrl", "controls"), ("k1", "k1_rule"), ("k3", "k3_diag"), ("k6", "k6diag"), ("years", "years"), ("years_final", "years_final"), ("tick", "tickers")):
            cat(key).to_csv(C.DOCS / f"{name}.csv", index=False)
        k6_data().to_csv(C.DOCS / "k6_data.csv", index=False)
        k7_diag().to_csv(C.DOCS / "k7_diag.csv", index=False)
        (C.DOCS / "phaseA_chosen.json").write_text(json.dumps({h: r["chosen"] for h, r in res.items()}, indent=1))
        print(json.dumps({h: {"chosen": r["chosen"], "final2": r["on"]} for h, r in res.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
