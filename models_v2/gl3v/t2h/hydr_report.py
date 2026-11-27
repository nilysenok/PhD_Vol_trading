"""Р3-T2H: `T2/HYDR/HYDR.md` — чувствительность h = 22 к исключению HYDR (только анализ; новый критерий не вводится, Ж-313 п. 7).
`--write` — пересборка из сохранённых рядов и переобучение шага 2022 для важности признаков (CSV сохраняется); `--check` — пересборка по сохранённому CSV и сверка, ничего не пишет."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from models_v2.gl3v.t2h import hydr, hydr_text as X
from models_v2.gl3v.t2h.hydr_text import f

DOC = Path(__file__).resolve().parents[3] / "docs/otchety/gl3v/T2/HYDR"
MD, FEAT = DOC / "HYDR.md", DOC / "HYDR_FEAT.csv"
H = 22


def tab(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def models_rows(R: dict) -> tuple:
    rows, sh = [], {}
    for key, lab, goal in hydr.models():
        r = R[key]
        q = hydr.per_ticker(r)
        lt = hydr.loto(q, goal)
        c = hydr.contrib(r, hydr.window_group(r))
        sh[key] = {"lt": lt, "win": float(c.loc[hydr.SHOCK_LABEL, "share"])}
        rows.append([lab, f(lt["m17"]), f(lt["hydr"]), f"{lt['rank']} из 17", f(q.drop(hydr.T).median()), f(lt["loto_hydr"]), f(lt["shift_hydr"]),
                     X.pc(lt["shift_hydr"] / lt["m17"], 2), f(goal, 3), f(lt["margin"]), ", ".join(lt["cross"]) if lt["n_cross"] < 4 else f"{lt['n_cross']} из 17"])
    h = ["ряд h = 22", "М17 full", "Q HYDR", "место HYDR", "медиана 16", "М17 без HYDR", "сдвиг", "сдвиг, % М17", "цель", "запас до цели", "исключение каких бумаг переводит через цель"]
    return tab(h, rows), sh


def decomp(r: pd.DataFrame) -> tuple:
    y, w = hydr.contrib(r, r["year"]), hydr.contrib(r, hydr.window_group(r))
    cols = ["вклад HYDR (сумма потерь бумаги)", "среднее 17 бумаг", "вклад в сдвиг", "доля сдвига, %"]
    row = lambda i, x: [i, f(x.c_hydr), f(x.c_mean17), f(x.delta, 5), f(x.share * 100, 1)]  # noqa: E731
    t = tab(["год даты прогноза"] + cols, [row(i, x) for i, x in y.iterrows()]) + "\n\nПо окнам даты прогноза:\n\n" + tab(["окно"] + cols, [row(i, x) for i, x in w.iterrows()])
    return t, y, w


def shock_rows(r: pd.DataFrame) -> tuple:
    s = hydr.shock(r)
    o = s.drop(hydr.T)
    names = (("сдвиг цели ln(RV_{t+22}/rv_m0)", "tgt"), ("сдвиг прогноза ln(F/rv_m0)", "fc"), ("ошибка e = ln(RV/F)", "e"), ("средняя потеря QLIKE", "L"))
    rows = [[n, f(s.loc[hydr.T, c], 3), f(o[c].median(), 3), f(o[c].min(), 3), f(o[c].max(), 3), int((o[c] < s.loc[hydr.T, c]).sum()) + 1] for n, c in names]
    return tab(["даты прогноза янв.–фев. 2022", "HYDR", "медиана 16", "мин. 16", "макс. 16", "место HYDR по возрастанию"], rows), s, o


def level_rows(ls: pd.DataFrame) -> str:
    names = (("средняя ошибка e", "e"), ("ex post множитель c* = среднее RV/F", "c"), ("потеря", "L"), ("потеря с c* (без уровня)", "Ls"), ("доля потери на уровне", "level_share"))
    return tab(["показатель", "HYDR", "медиана 16"], [[n, f(ls.loc[hydr.T, c], 3), f(ls.drop(hydr.T)[c].median(), 3)] for n, c in names])


def load_feat() -> tuple:
    d = pd.read_csv(FEAT, index_col=0)
    return d[d["kind"] == "top"].drop(columns="kind"), d[d["kind"] == "meta"]["gain"]


def save_feat(res: dict) -> None:
    top = pd.DataFrame({"gain": res["imp"], "z_hydr": res["z_hydr"], "z_others": res["z_others"], "kind": "top"})
    meta = pd.DataFrame({"gain": {"n_trees": res["n_trees"], "n_used": res["n_used"], "n_features": res["n_features"],
                                  "gain_market_wide": res["gain_market_wide"], "n_market_wide": res["n_market_wide"], "cpi_train_max": res["cpi_train_max"],
                                  "cpi_test_min": res["cpi_test_min"], "cpi_test_in_range": res["cpi_test_in_range"]}, "kind": "meta"})
    pd.concat([top, meta]).to_csv(FEAT)


def numbers(R: dict, sh: dict, y: pd.DataFrame, w: pd.DataFrame, s: pd.DataFrame, o: pd.DataFrame, ls: pd.DataFrame, meta: pd.Series, ft: pd.DataFrame) -> dict:
    r, lt = R["t2"], sh["t2"]["lt"]
    q = hydr.per_ticker(r)
    tr = hydr.trees()
    flat = [v for vs in tr.values() for v in vs]
    cap = max(flat)
    dec = hydr.decisions_h22()
    lv = hydr.loto_values(q)
    pcts = [x["lt"]["shift_hydr"] / x["lt"]["m17"] for x in sh.values()]
    return {**lt, "q_med": float(q.drop(hydr.T).median()), "shift": lt["shift_hydr"], "n_cross": lt["n_cross"], "cross": lt["cross"], "loto_max_other": float(lv.drop(hydr.T).max()),
            "n_rank1": sum(x["lt"]["rank"] == 1 for x in sh.values()), "n_models": len(sh), "shift_pct_min": min(pcts), "shift_pct_max": max(pcts),
            "crisis_share": "; ".join(f"{lab} {X.pc(sh[k]['win'], 0)}" for k, lab, _ in hydr.models()), "n_dates": int(r["date"].between(*hydr.SHOCK_D).sum() / 17),
            "rows_share": float(r["date"].between(*hydr.SHOCK_D).mean()), "sh_win": float(w.loc[hydr.SHOCK_LABEL, "share"]), "sh_2022": float(y.loc[2022, "share"]),
            "sh_2020": float(y.loc[2020, "share"]), "tgt_h": s.loc[hydr.T, "tgt"], "tgt_o": o["tgt"].median(), "fc_h": s.loc[hydr.T, "fc"], "fc_o": o["fc"].median(),
            "e_h": s.loc[hydr.T, "e"], "e_o": o["e"].median(), "ls_rank": int(ls["level_share"].rank()[hydr.T]), "ls_med": float(ls.drop(hydr.T)["level_share"].median()),
            "ls_h": float(ls.loc[hydr.T, "level_share"]), "gap_L": float(ls.drop(hydr.T)["L"].median() - ls.loc[hydr.T, "L"]),
            "gap_level": float((ls.drop(hydr.T)["L"].median() - ls.loc[hydr.T, "L"]) - (ls.drop(hydr.T)["Ls"].median() - ls.loc[hydr.T, "Ls"])), "n_trees": int(meta["n_trees"]), "n_used": int(meta["n_used"]), "n_features": int(meta["n_features"]),
            "gain_mw": float(meta["gain_market_wide"]), "n_mw": int(meta["n_market_wide"]), "z_cpi": float(ft.loc["cpi_ru", "z_hydr"]), "cpi_max": float(meta["cpi_train_max"]), "cpi_min_test": float(meta["cpi_test_min"]),
            "cpi_in": float(meta["cpi_test_in_range"]), "tree_cap": cap,
            "n_cap": sum(v == cap for v in flat), "n_steps": len(flat), "short": ", ".join(str(yr) for yr, vs in tr.items() if max(vs) <= 2), "kb_p": dec["kb_p"],
            "kv_gain_pct": dec["kv_gain_pct"], "m17_kv": float(hydr.per_ticker(R["T2U.Kv"]).mean())}


def build() -> str:
    R = {k: hydr.rows(k, H) for k, _, _ in hydr.models()}
    t_models, sh = models_rows(R)
    t_dec, y, w = decomp(R["t2"])
    t_sh, s, o = shock_rows(R["t2"])
    ls = hydr.level_shape("t2", H)
    ft, meta = load_feat()
    N = numbers(R, sh, y, w, s, o, ls, meta, ft)
    ftab = tab(["признак", "доля gain", "z HYDR (янв.–фев. 2022)", "z среднее 16 бумаг"], [[i, f(x.gain, 3), f(x.z_hydr, 2), f(x.z_others, 2)] for i, x in ft.iterrows()])
    ttab = tab(["шаг (год)"] + list(map(str, hydr.trees())), [["деревья, зёрна 42/43/44"] + ["/".join(map(str, v)) for v in hydr.trees().values()]])
    return "\n\n".join([X.head(), X.sec1(N), X.sec2(N, t_models), X.sec3(N, t_dec), X.sec4(N, t_sh), X.sec5(N, level_rows(ls)), X.sec6(N, ftab), X.sec7(N, ttab), X.sec8(N)]) + "\n"


def main() -> int:
    if sys.argv[1:] == ["--write"]:
        from models_v2.gl3v.t2h import hydr_feat
        DOC.mkdir(parents=True, exist_ok=True)
        save_feat(hydr_feat.run())
        MD.write_text(build(), encoding="utf-8")
        return 0
    if sys.argv[1:] == ["--rebuild"]:  # текст и таблицы заново из рядов и сохранённого HYDR_FEAT.csv, без переобучения
        MD.write_text(build(), encoding="utf-8")
        return 0
    if sys.argv[1:] == ["--check"]:
        ok = MD.read_text(encoding="utf-8") == build()
        print("OK" if ok else "РАСХОЖДЕНИЕ")
        return 0 if ok else 1
    raise SystemExit("--write | --check")


if __name__ == "__main__":
    raise SystemExit(main())
