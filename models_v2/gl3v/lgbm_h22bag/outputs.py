"""Режимы --base, --table, --check листа В17-BAG: воспроизведение баз, таблицы (а)–(г) и П10, запись и сверка с записанным (--check ничего не пишет)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22bag import define as DF, score as SC, store
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22n import ens, panel

DOC = store.REPO / "docs/plany/lgbm/gipotezy_h22_r10"
FMT = "%.6f"
FILES = ("BAG_A_odinochnye.csv", "BAG_B_sravnenie.csv", "BAG_VERDICT.csv", "BAG_TICKERS.csv", "BAG_META.csv")


def base(root) -> int:
    b = SC.base_line(SC.build_world(root))
    ok = abs(b["m17_ensk"] - SC.M17_ENSK) < SC.TOL and abs(b["m17_ensk1"] - SC.M17_ENSK1) < SC.TOL and b["dlnf_ens"] == 0.0 and b["dlnf_k1"] == 0.0
    print(f"base: М17 ENS.K = {b['m17_ensk']:.6f} (ожидается {SC.M17_ENSK}), ENSK1.K = {b['m17_ensk1']:.6f} (ожидается {SC.M17_ENSK1}); max |Δ ln F| слоёв листа к конвейеру: ENS {b['dlnf_ens']}, K1 {b['dlnf_k1']}")
    print("base: OK" if ok else "base: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def meta_table(root) -> pd.DataFrame:
    dsha, code, rows = panel.data_sha(root), store.code_sha(), []
    for (m, Y, s, b) in store.jobs():
        rows.append(json.loads(store.path_of(m, Y, s, b, store.key_of(m, Y, s, b, dsha, code), "json").read_text()))
    d = pd.DataFrame(rows)[["member", "year", "seed", "b", "n_fit_split", "n_use", "n_drop", "frac_drop", "n_trees", "wall_s", "max_tp_fit", "max_date_test", "n_test"]]
    return d.sort_values(["member", "year", "seed", "b"]).reset_index(drop=True)


def compute(root) -> dict:
    """Все таблицы по готовым 480 обучениям (нет хотя бы одного — отказ в `store.load_raw`)."""
    w = SC.build_world(root)
    D, S, e = w["D"], w["S"], w["e"]
    pr, _, _, _ = panel.build_matrix(root)
    keys, cache = SC.Keys(pr, D), {}
    A = SC.singles(root, w, keys, cache)
    SC.bag_series(root, w, keys, cache, "BAG", range(1, DF.B + 1), True)
    SC.bag_series(root, w, keys, cache, "BAGh1", range(1, 9))
    SC.bag_series(root, w, keys, cache, "BAGh2", range(9, 17))
    S["BAGK1.ALL"] = layer.apply(S["BAG.ALL"], w["g2"])
    for s in SC.SEEDS:
        S[f"BAGK1.ALL.{s}"] = layer.apply(S[f"BAG.ALL.{s}"], w["g2"])
    mk, base_m17 = ens.masks(D), ens.own_m17(D, S["ENS.ALL"])
    rows = []
    for label, key in (("ENS.K", "ENS.ALL"), ("BAG", "BAG.ALL"), ("BAG b1-8", "BAGh1.ALL"), ("BAG b9-16", "BAGh2.ALL"), ("ENSK1.K", "ENSK1.ALL"), ("BAGK1", "BAGK1.ALL")):
        f = S[key]
        r = {"ряд": label, "M17_dev": ens.own_m17(D, f), **{f"M17_{Y}": SC.year_m17(D, f, Y) for Y in SC.YEARS}}
        ref = "ENSK1.ALL" if "K1" in label else "ENS.ALL"
        r |= {"эффект_к_базе_%": e.sub_eff(f, S[ref], np.ones(len(D), bool)), "без_2020_%": e.sub_eff(f, S[ref], mk["no2020"]), "без_2020-02…04_%": e.sub_eff(f, S[ref], mk["no2004"])}
        rows.append(r)
    B = pd.DataFrame(rows)
    mb = SC.met_row(D, S, "ENS.ALL", "BAG.ALL")
    mk1 = SC.met_row(D, S, "ENSK1.ALL", "BAGK1.ALL")
    medi = float(A["M17_dev"].median())
    t10 = SC.p10(float(B.loc[1, "M17_dev"]), medi, float(B.loc[2, "M17_dev"]), float(B.loc[3, "M17_dev"]), float(B.loc[1, "без_2020_%"]))
    return {"A": A, "B": B, "mb": mb, "mk1": mk1, "p10": t10, "medi": medi, "tick": SC.tickers_table(D, S["ENS.ALL"], S["BAG.ALL"]), "meta": meta_table(root), "S": S, "D": D, "base_m17": base_m17}


def verdict_table(R: dict) -> pd.DataFrame:
    mb, p = R["mb"], R["p10"]
    ok = lambda v: "да" if v else "нет"  # noqa: E731
    rows = [{"правило": "П10", "условие": "(1) М17 BAG ≤ медианы одиночных", "значение": f"{R['B'].loc[1, 'M17_dev']:.6f} против медианы {R['medi']:.6f}", "выполнено": ok(p["1_не_хуже_медианы"])},
            {"правило": "П10", "условие": "(2) |разность половин| ≤ 1 % М17", "значение": f"{p['разность_половин_%']:+.4f} %", "выполнено": ok(p["2_половины_≤1%"])},
            {"правило": "П10", "условие": "(3) без 2020 года не хуже ENS.K более чем на 1 %", "значение": f"{R['B'].loc[1, 'без_2020_%']:+.4f} %", "выполнено": ok(p["3_без_2020_≥-1%"])},
            {"правило": "П10", "условие": "(4) мутант-утечка ловится тестом", "значение": "tests/test_gl3v_lgbm_h22bag.py::test_mutant_*", "выполнено": "см. тест (G6)"}]
    cond = V.conditions({"gain_pct": mb["эффект_%"], "years_better": mb["лет_лучше"], "worst_year_pct": mb["худший_год_%"], "tickers_better": mb["бумаг_лучше"], "dm_nw_p1": mb["p_DM"],
                         "seeds_all_better": all(mb[f"зерно_{s}_%"] > 0 for s in SC.SEEDS)})
    vals = {"а": f"{mb['эффект_%']:+.4f} %", "б": f"{mb['лет_лучше']} лет, худший {mb['худший_год_%']:+.2f} %", "в": f"{mb['бумаг_лучше']} бумаг", "г": f"p {mb['p_DM']:.4f}", "д": " / ".join(f"{mb[f'зерно_{s}_%']:+.2f}" for s in SC.SEEDS)}
    rows += [{"правило": "R2 к ENS.K (справочно)", "условие": f"({k})", "значение": vals[k], "выполнено": ok(v)} for k, v in cond.items()]
    rows.append({"правило": "строка K1", "условие": "BAGK1 к ENSK1.K: эффект / без 2020 / лет лучше / бумаг / p DM", "значение": f"{R['mk1']['эффект_%']:+.4f} % / {R['B'].loc[5, 'без_2020_%']:+.4f} % / {R['mk1']['лет_лучше']} / "
                 f"{R['mk1']['бумаг_лучше']} / {R['mk1']['p_DM']:.4f}", "выполнено": "справочно"})
    return pd.DataFrame(rows)


def texts(R: dict) -> dict:
    B = R["B"].copy()
    B["p_DM"] = [np.nan, R["mb"]["p_DM"], np.nan, np.nan, np.nan, R["mk1"]["p_DM"]]
    B["бумаг_лучше"] = [np.nan, R["mb"]["бумаг_лучше"], np.nan, np.nan, np.nan, R["mk1"]["бумаг_лучше"]]
    for s in SC.SEEDS:
        B[f"зерно_{s}_%"] = [np.nan, R["mb"][f"зерно_{s}_%"], np.nan, np.nan, np.nan, R["mk1"][f"зерно_{s}_%"]]
    B["условия_R2"] = ["", R["mb"]["условия_R2"], "", "", "", R["mk1"]["условия_R2"]]
    return {"BAG_A_odinochnye.csv": R["A"].to_csv(index=False, float_format=FMT), "BAG_B_sravnenie.csv": B.to_csv(index=False, float_format=FMT),
            "BAG_VERDICT.csv": verdict_table(R).to_csv(index=False), "BAG_TICKERS.csv": R["tick"].to_csv(index=False, float_format=FMT), "BAG_META.csv": R["meta"].to_csv(index=False, float_format="%.3f")}


def main(mode: str, root) -> int:
    if mode == "--base":
        return base(root)
    done = sum(r["models_done"] for r in store.status(root))
    if done < store.TOTAL:
        print(f"отказ: готово {done} из {store.TOTAL} обучений; таблицы не считаются")
        return 3
    R = compute(root)
    T = texts(R)
    print(R["B"].to_string())
    print(verdict_table(R).to_string())
    if mode == "--table":
        for n, t in T.items():
            (DOC / n).write_text(t)
        D = R["D"]
        for n in ("BAG.ALL", "BAGK1.ALL"):
            (store.OUT / f"{n.replace('.ALL', '_ALL')}.h22.dev.parquet").parent.mkdir(parents=True, exist_ok=True)
            D[["date", "ticker", "rv"]].assign(f=R["S"][n]).to_parquet(store.OUT / f"{n.replace('.ALL', '_ALL')}.h22.dev.parquet", index=False)
        print("write:", *T)
        return 0
    bad = [n for n, t in T.items() if not (DOC / n).exists() or (DOC / n).read_text() != t]
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
