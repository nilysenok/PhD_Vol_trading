"""Режимы --table и --check листа В18-STAC: счёт готовых ступеней, таблицы, запись и сверка (--check ничего не пишет). Таблицы пишутся только при готовых 810 обучениях; при неполном
наборе печатается счёт готовых ступеней («частично») и ничего не записывается."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB
from models_v2.gl3v.lgbm_h22n import ens, panel
from models_v2.gl3v.lgbm_h22s import define as D, matrix as M, score as SC, store as ST

DOC = ST.REPO / "docs/plany/lgbm/gipotezy_h22_r11"
FMT = "%.6f"
FILES = ("STAC_A_odinochnye.csv", "STAC_B_sravnenie.csv", "STAC_VERDICT.csv", "STAC_SVODKA.csv", "STAC_META.csv")
COND = {"а": "эффект к BAG8 ≥ 1 %", "б": "≥ 3 лет из 5 лучше, худший год ≥ −5 %", "в": "≥ 10 бумаг из 17 лучше", "г": "p DM < 0,10", "д": "плюс на каждом из трёх зёрен",
        "е": "размах 8 одиночных < размах первых 8 одиночных BAG (и < 0,0315)", "ж": "плюс без 2020 года"}


def ready_stages(root, mats) -> list:
    return [r["stage"] for r in ST.status(root, mats=mats) if r["models_done"] == r["models_total"]]


def compute(root, mats: ST.Mats, ready: list) -> dict:
    w = SB.build_world(root)
    Dd, S, e = w["D"], w["S"], w["e"]
    keys, cb = SB.Keys(mats.get(ready[0])[0], Dd), {}
    if len({M.rows_sha(mats.get(s)[0]) for s in ready}) != 1:
        raise SystemExit("отказ: строки пар разных ступеней не совпали")
    bag1 = SB.singles(root, w, keys, cb)
    SB.bag_series(root, w, keys, cb, "BAG8", range(1, 9), True)
    SB.bag_series(root, w, keys, cb, "BAG", range(1, DB.B + 1), True)
    by = {Y: SB.year_m17(Dd, S["ENS.ALL"], Y) for Y in SC.YEARS}
    bag8 = bag1[bag1["b"] <= 8]
    c = SC.Ctx(root, mats, keys)
    blocks = {st: SC.stage_block(w, c, st, by, float(bag8["M17_dev"].max() - bag8["M17_dev"].min())) for st in ready}
    for st, b in blocks.items():
        if all(b["rule"].values()):
            b["k1"] = SC.k1_row(w, st)
    return {"w": w, "bag1": bag1, "bag8": bag8, "blocks": blocks, "ready": ready, "mats": mats, "root": root}


def eff(w: dict, key: str, base: str, mask=None) -> float:
    Dd, S = w["D"], w["S"]
    return w["e"].sub_eff(S[key], S[base], np.ones(len(Dd), bool) if mask is None else mask)


def table_b(R: dict) -> pd.DataFrame:
    w, rows = R["w"], []
    items = [("ENS.K", "ENS.ALL"), ("BAG16 (H22-60.BAG)", "BAG.ALL"), ("BAG8 (b = 1…8)", "BAG8.ALL")]
    items += [(f"{st} {lab}", f"{st}.{k}.ALL") for st in R["ready"] for lab, k in (("полный набор строк", "FULL"), ("усреднённая по 8", "A8"))]
    mk = ens.masks(w["D"])
    for lab, key in items:
        r = {"ряд": lab, "M17_dev": ens.own_m17(w["D"], w["S"][key]), **{f"M17_{Y}": SB.year_m17(w["D"], w["S"][key], Y) for Y in SC.YEARS}}
        r |= {"эффект_к_BAG8_%": eff(w, key, "BAG8.ALL"), "эффект_к_BAG16_%": eff(w, key, "BAG.ALL"), "эффект_к_ENSK_%": eff(w, key, "ENS.ALL"),
              "без_2020_к_BAG8_%": eff(w, key, "BAG8.ALL", mk["no2020"]), "без_2020-02…04_к_BAG8_%": eff(w, key, "BAG8.ALL", mk["no2004"])}
        rows.append(r)
    for st, b in R["blocks"].items():
        if "k1" in b:
            k = b["k1"]
            rows.append({"ряд": f"{st} усреднённая по 8 + K1", "M17_dev": k["m17"], "эффект_к_BAG8_%": k["m"]["gain_pct"], "эффект_к_BAG16_%": k["m16"]["gain_pct"], "эффект_к_ENSK_%": k["m_ensk1"]["gain_pct"],
                         "без_2020_к_BAG8_%": k["no2020"]})
    return pd.DataFrame(rows)


def table_a(R: dict) -> pd.DataFrame:
    bag = R["bag1"][["b", "M17_dev", *[f"M17_{Y}" for Y in SC.YEARS], "эффект_к_ENSK_%", "плохо_2020"]].assign(ступень="BAG")
    return pd.concat([bag] + [b["one"] for b in R["blocks"].values()], ignore_index=True)[["ступень", "b", "M17_dev", *[f"M17_{Y}" for Y in SC.YEARS], "эффект_к_ENSK_%", "плохо_2020"]]


def verdict_rows(R: dict) -> pd.DataFrame:
    rows = []
    for st, b in R["blocks"].items():
        m, one = b["m"], b["one"]
        vals = {"а": f"{m['gain_pct']:+.4f} %", "б": f"{m['years_better']} лет, худший {m['worst_year_pct']:+.2f} %", "в": f"{m['tickers_better']} бумаг", "г": f"p {m['dm_nw_p1']:.4f}",
                "д": " / ".join(f"{g:+.2f}" for g in m["seed_gains"]) + " %", "е": f"{b['range']:.4f} против {R['bag8']['M17_dev'].max() - R['bag8']['M17_dev'].min():.4f} (BAG b = 1…8), 0,0315 (BAG, 16)",
                "ж": f"{b['no2020']:+.4f} %"}
        rows += [{"ступень": st, "условие": f"({k}) {COND[k]}", "значение": vals[k], "выполнено": "да" if v else "нет"} for k, v in b["rule"].items()]
        rows.append({"ступень": st, "условие": "ИТОГ (а)–(ж)", "значение": f"выполнено {sum(b['rule'].values())} из 7", "выполнено": "ПРИНЯТА" if all(b["rule"].values()) else "не принята"})
    return pd.DataFrame(rows)


def svodka(R: dict) -> pd.DataFrame:
    rows = []
    for st, b in R["blocks"].items():
        m, o = b["m"], b["one"]["M17_dev"]
        rows.append({"ступень": st, "входов": len(R["mats"].get(st)[3]), "M17_полный": b["full_to_ensk"]["m17_cand"], "M17_A8": m["m17_cand"], "BAG8": m["m17_base"], "эффект_к_BAG8_%": m["gain_pct"],
                     "эффект_к_BAG16_%": b["to_bag16"]["gain_pct"], "эффект_к_ENSK_%": b["to_ensk"]["gain_pct"], "без_2020_к_BAG8_%": b["no2020"], "без_2020_к_ENSK_%": b["no2020_ensk"],
                     "лет_лучше": m["years_better"], "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"],
                     **{f"зерно_{s}_%": g for s, g in zip(DB.SEEDS, m["seed_gains"])}, "одиночные_min": o.min(), "одиночные_медиана": o.median(), "одиночные_max": o.max(), "размах": b["range"],
                     "плохих_2020_из_8": b["bad2020"], "полный_к_ENSK_%": b["full_to_ensk"]["gain_pct"], "полный_к_BAG8_%": b["full_to_bag8"]["gain_pct"],
                     "правила_ае": "".join(k for k, v in b["rule"].items() if v), "принята": int(all(b["rule"].values()))})
    return pd.DataFrame(rows)


def meta_table(root, mats) -> pd.DataFrame:
    dsha, code, rows = panel.data_sha(root), ST.code_sha(), []
    for (st, m, Y, s, b) in ST.jobs():
        k = ST.key_of(st, m, Y, s, b, dsha, mats.get(st)[4], code)
        rows.append(json.loads(ST.path_of(st, m, Y, s, b, k, "json").read_text()))
    d = pd.DataFrame(rows)[["stage", "member", "year", "seed", "b", "n_inputs", "n_fit_split", "n_use", "n_drop", "frac_drop", "n_trees", "wall_s", "max_tp_fit", "max_date_test", "n_test"]]
    return d.sort_values(["stage", "member", "year", "seed", "b"]).reset_index(drop=True)


def texts(R: dict) -> dict:
    return {"STAC_A_odinochnye.csv": table_a(R).to_csv(index=False, float_format=FMT), "STAC_B_sravnenie.csv": table_b(R).to_csv(index=False, float_format=FMT),
            "STAC_VERDICT.csv": verdict_rows(R).to_csv(index=False), "STAC_SVODKA.csv": svodka(R).to_csv(index=False, float_format=FMT),
            "STAC_META.csv": meta_table(R["root"], R["mats"]).to_csv(index=False, float_format="%.3f")}


def main(mode: str, root) -> int:
    mats = ST.Mats(root)
    ready = ready_stages(root, mats)
    if not ready:
        print("отказ: ни одна ступень не готова (270 обучений на ступень); таблицы не считаются")
        return 3
    R = compute(root, mats, ready)
    print(table_b(R).to_string())
    print(svodka(R).T.to_string())
    print(verdict_rows(R).to_string())
    if len(ready) < len(D.STAGES):
        print(f"частично: готовы ступени {ready}; таблицы не записываются (ждут 810)")
        return 3
    T = texts(R)
    if mode == "--table":
        for n, t in T.items():
            (DOC / n).write_text(t)
        for st in ready:
            R["w"]["D"][["date", "ticker", "rv"]].assign(f=R["w"]["S"][f"{st}.A8.ALL"]).to_parquet(ST.OUT / f"{st}_A8.h22.dev.parquet", index=False)
        print("write:", *T)
        return 0
    bad = [n for n, t in T.items() if not (DOC / n).exists() or (DOC / n).read_text() != t]
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
