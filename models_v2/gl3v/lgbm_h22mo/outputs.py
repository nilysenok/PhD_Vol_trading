"""Таблицы листа В20-MON: сравнение версий, одиночные реализации, сводка (место полного набора среди 17), вердикт правила приёма, бумаги, сложность, журнал прочитанных файлов; запись и сверка (`--check` ничего не пишет).
Все таблицы — с пометкой «выбор члена сделан после просмотра dev» (столбец `пометка`).
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22bag import score as SC
from models_v2.gl3v.lgbm_h22c.env import _ql
from models_v2.gl3v.lgbm_h22mo import define as DM, score as MS
from models_v2.gl3v.lgbm_h22n import ens

DOC = MS.store.REPO / "docs/plany/lgbm/gipotezy_h22_r13"
OUT = MS.store.REPO / "data/regen/gl3v_lgbm/h22mo"
FMT = "%.6f"
FILES = ("MON_A_odinochnye.csv", "MON_A2_svodka.csv", "MON_B_sravnenie.csv", "MON_VERDICT.csv", "MON_TICKERS.csv", "MON_META.csv", "READ_FILES.csv")
ROWS = (("ENS.K", "ENS.ALL"), ("BAG", "BAG.ALL"), ("BAGM (только MON)", "BAGM.ALL"), ("BAGM b 1–8", "BAGM1.ALL"), ("BAGM b 9–16", "BAGM2.ALL"), ("MON полный набор строк", "MONfull.ALL"),
        ("BAGFo (только F3, контроль)", "BAGFo.ALL"), ("F3 полный набор строк", "F3full.ALL"), ("ENSK1.K", "ENSK1.ALL"), ("BAGK1", "BAGK1.ALL"), ("BAGMK1", "BAGMK1.ALL"))


def share_2020(D: pd.DataFrame, f: np.ndarray, base: np.ndarray) -> float:
    """Доля разности М17 (QLIKE базы минус QLIKE ряда), приходящаяся на строки с датой прогноза в 2020 году, %: вклад строки = (q_база − q_ряд) / (число строк бумаги · число бумаг). Добавлено после первого просмотра таблиц (без отбора)."""
    d = pd.DataFrame({"t": D["ticker"].to_numpy(), "d": _ql(D["rv"], base) - _ql(D["rv"], f), "y": (D["date"].dt.year == 2020).to_numpy()})
    d["w"] = d["d"] / (d.groupby("t")["d"].transform("size") * d["t"].nunique())
    tot = d["w"].sum()
    return float(100 * d.loc[d["y"], "w"].sum() / tot) if abs(tot) > 1e-15 else float("nan")


def sheet(R: dict) -> pd.DataFrame:
    """Сравнение версий: М17 dev и по годам, эффект к базе (BAG; у строк K1 — BAGK1), без 2020 года и без 2020-02…04, эффект к ENS.K (у K1 — к ENSK1.K)."""
    D, S, e = R["D"], R["S"], R["e"]
    mk, ones, rows = ens.masks(D), np.ones(len(D), bool), []
    for label, key in ROWS:
        k1 = "K1" in key
        ref, er = ("BAGK1.ALL", "ENSK1.ALL") if k1 else ("BAG.ALL", "ENS.ALL")
        f = S[key]
        rows.append({"ряд": label, "M17_dev": ens.own_m17(D, f), **{f"M17_{Y}": v for Y, v in MS.years_m17(D, f).items()}, "база": "BAGK1" if k1 else "BAG",
                     "эффект_к_базе_%": e.sub_eff(f, S[ref], ones), "без_2020_%": e.sub_eff(f, S[ref], mk["no2020"]), "без_2020-02…04_%": e.sub_eff(f, S[ref], mk["no2004"]),
                     "к_ENS.K_%": e.sub_eff(f, S[er], ones), "доля_разности_с_базой_из_2020_%": share_2020(D, f, S[ref]), "пометка": DM.NOTE})
    return pd.DataFrame(rows)


def summary(R: dict) -> pd.DataFrame:
    """Сводка по семьям одиночных (BAG — ансамбль, MON — «только MON», F3 — контроль): min / медиана / max, лучше медианы одиночных BAG, плохо 2020 (А) и (Б), место полного набора среди 17."""
    D, S = R["D"], R["S"]
    fulls = {"BAG": ("ENS.K", S["ENS.ALL"]), "MON": ("MON полный", S["MONfull.ALL"]), "F3": ("F3 полный", S["F3full.ALL"])}
    rows = []
    for k, A in R["one"].items():
        name, f = fulls[k]
        m, m20 = ens.own_m17(D, f), SC.year_m17(D, f, 2020)
        (rk, z), (rk20, z20) = DM.rank_z(m, A["M17_dev"]), DM.rank_z(m20, A["M17_2020"])
        rows.append({"семья": k, "M17_min": A["M17_dev"].min(), "M17_медиана": A["M17_dev"].median(), "M17_max": A["M17_dev"].max(), "лучше_медианы_BAG_из_16": int(A["лучше_медианы_BAG"].sum()),
                     "M17_2020_min": A["M17_2020"].min(), "M17_2020_медиана": A["M17_2020"].median(), "M17_2020_max": A["M17_2020"].max(), "плохо_2020_А": int(A["плохо_А_2020"].sum()),
                     "плохо_2020_Б": int(A["плохо_Б_2020"].sum()), "хуже_медианы_BAG_2020": int(A["хуже_медианы_BAG_2020"].sum()), "полный_набор": name, "полный_M17_dev": m,
                     "ранг_dev_из_17": rk, "z_dev": z, "полный_M17_2020": m20, "ранг_2020_из_17": rk20, "z_2020": z20, "пометка": DM.NOTE})
    return pd.DataFrame(rows)


def verdict(R: dict) -> tuple:
    """(таблица вердикта, dict условий): R2 (а)–(д) к BAG, плюс без 2020 года, половины, все 16 лучше медианы одиночных BAG, контроль «только F3»; строки справочно — к ENS.K и K1."""
    D, S, e, A = R["D"], R["S"], R["e"], R["one"]
    mb, mf = SC.met_row(D, S, "BAG.ALL", "BAGM.ALL"), SC.met_row(D, S, "BAG.ALL", "BAGFo.ALL")
    me, mk1 = SC.met_row(D, S, "ENS.ALL", "BAGM.ALL"), SC.met_row(D, S, "BAGK1.ALL", "BAGMK1.ALL")
    mask = ens.masks(D)
    no20, no0204 = (e.sub_eff(S["BAGM.ALL"], S["BAG.ALL"], mask[k]) for k in ("no2020", "no2004"))
    m17 = ens.own_m17(D, S["BAGM.ALL"])
    hp = DM.half_diff(ens.own_m17(D, S["BAGM1.ALL"]), ens.own_m17(D, S["BAGM2.ALL"]), m17)
    cond = V.conditions({"gain_pct": mb["эффект_%"], "years_better": mb["лет_лучше"], "worst_year_pct": mb["худший_год_%"], "tickers_better": mb["бумаг_лучше"], "dm_nw_p1": mb["p_DM"],
                         "seeds_all_better": all(mb[f"зерно_{s}_%"] > 0 for s in DM.SEEDS)})
    nb = int(A["MON"]["лучше_медианы_BAG"].sum())
    acc = DM.accept(cond, no20, hp, nb, len(A["MON"]), mf["эффект_%"], mb["эффект_%"])
    yn = lambda v: "да" if v else "нет"  # noqa: E731
    vals = {"а": f"{mb['эффект_%']:+.4f} % (≥ 1)", "б": f"{mb['лет_лучше']} лет, худший {mb['худший_год_%']:+.2f} % (≥ 3 и ≥ −5)", "в": f"{mb['бумаг_лучше']} бумаг (≥ 10)", "г": f"p DM {mb['p_DM']:.4f} (< 0,10)",
            "д": " / ".join(f"{mb[f'зерно_{s}_%']:+.2f}" for s in DM.SEEDS) + " % (все > 0)"}
    rows = [{"правило": "R2 к BAG", "условие": f"({k})", "значение": vals[k], "выполнено": yn(v)} for k, v in cond.items()]
    rows += [{"правило": "приём", "условие": "плюс без 2020 года (по дате прогноза) > 0", "значение": f"{no20:+.4f} %", "выполнено": yn(acc["плюс_без_2020"])},
             {"правило": "приём", "условие": "|разность половин b 1–8 / 9–16| ≤ 1 % М17", "значение": f"{hp:+.4f} %", "выполнено": yn(acc["половины_≤1%"])},
             {"правило": "приём", "условие": "все 16 одиночных «только MON» лучше медианы одиночных BAG", "значение": f"{nb} из 16 (медиана одиночных BAG {A['BAG']['M17_dev'].median():.6f})", "выполнено": yn(acc["все_одиночные_лучше_медианы_BAG"])},
             {"правило": "приём", "условие": "контроль «только F3»: эффект к BAG < ½ эффекта BAGM", "значение": f"{mf['эффект_%']:+.4f} % против ½ · {mb['эффект_%']:+.4f} %", "выполнено": yn(acc["контроль_<_½_эффекта"])},
             {"правило": "приём", "условие": "ИТОГ: все условия правила (Л-025)", "значение": mb["условия_R2"], "выполнено": yn(acc["принято"])},
             {"правило": "раскрыть", "условие": "эффект к BAG без 2020-02…04 (по дате цели)", "значение": f"{no0204:+.4f} %", "выполнено": "справочно"},
             {"правило": "справочно", "условие": "BAGM к ENS.K: эффект / лет лучше / худший год / бумаг / p DM / условия", "значение": f"{me['эффект_%']:+.4f} % / {me['лет_лучше']} / {me['худший_год_%']:+.2f} % / {me['бумаг_лучше']} / {me['p_DM']:.4f} / {me['условия_R2']}", "выполнено": "справочно"},
             {"правило": "справочно", "условие": "BAGMK1 к BAGK1: эффект / лет лучше / бумаг / p DM / условия", "значение": f"{mk1['эффект_%']:+.4f} % / {mk1['лет_лучше']} / {mk1['бумаг_лучше']} / {mk1['p_DM']:.4f} / {mk1['условия_R2']}", "выполнено": "справочно"},
             {"правило": "контроль", "условие": "BAGFo («только F3») к BAG: эффект / лет лучше / бумаг / p DM", "значение": f"{mf['эффект_%']:+.4f} % / {mf['лет_лучше']} / {mf['бумаг_лучше']} / {mf['p_DM']:.4f}", "выполнено": "справочно"}]
    T = pd.DataFrame(rows).assign(пометка=DM.NOTE)
    return T, {"acc": acc, "mb": mb, "mf": mf, "me": me, "mk1": mk1, "no20": no20, "no0204": no0204, "half": hp, "nb": nb}


def tickers(R: dict) -> pd.DataFrame:
    t = SC.tickers_table(R["D"], R["S"]["BAG.ALL"], R["S"]["BAGM.ALL"]).rename(columns={"ENS.K": "BAG", "BAG": "BAGM"})
    t["эффект_%"] = 100 * (1 - t["BAGM"] / t["BAG"])
    return t.assign(пометка=DM.NOTE)


def meta(R: dict) -> pd.DataFrame:
    """Сложность: число моделей и деревьев по члену и шагу (мета прочитанных обучений)."""
    L = pd.DataFrame(R["rd"].log)
    g = L.groupby(["member", "year"]).agg(моделей=("file", "size"), деревьев_сумма=("n_trees", "sum"), деревьев_среднее=("n_trees", "mean"), время_обучения_с=("wall_s", "sum"),
                                          max_tp_fit=("max_tp_fit", "max"), max_date_test=("max_date_test", "max")).reset_index()
    tot = g.groupby("member")[["моделей", "деревьев_сумма", "время_обучения_с"]].sum().reset_index().assign(year="всего")
    return pd.concat([g, tot], ignore_index=True).assign(пометка=DM.NOTE)


def texts(R: dict) -> dict:
    A = pd.concat([v for v in R["one"].values()], ignore_index=True).assign(пометка=DM.NOTE)
    V_, _ = verdict(R)
    log = pd.DataFrame(R["rd"].log).sort_values("file")[["file", "member", "year", "seed", "b", "max_tp_fit", "max_date_test"]]
    return {"MON_A_odinochnye.csv": A.to_csv(index=False, float_format=FMT), "MON_A2_svodka.csv": summary(R).to_csv(index=False, float_format=FMT), "MON_B_sravnenie.csv": sheet(R).to_csv(index=False, float_format=FMT),
            "MON_VERDICT.csv": V_.to_csv(index=False), "MON_TICKERS.csv": tickers(R).to_csv(index=False, float_format=FMT), "MON_META.csv": meta(R).to_csv(index=False, float_format="%.3f"),
            "READ_FILES.csv": log.to_csv(index=False)}


def show(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_string(buf)
    return buf.getvalue()
