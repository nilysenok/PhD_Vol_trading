"""Таблицы листа и сверка `--check` (ничего не пишет), аудит PIT-границ по метаданным шагов `--audit`. Повторная запись ряда с иным содержимым — отказ."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22n import outputs as O
from models_v2.gl3v.lgbm_h22t import karty_t, ocenka_t, rjady
from models_v2.gl3v.lgbm_h22t import reglam as rg

DOC = karty_t.CARDS_DIR
SER = rjady.REPO / "data/regen/gl3v_lgbm/h22t/series"
CSV = {"H22T_DEV.csv": "rows", "H22T_VERDICT.csv": "verdict", "H22T_META.csv": "meta", "H22T_READ.csv": "reads"}
BANNED = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "VOROTA", "itog", "srav", "H22KF", "div_", "dividend", "ZHURNAL")
SHOW = ["id", "M17_ряд_члена", "M17_под_слоями", "эффект_%", "без_2020-02…04_%", "без_2020_%", "лет_лучше", "худший_год_%", "бумаг_лучше", "p_DM", "зерно_42_%", "зерно_43_%", "зерно_44_%", "контроль_%", "условия", "итог"]


def meta_table(root, out=rjady.OUT) -> pd.DataFrame:
    """Сводка обучения: общие модели — по шагу; по тикерам — по шагу (число моделей, деревьев в среднем, доля моделей с одним деревом, секунды)."""
    rows = []
    for kind in rg.GLOBAL + rg.TICK:
        for m in rjady.load_kind(kind, root, out)[1]:
            if kind in rg.GLOBAL:
                rows.append({"kind": kind, "seed": m["seed"], "year": m["year"], "n_models": 1, "n_fit": m["n_fit"], "n_defect_in_fit_split": m["n_defect_in_fit_split"], "trees_mean": m["n_trees"],
                             "share_one_tree": float("nan"), "max_tp_fit": m["max_tp_fit"], "wall_s": m["wall_s"], "key12": m["key"][:12], "code_sha12": m["code_sha"][:12]})
            else:
                t = m["tickers"]
                rows.append({"kind": kind, "seed": m["seed"], "year": m["year"], "n_models": m["n_models"], "n_fit": m["n_fit_total"], "n_defect_in_fit_split": 0,
                             "trees_mean": float(np.mean([x["n_trees"] for x in t])), "share_one_tree": float(np.mean([x["best_iteration"] == 1 for x in t])), "max_tp_fit": max(x["max_tp_fit"] for x in t),
                             "wall_s": m["wall_s"], "key12": m["key"][:12], "code_sha12": m["code_sha"][:12]})
    return pd.DataFrame(rows)


def build(root, out=rjady.OUT) -> dict:
    R = ocenka_t.world(root, out)
    R["meta"] = meta_table(root, out)
    return R


def series_frames(R: dict) -> dict:
    """Ряды на диск: каждый ансамбль / строка под слоями (`<имя>_ALL`) — ключи, факт, прогноз."""
    D = R["e"].D
    return {n[:-4].replace(".", "_") + "_ALL": D[["date", "ticker", "rv"]].assign(f=v) for n, v in R["S"].items() if n.endswith(".ALL")}


def md(R: dict) -> str:
    r = R["rows"][[c for c in SHOW if c in R["rows"].columns]]
    head = "# H22T_DEV — обучение по тикерам, dev 2017–2021 («потолок / диагностика»)\n\nБаза ENS.K: М17 dev 0,434424. Числа — `H22T_DEV.csv`. Плюс эффекта — кандидат лучше базы; строки «база|…», «сравнение|…» — справочные.\n\n"
    body = ["| " + " | ".join(r.columns) + " |", "|" + "---|" * len(r.columns)]
    body += ["| " + " | ".join(f"{x[c]:.4f}" if isinstance(x[c], float) and pd.notna(x[c]) else str(x[c]) for c in r.columns) + " |" for _, x in r.iterrows()]
    return head + "\n".join(body) + "\n"


def write(R: dict, doc=DOC, ser=SER) -> list:
    doc, ser, out = Path(doc), Path(ser), []
    fr = series_frames(R)
    for n, df in fr.items():
        p = ser / f"{n}.h22.dev.parquet"
        if p.exists() and not O.same(pd.read_parquet(p), df):
            raise SystemExit(f"отказ: {p.name} уже записан с иным содержимым (повторная запись запрещена)")
    ser.mkdir(parents=True, exist_ok=True)
    for n, df in fr.items():
        if not (ser / f"{n}.h22.dev.parquet").exists():
            df.to_parquet(ser / f"{n}.h22.dev.parquet", index=False)
            out.append(ser / f"{n}.h22.dev.parquet")
    for fn, key in CSV.items():
        (doc / fn).write_text(O._csv(R[key]))
        out.append(doc / fn)
    (doc / "H22T_DEV.md").write_text(md(R))
    return out + [doc / "H22T_DEV.md"]


def check(R: dict, doc=DOC, ser=SER) -> list:
    """Список расхождений (пусто = OK); ничего не пишет."""
    doc, ser, bad = Path(doc), Path(ser), karty_t.cards_ok()
    for fn, key in CSV.items():
        p = doc / fn
        if not p.exists():
            bad.append(f"{fn}: нет файла")
            continue
        old, new = pd.read_csv(p), pd.read_csv(pd.io.common.StringIO(O._csv(R[key])))
        if list(old.columns) != list(new.columns) or len(old) != len(new):
            bad.append(f"{fn}: форма")
        else:
            bad += [f"{fn}:{c}" for c in O.num_diff(old, new)]
    if not (doc / "H22T_DEV.md").exists() or (doc / "H22T_DEV.md").read_text() != md(R):
        bad.append("H22T_DEV.md: расхождение с пересборкой")
    for n, df in series_frames(R).items():
        p = ser / f"{n}.h22.dev.parquet"
        if not p.exists() or not O.same(pd.read_parquet(p), df):
            bad.append(f"ряд {p.name}: нет или иной")
    if R["reads"]["file"].str.contains("|".join(BANNED)).any() or R["e"].D["tp"].max() > pd.Timestamp("2021-12-30"):
        bad.append("запрещённый вход или t⁺ после 2021-12-30")
    return bad


def audit(root, out=rjady.OUT) -> list:
    """PIT-границы по метаданным всех шагов: fit ≤ 31.12.(Y−2), блок остановки ≤ 31.12.(Y−1), в обучении общих моделей с исключением 23 пары вне, ряды не позже 2021-12-31."""
    bad = []
    for kind in rg.GLOBAL + rg.TICK:
        frames, metas = rjady.load_kind(kind, root, out)
        for m in metas:
            Y = m["year"]
            fits = [m["max_tp_fit"]] if kind in rg.GLOBAL else [x["max_tp_fit"] for x in m["tickers"]]
            if any(pd.Timestamp(v) > pd.Timestamp(Y - 2, 12, 31) for v in fits):
                bad.append(f"{kind} s{m['seed']} y{Y}: t⁺ обучения позже 31.12.{Y - 2}")
            if kind not in rg.GLOBAL and any(pd.Timestamp(x["max_tp_es"]) > pd.Timestamp(Y - 1, 12, 31) for x in m["tickers"]):
                bad.append(f"{kind} s{m['seed']} y{Y}: t⁺ блока остановки позже 31.12.{Y - 1}")
            if kind in rg.GLOBAL and m["n_defect_in_fit_split"] != rg.N_PAIRS:
                bad.append(f"{kind} s{m['seed']} y{Y}: задетых пар в обучающем наборе {m['n_defect_in_fit_split']} ≠ {rg.N_PAIRS}")
        bad += [f"{kind} s{s}: дата позже 2021-12-31" for s, f in frames.items() if f["date"].max() > pd.Timestamp("2021-12-31")]
    return bad + nest_init(root, out)


def nest_init(root, out=rjady.OUT) -> list:
    """Вложение H41 (карточка: «при 0 деревьев ряд равен F3x побитно»; LightGBM оставляет ≥ 1 дерево, поэтому проверяется сам init): exp(init) на строках теста = ряд F3x шага, по каждому зерну и году."""
    from models_v2.gl3v.lgbm_h22t import shagi_t
    from models_v2.gl3v.t3c3 import fit as f3
    pr = rjady.world(root)[0]
    fx, dsha, code, bad = rjady.load_kind("F3x", root, out)[0], rjady.data_sha(root), rjady.code_sha(), []
    for s in rg.SEEDS:
        want = np.concatenate([shagi_t._f(rjady.load_raw(s, Y, dsha, code, out)[rg.split(pr, Y, f3.noes_spec())[2]]) for Y in rg.YEARS])
        if not np.array_equal(want, fx[s]["f"].to_numpy()):
            bad.append(f"вложение H41: exp(init) ≠ ряд F3x, зерно {s}")
    return bad


def main(mode: str, root) -> int:
    if mode == "--audit":
        bad = audit(root)
        print("audit: OK" if not bad else f"audit: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    R = build(root)
    print(R["rows"][["id", "M17_ряд_члена", "M17_под_слоями", "эффект_%", "итог"]].to_string())
    if mode == "--table":
        print("write:", *[p.name for p in write(R)])
        return 0
    bad = check(R)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
