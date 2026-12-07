"""H1-T1 и H22-T1 (обучений нет): числа из сохранённых рядов `lgbm_t19`, окна по коду; сводная таблица T19_NH с H5-T1."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1f import pipe
from models_v2.gl3v.lgbm_nht import h5run as R, tables
from models_v2.gl3v.lgbm_t19 import cut, h1, h22, pitk, score, t19k
from models_v2.gl3v.t3 import eng

D_STAR = pd.Timestamp("2018-12-31")


def val_mask(df: pd.DataFrame) -> np.ndarray:
    """Валидация 2018: дата прогноза в 2018 году, t⁺ ≤ 31.12.2018."""
    return ((pd.to_datetime(df["date"]).dt.year == 2018) & (pd.to_datetime(df["tp"]) <= D_STAR)).to_numpy()


def h1_rows(ext: Path, log: list, chk: list) -> tuple:
    c = h1.cand("H1-5.OBA")
    parts = h1.load_parts(c)
    inp, _ = h1.prepare(c, ext, log)
    bad = h1.protocol_problems(inp[0], pipe.spec_full())
    fit, _, _, _ = eng.make_split(inp[0], cut.Y_TEST, pipe.spec_full())
    chk.append({"check": "h1: окна шага 2019 (первая модель t⁺ ≤ 2017-12-31; (а) дообучена на 2018)", "problems": json.dumps(bad, ensure_ascii=False), "max_tp_fit_b": str(inp[0].loc[fit, "tp"].max().date())})
    rows, by = [], []
    tpmap = parts["tr_b"][cut.SEEDS[0]][["date", "ticker", "tp"]]
    for v, lab, win, note in (("b", "OBA-б (осн.)", "t⁺≤2017-12-31", "без до-обучения на 2018; основное по Т70"), ("a", "OBA-а (сравн.)", "t⁺≤2018-12-31", "с до-обучением на 2018; строка сравнения")):
        comb = pipe.combine(parts["chain"], parts["tr_a" if v == "a" else "tr_b"], parts["es"])["ens"]
        fz = [d[pd.to_datetime(d["date"]).dt.year == cut.Y_TEST].reset_index(drop=True) for d in comb.values()]
        vv = [d.drop(columns="tp").merge(tpmap, on=["date", "ticker"], how="left", validate="one_to_one") for d in comb.values()]  # combine теряет t⁺ (у цепочки он пуст): берём из ряда TR
        vv = [d[val_mask(d)].reset_index(drop=True) for d in vv]
        t, _, n, tab = score.m17(score.loss_rows(fz, "geo"))
        val = score.m17(score.loss_rows(vv, "geo"))[0]
        rows.append(tables.row("h1", lab, win, val, t, note) | {"n_test": n})
        by.append(tab.reset_index().assign(version=lab))
    return rows, by


def h22_rows(ext: Path, log: list, chk: list) -> tuple:
    pr = h22.prepare_models(ext, log)[0]
    fit, es, _, _ = eng.make_split(pr, cut.Y_TEST, h22.spec_nj())
    chk.append({"check": "h22: окна шага 2019 (F3, MON: обучение t⁺ ≤ 2017-12-31, блок 2018 не в обучении)", "problems": json.dumps(h22.fit_problems(pr), ensure_ascii=False),
                "max_tp_fit_b": str(pr.loc[fit, "tp"].max().date())})
    P, ext_rows = h22.read_panel(ext, log), h22.read_targets(ext, log)
    D = h22.build_frame(ext, P, h22.fresh(), log, ext_rows)
    m = (D["date"].dt.year == cut.Y_TEST).to_numpy()
    days, exp = pitk.days_exp("pit", ext, log)
    new = pitk.run_cal(D, P, days, exp, ext, log)
    rows, by = [], []
    for lab, key, note in (("ENS.K б/с", "ENS", "без сигнала; цель h22"), ("ENSK1.K с/с", "ENSK1", "с сигналом; рядом")):
        t, n, tab = t19k.m17_of(D, new[key][True], m)
        vm = val_mask(D)
        val = score.m17(score.loss_rows([D.loc[vm, ["date", "ticker", "rv"]].assign(f=np.asarray(new[key][False])[vm])], "loss"))[0]
        rows.append(tables.row("h22", lab, "t⁺≤2017-12-31", val, t, note + "; слои заморожены 31.12.2018") | {"n_test": n})
        by.append(tab.reset_index().assign(version=lab))
    return rows, by


def h5_rows() -> tuple:
    h5 = pd.read_csv(R.DOC / "T19_NH_H5.csv", float_precision="round_trip")
    rows = []
    for _, r in h5.iterrows():
        lab = "T1 выбор " + r["point"] if r["row"].startswith("выбор") else "T1 действ."
        win = "t⁺≤2017-12-31"
        rows.append(tables.row("h5", lab, win, r["val_G"], r["test_G"], r["row"] + f"; листьев {r['leaves']}, деревьев {r['trees']}") | {"n_test": cut.N_TEST})
    rows.append(tables.row("h5", "SREZ прежн.", "t⁺≤2016-12-31", None, tables.OLD_H5, "строка сравнения: КЛ1 по другой модели") | {"n_test": cut.N_TEST})
    return rows


def main(ext: Path) -> int:
    log, chk = [], []
    r1, b1 = h1_rows(ext, log, chk)
    r22, b22 = h22_rows(ext, log, chk)
    rows = r1 + h5_rows() + r22
    pd.DataFrame(rows).to_csv(R.DOC / "T19_NH.csv", index=False)
    (R.DOC / "T19_NH.md").write_text(tables.md(rows), encoding="utf-8")
    pd.concat([pd.read_csv(R.DOC / "T19_NH_BY_TICKER_H5.csv").rename(columns={"point": "version"})] + b1 + b22).to_csv(R.DOC / "T19_NH_BY_TICKER.csv", index=False)
    pd.DataFrame(chk).to_csv(R.DOC / "T19_NH_CHECKS.csv", index=False)
    R.DATA.mkdir(parents=True, exist_ok=True)
    (R.DATA / "READS_h1h22.json").write_text(json.dumps({"reads": log}, default=str) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).drop(columns="note").to_string(), "\n", pd.DataFrame(chk).to_string(), "\n", (R.DOC / "T19_NH.md").read_text())
    return 0
