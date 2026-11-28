"""Таблицы листа Р5-GRU из сохранённых рядов h22: разложение, годы, бумаги, режимы, калибровка, поведение прогноза, 2022."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import decomp as core
from . import load

WINS = ("dev", "full")
EVENT_K = (0, 1, 5, 10)
BLOCK = 126  # сессий в блоке для смещения по окнам


def _avg(dfs: list) -> pd.DataFrame:
    return sum(dfs) / len(dfs)


def prep(fr: dict, A: pd.DataFrame) -> dict:
    """Добавляет к кадрам год, квартал, PIT-режим (терциль ln rv_m0 по прошлому) и признак дня; возвращает {(модель, вариант): [кадры]}."""
    A = A.assign(reg=core.pit_regime(A["lm"], A["ticker"]))
    V = {}
    for m, lst in fr.items():
        raw = []
        for d in lst:
            d = d.merge(A[["date", "ticker", "reg", "rv_d0", "rv_m0"]], on=["date", "ticker"], how="left", validate="one_to_one")
            d["year"], d["qtr"], d["all"] = d["date"].dt.year, d["date"].dt.to_period("Q").astype(str), "all"
            d["pb"] = core.pit_bias(d)  # PIT-смещение (252 закрытые пары), известное в день d
            raw.append(d)
        V[(m, "raw")] = raw
        V[(m, "KL1")] = [load.apply_kl1(d, m) for d in raw]
    return V


def _fold(lst: list, w: str, by: list, drop_reg: bool = False) -> pd.DataFrame:
    out = []
    for d in lst:
        x = load.window(d, w)
        x = x[x["reg"] >= 0] if drop_reg else x
        out.append(core.m17_mean(core.decomp_groups(x, ["ticker"] + by), by).set_index(by))
    return _avg(out).reset_index()


def _stack(V: dict, by: list, wins=WINS, drop_reg=False, sel=None) -> pd.DataFrame:
    rows = []
    for (m, v), lst in V.items():
        for w in wins:
            t = _fold(lst, w, by, drop_reg)
            if sel is not None:
                t = t[t[by[0]].isin(sel)]
            rows.append(t.assign(model=m, variant=v, window=w))
    out = pd.concat(rows, ignore_index=True)
    return out[["model", "variant", "window"] + [c for c in out.columns if c not in ("model", "variant", "window")]]


def decomp(V): return _stack(V, ["all"])
def years(V): return _stack(V, ["year"], wins=("full",)).astype({"year": int})
def regimes(V): return _stack(V, ["reg"], drop_reg=True).astype({"reg": int})  # 0 — низкая σ, 1 — средняя, 2 — высокая
def quarters(V): return _stack(V, ["qtr"], wins=("full",), sel=[f"{y}Q{q}" for y in (2021, 2022, 2023) for q in (1, 2, 3, 4)])


def tickers(V: dict) -> pd.DataFrame:
    rows = []
    for (m, v), lst in V.items():
        for w in WINS:
            t = _avg([core.decomp_groups(load.window(d, w), ["ticker"]).set_index("ticker") for d in lst]).reset_index()
            rows.append(t.assign(model=m, variant=v, window=w))
    out = pd.concat(rows, ignore_index=True)
    return out[["model", "variant", "window", "ticker"] + [k for k in core.KEYS]]


SCOPES = (("dev", "dev", (), None), ("full", "full", (), None), ("full_no2022", "full", (2022,), None), ("full_no2020", "full", (2020,), None),
          ("full_no2020_2022", "full", (2020, 2022), None), ("only2022", "full", (), 2022))


def m17(lst: list, w: str, skip: tuple = (), only: int | None = None) -> float:
    """М17 окна: среднее по бумагам среднего дневного QLIKE бумаги, среднее по зёрнам; `skip` — годы даты вне расчёта, `only` — один год."""
    v = []
    for d in lst:
        x = load.window(d, w)
        x = x[~x["year"].isin(skip)] if only is None else x[x["year"] == only]
        r = x["y"] / x["f"]
        v.append(float((r - np.log(r) - 1.0).groupby(x["ticker"]).mean().mean()))
    return float(np.mean(v))


def calib(V: dict) -> pd.DataFrame:
    """Вклад калибровки: М17 без и с КЛ1, выигрыш в %, среднее c по окну (диагностика, КЛ1 для моделей кроме GRU/LSTM не по правилу KAL)."""
    rows = []
    for m in sorted({k[0] for k in V}):
        for w in WINS:
            a, b = m17(V[(m, "raw")], w), m17(V[(m, "KL1")], w)
            c = float(np.mean([load.window(d, w)["c"].mean() for d in V[(m, "KL1")]]))
            rows.append({"model": m, "window": w, "m17_raw": a, "m17_kl1": b, "gain_pct": 100 * (a - b) / a, "c_mean": c})
    return pd.DataFrame(rows)


def excl(V: dict) -> pd.DataFrame:
    """М17 без отдельных лет (кризисов): сколько результата даёт 2022 и 2020. Строка — (модель, вариант); столбец — область."""
    rows = [{"model": m, "variant": v, **{s[0]: m17(lst, s[1], s[2], s[3]) for s in SCOPES}} for (m, v), lst in V.items()]
    return pd.DataFrame(rows)


def tick2022(V: dict) -> pd.DataFrame:
    """QLIKE бумаги в 2022 году (и в остальных годах full) для сырых и калиброванных рядов: где выигрывает GRU."""
    rows = []
    for (m, v), lst in V.items():
        for lab, keep in (("2022", lambda x: x["year"] == 2022), ("not2022", lambda x: x["year"] != 2022)):
            t = _avg([core.decomp_groups(load.window(d, "full").loc[lambda x: keep(x)], ["ticker"]).set_index("ticker")[["q", "level", "resid"]] for d in lst])
            rows.append(t.reset_index().assign(model=m, variant=v, part=lab))
    return pd.concat(rows, ignore_index=True)


def c_by_year(V: dict) -> pd.DataFrame:
    rows = [{"model": m, "year": int(y), "c_mean": float(np.mean([d.loc[d["year"] == y, "c"].mean() for d in lst]))}
            for (m, v), lst in V.items() if v == "KL1" for y in range(2017, 2026)]
    return pd.DataFrame(rows)


def _acf(x: np.ndarray, k: int) -> float:
    return float(np.corrcoef(x[:-k], x[k:])[0, 1])


def _ticker_behav(g: pd.DataFrame) -> dict:
    lf, ly = np.log(g["f"].to_numpy()), np.log(g["y"].to_numpy())
    e = ly - lf
    nb = len(e) // BLOCK
    blk = e[:nb * BLOCK].reshape(nb, BLOCK).mean(axis=1)
    pb = g["pb"].to_numpy()
    ok = np.isfinite(pb)
    return {"sd_lnF": lf.std(), "sd_lny": ly.std(), "sd_dlnF": np.diff(lf).std(), "sd_dlny": np.diff(ly).std(), "acf1_lnF": _acf(lf, 1),
            "acf5_lnF": _acf(lf, 5), "acf22_lnF": _acf(lf, 22), "acf1_lny": _acf(ly, 1), "acf22_lny": _acf(ly, 22), "acf22_err": _acf(e, 22),
            "bias_blk_sd": blk.std(), "bias_blk_ar1": float(np.corrcoef(blk[:-1], blk[1:])[0, 1]), "corr_pitbias_err": float(np.corrcoef(pb[ok], e[ok])[0, 1])}


def _events(x: pd.DataFrame) -> dict:
    """Реакция после скачка дня d (rv_d0 > 2·rv_m0, известно в d): ср. ln F(d+k) − ln F(d−1) и то же для ln факта; пул событий."""
    resp = {k: ([], []) for k in EVENT_K}
    for _, g in x.groupby("ticker"):
        lf, ly = np.log(g["f"].to_numpy()), np.log(g["y"].to_numpy())
        ev = np.where((g["rv_d0"].to_numpy() > 2 * g["rv_m0"].to_numpy()) & (g["rv_m0"].to_numpy() > 0))[0]
        for k in EVENT_K:
            i = ev[(ev >= 1) & (ev + k < len(g))]
            resp[k][0].extend(lf[i + k] - lf[i - 1])
            resp[k][1].extend(ly[i + k] - ly[i - 1])
    out = {"n_events": float(len(resp[0][0]))}
    for k, (a, b) in resp.items():
        out[f"resp_F_k{k}"], out[f"resp_y_k{k}"] = float(np.mean(a)), float(np.mean(b))
    return out


def behav(V: dict) -> pd.DataFrame:
    """Поведение сырого прогноза: гладкость, память, ошибка уровня, реакция на скачок."""
    rows = []
    for (m, v), lst in V.items():
        if v != "raw":
            continue
        for w in WINS:
            per = []
            for d in lst:
                x = load.window(d, w)
                b = pd.DataFrame([_ticker_behav(g) for _, g in x.groupby("ticker")]).mean().to_dict()
                per.append({**b, **_events(x)})
            rows.append({"model": m, "window": w, **pd.DataFrame(per).mean().to_dict()})
    return pd.DataFrame(rows)


def leak_sens(V: dict) -> pd.DataFrame:
    """Чувствительность к утечке: М17 с КЛ1 честным и с пулом, сдвинутым на 31 день вперёд (мутант «будущее окно»). Разница = верхняя оценка эффекта утечки."""
    rows = []
    for m in sorted({k[0] for k in V}):
        lead = [load.apply_kl1(d.drop(columns=["c"], errors="ignore"), m, 31) for d in V[(m, "raw")]]
        for w in WINS:
            a, b = m17(V[(m, "KL1")], w), m17(lead, w)
            rows.append({"model": m, "window": w, "m17_kl1_pit": a, "m17_kl1_pool_plus31d": b, "diff": b - a})
    return pd.DataFrame(rows)
