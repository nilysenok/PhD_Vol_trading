"""В12-H5R3: кандидаты-ряды LightGBM h5, ансамбль с GF175 (геометрическое среднее, вес ½, КЛ1 PIT после усреднения), критерии (i)–(vii), PIT-выбор, тест 2019 заморожен.

Только чтение; обучений нет. Данные разбора — через `h5lib` листа В11-H5R1 (панель, dev GF175, ряды отдельного прогона, отказ `guard`); каждое чтение пишется в `K.READS`.
Перечень кандидатов и правило объявлены в `../PORYADOK.md` до счёта ансамблей.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gipotezy_h5" / "diag"))
import h5lib as K  # noqa: E402

from models_v2.gl3v.common import stats as ST  # noqa: E402
from models_v2.gl3v.kal import pit  # noqa: E402
from models_v2.gl3v.lgbm_t19 import calib  # noqa: E402

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/data/regen/gl3v")
PRINT_WF = K.ROOT / "moex_volatility/results/final/data/predictions_walkforward/lightgbm_h5_annual.parquet"
LAST19, SEL_START, TRAIN_END_T19 = pd.Timestamp("2019-12-30"), pd.Timestamp("2018-01-01"), pd.Timestamp("2017-12-31")
SH = 252  # сдвиг контроля (а), строк внутри бумаги
NPERM = 19


def _c(i, path, seeds, src, js=None):
    return {"id": i, "path": path, "seeds": seeds, "src": src, "json": js}


def _gl3(i, stem, seeds=(42, 43, 44), src=""):
    return _c(i, str(EXT / (stem + ".parquet")), seeds, src, str(EXT / (stem + ".json")))


CANDS = ([_gl3("T3S2.R2", "T3/T3S2.R2.h5.s{s}", src="FIX_h5: точная"),
          _gl3("T3S3.h5.S1", "T3/T3S3.h5.S1.h5.s{s}", (42,), "FIX_h5: прежняя рекомендованная"),
          _gl3("T3S4.h5.S1", "T3/T3S4.h5.S1.h5.s{s}", (42,), "FIX_h5: прежняя простая"),
          _gl3("US.L4", "U/Us.L4.h5.s{s}", src="FIX_h5: прежняя точная"),
          _gl3("T3c5.U5", "T3/T3c5.U5.h5.s{s}", src="FIX_h5: промежуточная")]
         + [_gl3(f"UPR8.LG5.{k}", f"UPR8/UPR8.LG5.{k}_dev_s{{s}}", src="лестница UPR8") for k in ("B", "C1", "GF200", "I12", "L4", "L6")]
         + [_gl3(f"T3S2.{k}", f"T3/T3S2.{k}.h5.s{{s}}", src="цепочка T3S2") for k in ("F12", "T100", "M250", "H1", "R4")]
         + [_gl3(f"T3S3.h5.{k}", f"T3/T3S3.h5.{k}.h5.s{{s}}", src="лестница T3S3") for k in ("ABL", "G250")]
         + [_gl3(f"T3S4.h5.{k}", f"T3/T3S4.h5.{k}.h5.s{{s}}", src="лестница T3S4") for k in ("F20", "F19", "F17", "F15", "F12", "GF150", "K2")]
         + [_c("S0.print.h5", str(PRINT_WF), (42,), "печатная конфигурация (по годам)")])
IDS = [c["id"] for c in CANDS]


def m17n(L: pd.DataFrame) -> float:
    """М17 без проверки числа бумаг (для «без MTLR» — 16)."""
    return float(L.groupby("ticker")["L"].mean().mean())


def eff(a: float, b: float) -> float:
    return 100.0 * (1.0 - a / b)


# ---- чтение -------------------------------------------------------------------------------------------------------------------------------------
def load_cand(c: dict, keys: pd.DataFrame) -> tuple:
    """(кадры по зёрнам date, ticker, rv, tp, f в порядке ключей GF175; max |Δ ln RV| к факту панели). Предикат чтения: дата ≤ последней даты dev (t⁺ ≤ 2021-12-31)."""
    last = keys["date"].max()
    out, drv = [], 0.0
    for s in c["seeds"]:
        p = Path(c["path"].format(s=s))
        if c["id"] == "S0.print.h5":
            d = K._read(p, columns=["date", "ticker", "rv_actual", "rv_pred"], filters=[("date", "<=", last)]).rename(columns={"rv_actual": "rv", "rv_pred": "f"})
        else:
            d = K._read(p, columns=["date", "ticker", "rv", "f"], filters=[("date", "<=", last)])
        m = keys.merge(d, on=["date", "ticker"], how="left", suffixes=("", "_c"), validate="one_to_one")
        assert m["f"].notna().all() and (m["f"] > 0).all(), f"{c['id']}: ряд не покрывает ключи dev GF175"
        assert ((m["rv"] > 0) == (m["rv_c"] > 0)).all(), f"{c['id']}: строки RV ≤ 0 не совпадают"
        ok = (m["rv"] > 0).to_numpy()
        drv = max(drv, float(np.abs(np.log(m.loc[ok, "rv"] / m.loc[ok, "rv_c"])).max()))
        out.append(K.guard(m[["date", "ticker", "rv", "tp", "f"]].reset_index(drop=True)))
    return out, drv


def passport(c: dict) -> list:
    """Сведения о моделях по годам из `.json` ряда (первое зерно); у печатного — нет."""
    if not c["json"]:
        return []
    p = Path(c["json"].format(s=c["seeds"][0]))
    K.READS.append(str(p))
    d = json.loads(p.read_text())
    return d.get("models") or d.get("steps") or []


def nfit_map(cands: list) -> dict:
    """n_fit → max t⁺ обучения (по паспортам, где записан max_tp_fit: US.L4, T3c5.U5): окна обучения вложены и общие для рядов T3 / UPR8 (P-деление `t3.eng.make_split`)."""
    mp = {}
    for c in cands:
        for m in passport(c):
            if "max_tp_fit" in m:
                mp[int(m["n_fit"])] = pd.Timestamp(m["max_tp_fit"])
    return mp


def step19(c: dict, mp: dict) -> dict:
    """Пригодность шага 2019 dev-ряда к замороженному тесту: обучение t⁺ ≤ 2017-12-31; блок остановки без пар 2019 (код `t3.eng.make_split`: es — годы Y−2…Y−1, t⁺ ≤ 31.12.(Y−1))."""
    if c["id"] == "S0.print.h5":
        return {"шаг 2019 пригоден": False, "обучение шага 2019, max t⁺": "2018-01 (d ≤ 2017-12-31, цель d+5)", "нужно обучений": 1,
                "основание": "walk_forward_full.py стр. 154–171, 236–238: обучение — годы d < 2018 без очистки по t⁺, остановка по d ∈ 2018 (t⁺ до 2019-01); 1 зерно"}
    ms = [m for m in passport(c) if int(m["year"]) == 2019]
    assert len(ms) == 1, f"{c['id']}: нет записи шага 2019"
    m = ms[0]
    tp = pd.Timestamp(m["max_tp_fit"]) if "max_tp_fit" in m else mp.get(int(m["n_fit"]))
    ok = tp is not None and tp <= TRAIN_END_T19
    return {"шаг 2019 пригоден": bool(ok), "обучение шага 2019, max t⁺": str(tp.date()) if tp is not None else "нет данных",
            "нужно обучений": 0 if ok else len(c["seeds"]),
            "основание": f"паспорт: модель {m.get('model_year', 2019)}, n_fit {m['n_fit']}" + ("" if "max_tp_fit" in m else " (max t⁺ по n_fit из паспортов US.L4 / T3c5.U5)")}


# ---- ансамбль и контроль ----------------------------------------------------------------------------------------------------------------------------
def calibrate(fr: pd.DataFrame, g: np.ndarray) -> pd.DataFrame:
    """КЛ1 PIT по собственному ряду (закрытые пары t⁺ ≤ d), как у версии."""
    q = fr[["date", "ticker", "rv", "tp"]].assign(f=g)
    return q.assign(F=g * pit.factor(q[["date", "ticker", "rv", "f", "tp"]], "KL1"))


def seed_pairs(dev: list, cand: list) -> list:
    return [(b, cand[i] if len(cand) == len(dev) else cand[0]) for i, b in enumerate(dev)]


def ens_frames(dev: list, cand: list, r_fun=None) -> list:
    """Ансамбль по зёрнам: g = exp(ln f_GF + ½ r), r = ln f_c − ln f_GF (= геом. среднее с весом ½); r_fun — преобразование r для контроля; КЛ1 после."""
    out = []
    for i, (b, c) in enumerate(seed_pairs(dev, cand)):
        lb = np.log(b["f"].to_numpy(float))
        r = np.log(c["f"].to_numpy(float)) - lb
        if r_fun is not None:
            r = r_fun(r, b["ticker"].to_numpy(), i)
        out.append(calibrate(b, np.exp(lb + 0.5 * r)))
    return out


def alone(cand: list) -> list:
    return [calibrate(c, c["f"].to_numpy(float)) for c in cand]


def by_ticker(tk: np.ndarray, fun):
    """Преобразование r внутри каждой бумаги (строки бумаги — в порядке дат: кадры отсортированы по date, ticker); j — номер бумаги, i — зерно."""
    groups = [np.flatnonzero(tk == t) for t in np.unique(tk)]

    def f(r, _tk, i):
        out = r.copy()
        for j, ix in enumerate(groups):
            out[ix] = fun(r[ix], j, i)
        return out
    return f


def shift_fun(tk: np.ndarray):
    return by_ticker(tk, lambda r, j, i: np.roll(r, SH))


def perm_fun(tk: np.ndarray, k: int):
    return by_ticker(tk, lambda r, j, i: np.random.default_rng([k, i, j]).permutation(r))


# ---- критерии --------------------------------------------------------------------------------------------------------------------------------------
def year_m17(L: pd.DataFrame) -> pd.Series:
    return L.assign(y=L["date"].dt.year).groupby(["y", "ticker"])["L"].mean().groupby(level=0).mean()


def score(B: dict, fr: list) -> dict:
    """Критерии (i)–(vi) ансамбля против базы. B: dev (кадры базы), Lb, m17, m17_s (по зёрнам), tail (маска 85 строк)."""
    Lc, Lb = K.losses(fr, "F"), B["Lb"]
    yb, yc = year_m17(Lb), year_m17(Lc)
    ey = {int(y): eff(yc[y], yb[y]) for y in yb.index}
    tb, tc = Lb.groupby("ticker")["L"].mean(), Lc.groupby("ticker")["L"].mean()
    dm = ST.dm(pd.DataFrame({"date": Lb["date"], "base": Lb["L"], "alt": Lc["L"]}), "base", "alt", K.H)
    es = [eff(K.m17(K.losses([f], "F")), mb) for f, mb in zip(fr, B["m17_s"])]
    nt, nm = ~B["tail"], (Lb["ticker"] != "MTLR").to_numpy()
    lr = np.mean([np.log(f["F"].to_numpy(float) / b["F"].to_numpy(float)) for f, b in zip(fr, B["dev"])], axis=0)
    yr = B["dev"][0]["date"].dt.year.to_numpy()
    r = {"М17 dev": K.m17(Lc), "эффект dev, %": eff(K.m17(Lc), B["m17"]), "лет лучше из 5": int(sum(v > 0 for v in ey.values())), "худший год, %": min(ey.values())}
    r |= {f"год {y}, %": v for y, v in ey.items()}
    r |= {"бумаг лучше из 17": int((tc < tb).sum()), "p DM (NW, лаг 4, одност.)": dm["nw"]["p1"], "p DM (DK)": dm["dk"]["p1"],
          "зёрна, %": " / ".join(f"{x:+.3f}" for x in es), "мин. по зёрнам, %": min(es),
          "эффект без хвоста 2019 (85 строк), %": eff(K.m17(Lc[nt]), K.m17(Lb[nt])), "эффект без MTLR, %": eff(m17n(Lc[nm]), m17n(Lb[nm])),
          "ln(F_анс/F_база) среднее": float(lr.mean()), "доля строк F_анс > F_база": float((lr > 0).mean())}
    r |= {f"ln(F/F_база) {y}": float(lr[yr == y].mean()) for y in range(2017, 2022)}
    return r


def verdict(r: dict) -> tuple:
    e = r["эффект dev, %"]
    c = {"(i)": e >= 0.5, "(ii)": r["лет лучше из 5"] >= 3 and r["худший год, %"] >= -2.0, "(iii)": r["бумаг лучше из 17"] >= 10,
         "(iv)": r["p DM (NW, лаг 4, одност.)"] < 0.10, "(v)": r["мин. по зёрнам, %"] > 0,
         "(vi)": r["эффект без хвоста 2019 (85 строк), %"] >= 0 and r["эффект без MTLR, %"] >= 0,
         "(vii)": e > 0 and r["контроль: сдвиг 252, %"] < e / 2 and r["контроль: перестановки, средний %"] < e / 2}
    return c, all(c.values())


# ---- PIT-выбор ----------------------------------------------------------------------------------------------------------------------------------------
def pit_select(models: list) -> tuple:
    """models: список (по моделям) списков кадров по зёрнам (date, ticker, rv, tp, F); модель 0 — база. Выбор на дату d ≥ SEL_START — минимум средней QLIKE
    закрытых пар t⁺ ≤ d (расширяющееся окно); раньше — база; равенство — меньший номер (база)."""
    out, picks = [], []
    for s in range(len(models[0])):
        d = models[0][s]["date"].to_numpy("datetime64[ns]")
        du = np.unique(d)
        means = []
        for M in models:
            f = M[s]
            ok = f["rv"].to_numpy(float) > 0
            loss = K.qlike(f["rv"].to_numpy(float)[ok], f["F"].to_numpy(float)[ok])
            tp = f["tp"].to_numpy("datetime64[ns]")[ok]
            o = np.argsort(tp, kind="stable")
            cs = np.concatenate([[0.0], np.cumsum(loss[o])])
            n = np.searchsorted(tp[o], du, side="right")
            means.append(np.where(n > 0, cs[n] / np.maximum(n, 1), np.inf))
        pick = np.argmin(np.vstack(means), axis=0)
        pick[du < np.datetime64(SEL_START)] = 0
        row_pick = pick[np.searchsorted(du, d)]
        F = np.vstack([M[s]["F"].to_numpy(float) for M in models])[row_pick, np.arange(len(d))]
        out.append(models[0][s][["date", "ticker", "rv", "tp"]].assign(F=F))
        picks.append(pd.Series(pick, index=pd.DatetimeIndex(du)))
    return out, picks


def pit_pick_at(models: list, d_star: pd.Timestamp) -> list:
    """Номер модели, выбранной PIT-правилом на дату d_star (по парам t⁺ ≤ d_star), по зёрнам."""
    _, picks = pit_select(models)
    return [int(p[p.index <= d_star].iloc[-1]) for p in picks]


# ---- тест 2019 заморожен -----------------------------------------------------------------------------------------------------------------------------
def t19_raw() -> list:
    """Ряды отдельного прогона GF175 (2017–2019, сырой f), как в h5lib.t19_frames."""
    out = []
    for s in K.SEEDS:
        d = K._read(Path(str(K.T19).format(s=s)))
        d["tp"] = pd.to_datetime(d["tp"])
        out.append(K.guard(d, pd.Timestamp("2020-02-10")).sort_values(["date", "ticker"]).reset_index(drop=True))
    return out


def t19_frozen(raw: list, cand: list | None) -> tuple:
    """(кадры 2019 с замороженным КЛ1, множители): g = геом. среднее f GF175 (ряд отдельного прогона) и f кандидата (dev-ряд, шаги 2017–2019); cand None — сама база.
    КЛ1 — `calib.frozen_factor` на пуле строк 2017–2018 (как h5lib.t19_frames: пул — строки года < 2019, закрытые пары t⁺ ≤ 2018-12-31)."""
    out, cs = [], []
    for i, d in enumerate(raw):
        f = d["f"].to_numpy(float)
        if cand is not None:
            c = cand[i] if len(cand) == len(raw) else cand[0]
            m = d[["date", "ticker"]].merge(c[["date", "ticker", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")
            assert m["f"].notna().all(), "кандидат не покрывает 2017–2019"
            f = np.exp(0.5 * np.log(f) + 0.5 * np.log(m["f"].to_numpy(float)))
        q = d.assign(f=f)
        k = calib.frozen_factor(q[q["year"] < 2019].reset_index(drop=True))
        t = q[q["year"] == 2019].reset_index(drop=True)
        out.append(t.assign(F=t["f"].to_numpy(float) * k)[["date", "ticker", "rv", "tp", "F"]])
        cs.append(k)
    return out, cs


def t19_row(fr: list) -> dict:
    L = K.losses(fr, "F")
    tail = (L["tp"] > LAST19).to_numpy()
    mt = tail & (L["ticker"] == "MTLR").to_numpy()
    return {"тест 2019 заморожен": K.m17(L), "вклад хвоста": K.contrib(L, tail), "вклад хвоста MTLR": K.contrib(L, mt), "вклад хвоста без MTLR": K.contrib(L, tail & ~mt),
            "М17 без хвоста": K.m17(L[~tail])}
