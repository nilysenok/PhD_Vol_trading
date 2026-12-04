"""HARJ-ITOG2: ряды версии. Пересчёт движком `harj_pod` (dev, full, отдельный прогон 2019) с записью ŷ до фильтра и границ фильтра (lo, hi, среднее цели обучения бумаги и якоря) — движок не правится:
обёртывается `pd_dvizhok.fit_ticker`, границы считаются здесь же по обучающей цели. Контроль: пересчёт равен рядам `data/regen/gl3v/HARJ/POD/K11/` и числам `POD/K11/STUPENI.csv` до 1e-12."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_itog import it_filtr as IF
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_pod import pd_dvizhok as E

from . import i2_metr as M, i2_spec as S

def capture(call, dates: np.ndarray):
    """Выполняет `call()` (движок) и возвращает (кадр, сведения) + yhat, lo, hi, mean, cat: категория замены (`harj_itog.it_filtr.category`); признак замены движка обязан совпасть с границами."""
    parts, orig = [], E.fit_ticker

    def fit(X, yt, tr, te, tk, t, c, label):
        j, z, repl, zraw, meta = orig(X, yt, tr, te, tk, t, c, label)
        y = yt[tr[tk[tr] == t]]
        parts.append(pd.DataFrame({"ticker": tk[j], "date": dates[j], "yhat": zraw, "lo": float(y.min()), "hi": float(y.max()), "mean": float(y.mean())}))
        return j, z, repl, zraw, meta

    with mock.patch.object(E, "fit_ticker", fit):
        fr, info = call()
    out = fr.merge(pd.concat(parts, ignore_index=True), on=["ticker", "date"], how="left", validate="one_to_one")
    cat = IF.category(out)
    assert ((cat != IF.CATS[0]) == out["repl"].to_numpy()).all(), "признак замены не совпал с границами фильтра"
    return out.assign(cat=cat), info


def recompute(c, p_full: pd.DataFrame, p_dev: pd.DataFrame) -> dict:
    """{('full'|'dev'|'test', h): кадр} — движок `harj_pod` (прогноз dev/full и отдельный прогон 2019)."""
    Z = {}
    for h in S.HORIZONS:
        Z[("full", h)], _ = capture(lambda h=h: E.forecast(p_full, c, h, "full"), p_full["date"].to_numpy())
        Z[("dev", h)], _ = capture(lambda h=h: E.forecast(p_dev, c, h, "dev"), p_dev["date"].to_numpy())
        Z[("test", h)], _ = capture(lambda h=h: E.run_test(p_full, c, h), p_full["date"].to_numpy())
    return Z


def panels() -> tuple:
    return D.load_panel("full"), D.load_panel("dev")


def stored(scope: str, h: int) -> pd.DataFrame:
    return pd.read_parquet(S.pod_test(h) if scope == "test" else S.pod_series(h, scope))


def compare(fr: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Ряд равен сохранённому: ключи, rv, tp, repl равны; f и f_nof — до 1e-12 (относительно)."""
    keys = bool(len(fr) == len(ref) and (fr["date"].to_numpy() == ref["date"].to_numpy()).all() and (fr["ticker"].to_numpy() == ref["ticker"].to_numpy()).all())
    if not keys:
        return {"ключи_равны": False, "ok": False, "max_отн_расхождение": float("nan"), "строк": [int(len(fr)), int(len(ref))]}
    rel = max(float(np.max(np.abs(fr[k].to_numpy() / ref[k].to_numpy() - 1.0))) for k in ("f", "f_nof"))
    same = bool(np.array_equal(fr["rv"].to_numpy(), ref["rv"].to_numpy()) and (fr["repl"].to_numpy() == ref["repl"].to_numpy()).all() and (pd.to_datetime(fr["tp"]).to_numpy() == pd.to_datetime(ref["tp"]).to_numpy()).all())
    return {"ключи_равны": True, "rv_tp_repl_равны": same, "max_отн_расхождение": rel, "строк": int(len(fr)), "ok": bool(same and rel <= S.TOL)}


def numbers(Z: dict) -> dict:
    """Шесть чисел и сопутствующие — как в `STUPENI.csv`: full, test, dev, full без замен, замены, валидация 2018."""
    return {"full": {h: M.m17(Z[("full", h)]) for h in S.HORIZONS}, "dev": {h: M.m17(Z[("dev", h)], "dev") for h in S.HORIZONS},
            "test": {h: M.m17(Z[("test", h)], years=[S.TEST_YEAR]) for h in S.HORIZONS}, "val": {h: M.m17(Z[("test", h)], years=[S.VAL_YEAR]) for h in S.HORIZONS},
            "nof": {h: M.m17(Z[("full", h)].assign(f=Z[("full", h)]["f_nof"])) for h in S.HORIZONS}, "repl": {h: int(Z[("full", h)]["repl"].sum()) for h in S.HORIZONS}}


STUPENI = {"full": "full_h{h}", "dev": "dev_h{h}", "test": "test2019_h{h}", "val": "val2018_h{h}", "nof": "full_bez_zamen_h{h}"}


def control(Z: dict) -> dict:
    """Сверка с `POD/K11`: ряды (dev, full, тест 2019 × три h) и числа `STUPENI.csv` — до 1e-12; замены — равны."""
    ser = {f"{sc}.h{h}": compare(Z[(sc, h)], stored(sc, h)) for sc in ("dev", "full", "test") for h in S.HORIZONS}
    st, num, nums = S.stupeni_row(), numbers(Z), {}
    for k, pat in STUPENI.items():
        for h in S.HORIZONS:
            ref = float(st[pat.format(h=h)])
            nums[f"{k}.h{h}"] = {"расчёт": num[k][h], "STUPENI": ref, "ok": bool(abs(num[k][h] - ref) <= S.TOL * max(1.0, abs(ref)))}
    for h in S.HORIZONS:
        nums[f"замен_full.h{h}"] = {"расчёт": num["repl"][h], "STUPENI": int(st[f"zameny_full_h{h}"]), "ok": num["repl"][h] == int(st[f"zameny_full_h{h}"])}
    d = S.dist(num["full"], num["test"])
    nums["D"] = {"расчёт": d, "STUPENI": float(st["D_%"]), "ok": bool(abs(d - float(st["D_%"])) <= S.TOL * 100)}
    ok = all(v["ok"] for v in ser.values()) and all(v["ok"] for v in nums.values())
    return {"ряды": ser, "числа": nums, "допуск": S.TOL, "ok": ok}
