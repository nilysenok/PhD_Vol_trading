"""Р4-T4C3, часть 1: гибрид h1 на шкале О на всех ключах `FIX_h1.json` (толкование (48)). Цепочка и B0 заморожены на dev цикла 2 (D1 над B0 = L); ничего не подбирается.

  python3 -W ignore -m models_v2.gl3v.t4c3.h1 run   ворота (4 пары зарегистрированы) -> расчёт -> новые файлы -> результаты в реестр
Запускать через журнал: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task R4T4C3-h1-O ... -- python3 -W ignore -m models_v2.gl3v.t4c3.h1 run`.

Цель — RV панели (шкала О), каналы — ряды full как есть; D1 — гребневая QLIKE-поправка по `xD` (`c1_fit`, как на dev), обучение — пары с t⁺ ≤ конца предыдущего месяца.
↺ (48): на строках без состояния `xD` (нет сессии склада на дату d) F = B0 (канал L); такие строки в обучение D1 не входят (в цикле 2 они входили с z = 0).
Ряды: F, D1r (`xDr` вместо `xD`), C1k (к1, расширяющееся среднее ln RV × L1), C2k (19 блочных перестановок `xD`), каналы H, X, L, B0.
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.t4 import c1_final as FIN, c1_fit as F, c1_stage as S
from models_v2.gl3v.t4c2 import chan, fullrun as FR1, m10full as MF
from models_v2.gl3v.t4c3 import frame as FR, h1reg

OUT = chan.ROOT / "data/regen/gl3v/T4"
PKL, PQ = OUT / "T4C3H1.full_h1_O.pkl", OUT / "T4C3H1.full_h1_O.parquet"
YEARS, H, DEV_CUT = WINDOWS["full"], 1, pd.Timestamp("2021-12-31")


def d1_walk(fr, steps, lf0: np.ndarray, x: np.ndarray) -> np.ndarray:
    """ln F = ln F⁰ + ln A на строках с состоянием x; без состояния (NaN) — ln F⁰. Обучение — только закрытые пары со состоянием (≥ 252 сессий, иначе база)."""
    y, ok = fr["y"].to_numpy(float), np.isfinite(x)

    def fn(tr, te):
        trm = tr[ok[tr]]
        if S.nses(fr, trm) < S.MIN_CORR:
            return lf0[te], {"mean_a": 1.0}
        mu, sd = F.std_fit(x[trm][:, None])
        Xt = np.c_[np.ones(len(trm)), F.std_apply(x[trm][:, None], mu, sd)]
        g = F.fit_point(Xt, y[trm] / np.exp(lf0[trm]), F.LAM)
        Xr = np.c_[np.ones(len(te)), F.std_apply(x[te][:, None], mu, sd)]
        lnA, mean_a = F.apply_s(Xt @ g, Xr @ g)
        return np.where(ok[te], lf0[te] + lnA, lf0[te]), {"mean_a": mean_a}
    return S.walk(fr, steps, fn)[0]


def prepare():
    m10 = MF.load()
    fr = FR.with_state(FR.full_frame(H), m10)
    return fr, list(wf.walk(fr, "full", freq="M")), FR.channels(fr)["geo"], FR.hist_of(m10)


def series_of(fr, steps, comp: dict, b0: str, hist: dict) -> dict:
    x, xr = fr["xD"].to_numpy(float), fr["xDr"].to_numpy(float)
    return {"H": comp["H"], "X": comp["X"], "L": comp["L"], "B0": comp[b0], "F": d1_walk(fr, steps, comp[b0], x), "D1r": d1_walk(fr, steps, comp[b0], xr),
            "C1k": FIN.c1_control(fr, steps, hist)}


def c2_full(fr, steps, lf0, f_score: dict) -> dict:
    """к2: 19 прогонов D1 на блочно перемешанном состоянии `xD`; p по М17 (решение) и по D1 (рядом)."""
    x, m, d = fr["xD"].to_numpy(float), [], []
    for sd in range(1, FIN.N_PERM + 1):
        s = FR1.score1(fr, d1_walk(fr, steps, lf0, x[FIN.block_perm(fr, sd)]))
        m.append(s["m17"])
        d.append(s["d1"])
    n, nd = int(sum(v <= f_score["m17"] for v in m)), int(sum(v <= f_score["d1"] for v in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n, n_le_d1=nd, p=(1 + n) / (FIN.N_PERM + 1), p_d1=(1 + nd) / (FIN.N_PERM + 1))


def pit_check(fr, steps, ser: dict, b0: str) -> dict:
    """F на кадре, обрезанном по t⁺ ≤ 2021-12-31, побитно равен F полного кадра на тех же строках (будущее не меняет прошлое)."""
    keep = (fr["tp"] <= DEV_CUT).to_numpy()
    cut = fr[keep].reset_index(drop=True)
    f_cut = d1_walk(cut, list(wf.walk(cut, "full", freq="M")), ser["B0"][keep], cut["xD"].to_numpy(float))
    return dict(n_cut=int(keep.sum()), max_abs=float(np.abs(f_cut - ser["F"][keep]).max()))


def compute() -> dict:
    u = FR1.dev_unit()
    fr, steps, comp, hist = prepare()
    ser = series_of(fr, steps, comp, u["b0"], hist)
    tb = FR1.tables(fr, ser)
    c2 = c2_full(fr, steps, comp[u["b0"]], {"m17": float(tb["m17"]["F"]), "d1": float(tb["d1"]["F"])})
    return dict(h=H, scale="O", b0=u["b0"], chain=u["chain"], series={k: np.asarray(v) for k, v in ser.items()}, key=fr[["date", "ticker", "y", "tp"]].copy(),
                m17=tb["m17"], m17_no2022=tb["m17_no2022"], d1=tb["d1"], by_year=tb["by_year"], by_ticker=tb["by_ticker"], by_ticker_no2022=tb["by_ticker_no2022"],
                c2=c2, pit=pit_check(fr, steps, {k: np.asarray(v) for k, v in ser.items()}, u["b0"]), n_rows=len(fr), n_no_state=int(fr["xD"].isna().sum()),
                n_seeds=fr.attrs.get("n_seeds"), code_sha=h1reg.code_sha(), params_sha=h1reg.params_sha())


def save(r: dict) -> None:
    if r["pit"]["max_abs"] != 0.0:
        raise RuntimeError(f"PIT-сверка не побитная: {r['pit']}")
    with open(PKL, "xb") as f:
        pickle.dump(r, f)
    r["key"].rename(columns={"y": "rv"}).assign(**{f"f_{k}": np.exp(v) for k, v in r["series"].items()}).to_parquet(PQ, index=False)
    for i, v in zip(h1reg.IDS, (r["d1"]["F"], r["d1"]["D1r"], r["d1"]["C1k"], float(np.mean(r["c2"]["d1_perm"])))):
        reestr.record(i, float(v), h=H)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        h1reg.gate()
        if PKL.exists() or PQ.exists():
            raise FileExistsError("результат h1 шкалы О уже записан: перезапись отказана")
        res = compute()
        save(res)
        print("b0", res["b0"], "chain", res["chain"], "rows", res["n_rows"], "no_state", res["n_no_state"], "pit", res["pit"])
        print(pd.DataFrame({"m17": res["m17"], "m17_no2022": res["m17_no2022"]}).round(5))
        print("c2 p", res["c2"]["p"], "n_le", res["c2"]["n_le"])
    else:
        raise SystemExit(__doc__)
