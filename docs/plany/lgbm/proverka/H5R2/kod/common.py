"""Общая подготовка проверки: данные, замороженный протокол теста 2019, таблицы автора, запись результатов."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SP = Path(__file__).resolve().parent  # каталог кода (scratch/prov_h5 или docs/plany/lgbm/proverka/H5R2/kod)
OUT_SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h5/out")
sys.path.insert(0, str(SP))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import plib as Q  # noqa: E402

OUTD = Q.ROOT / "docs/plany/lgbm/proverka/H5R2"
AUTH = Q.ROOT / "docs/plany/lgbm/gipotezy_h5_r2/diag"
OUT_SCRATCH.mkdir(parents=True, exist_ok=True)
D19 = pd.Timestamp("2019-12-30")


def author(name: str, stage: str = "H5-7") -> pd.DataFrame:
    d = pd.read_csv(AUTH / name)
    return d[d["ступень"] == stage].reset_index(drop=True) if "ступень" in d.columns else d


def save_json(name: str, obj) -> None:
    (OUT_SCRATCH / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float))


def setup() -> dict:
    P = Q.panel()
    fr = Q.dev_frames(P)
    A = Q.anchor_col(P)
    la = Q.la_of(fr[0], A)
    Fs, Gs, Ws = Q.run_dev(fr, la)
    return {"P": P, "fr": fr, "A": A, "la": la, "Fs": Fs, "Gs": Gs, "Ws": Ws,
            "Lb": Q.loss_frame(fr[0], Fs), "Lc": Q.loss_frame(fr[0], Gs)}


# ---- замороженный протокол теста 2019 ----------------------------------------------------------------------------------------------------
def t19_raw(P: pd.DataFrame) -> list:
    out = []
    for s in Q.SEEDS:
        d = Q._read(Q.T19.format(s=s))
        d["tp"] = pd.to_datetime(d["tp"])
        Q.guard(d, pd.Timestamp("2020-02-10"))
        m = d.merge(P[["date", "ticker", "tp", "y"]].rename(columns={"tp": "tp_p"}), on=["date", "ticker"], how="left", validate="one_to_one")
        assert (m["tp"] == m["tp_p"]).all() and np.allclose(m["rv"], m["y"], rtol=1e-12), "t19: tp/rv не совпали с панелью"
        out.append(d.rename(columns={"rv": "y"}))
    return out


def frozen_one(d: pd.DataFrame, A: pd.DataFrame, la_override=None, fixed_w=None) -> dict:
    """Один ряд зерна: F пула (КЛ1 PIT, t⁺ ≤ 2018-12-31) и 2019 года (КЛ1 заморожен на 2018-12-31), срез с w по парам t⁺ ≤ 2018-12-31."""
    hist = d[d["year"] < 2019].sort_values(["date", "ticker"]).reset_index(drop=True)
    assert hist["date"].max() <= Q.DSTAR
    c = float(Q.kl1(hist["date"], hist["tp"], hist["y"], hist["f"], d_query=[np.datetime64(Q.DSTAR, "ns")])[0])
    key = pd.DataFrame({"date": hist["date"], "ticker": hist["ticker"], "Fh": hist["f"].to_numpy(float) * Q.kl1(hist["date"], hist["tp"], hist["y"], hist["f"])})
    te = d[d["year"] == 2019].sort_values(["date", "ticker"]).reset_index(drop=True)
    z = pd.concat([hist.assign(part="pul"), te.assign(part="test")], ignore_index=True).sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
    isT = (z["part"] == "test").to_numpy()
    Fk = z[["date", "ticker"]].merge(key, on=["date", "ticker"], how="left")["Fh"].to_numpy(float)
    F = np.where(isT, z["f"].to_numpy(float) * c, Fk)
    la = Q.la_of(z, A) if la_override is None else la_override(z)
    st = Q.Step(z["date"], z["tp"], z["y"], clip=Q.DSTAR)
    w = st.pick(F, la, fixed=fixed_w)
    G = st.apply(F, la, w)
    return {"z": z, "isT": isT, "F": F, "G": G, "w": w[st.codes], "c": c, "st": st, "npairs": st.npairs_d[st.codes]}


def frozen_all(raw: list, A: pd.DataFrame, **kw) -> list:
    return [frozen_one(d, A, **kw) for d in raw]


def test_losses(res: list, col: str) -> pd.DataFrame:
    """Строки part == test: потери по зёрнам усреднены; ключи date, ticker, tp."""
    z0 = res[0]["z"][res[0]["isT"]].reset_index(drop=True)
    for r in res[1:]:
        z = r["z"][r["isT"]]
        assert (z["date"].to_numpy() == z0["date"].to_numpy()).all() and (z["ticker"].to_numpy() == z0["ticker"].to_numpy()).all()
    L = z0[["date", "ticker", "tp"]].copy()
    y = z0["y"].to_numpy(float)
    L["L"] = np.mean([Q.qlike(y, r[col][r["isT"]]) for r in res], axis=0)
    return L


def tail_masks(L: pd.DataFrame) -> tuple:
    tail = (pd.to_datetime(L["tp"]) > D19).to_numpy()
    mt = (L["ticker"] == "MTLR").to_numpy()
    return tail, mt


def contrib(L: pd.DataFrame, mask) -> float:
    n = L.groupby("ticker")["L"].size()
    s = L["L"].where(np.asarray(mask), 0.0).groupby(L["ticker"]).sum()
    return float((s / n).mean())
