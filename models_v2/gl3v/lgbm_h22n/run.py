"""Весь расчёт листа: ряды членов → ансамбли под слоями → условия карточек → таблицы. Файлов не пишет (запись и сверка — `outputs`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22c.env import Env
from models_v2.gl3v.lgbm_h22n import ens, store

REPO = store.REPO
SAVED_ENS = "data/regen/gl3v_lgbm/h22c/MON_ALL.h22.dev.parquet"  # сохранённый ENS под всеми слоями (этой копии)
M17_ENS = 0.434459
NEW = ("H29", "H30", "H31")


def nest(e: Env, S: dict, saved_path=None) -> dict:
    """Вложение (G4): вес 0 даёт ENS побитно; ENS этого листа равен сохранённому ряду MON_ALL (saved_path — для тестов); М17 ENS."""
    D = e.D
    saved = pd.read_parquet(saved_path or REPO / SAVED_ENS)
    saved = saved.set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(D[["date", "ticker"]])).to_numpy()
    w0 = ens.ens3(D["f3"].to_numpy(), D["mon"].to_numpy(), D["s10"].to_numpy(), 0.0)
    return {"w0_pre_max_abs": float(np.abs(w0 - S["ENS.pre"]).max()), "ens_vs_saved_max_abs": float(np.abs(S["ENS.ALL"] - saved).max()), "m17_ens": ens.own_m17(D, S["ENS.ALL"])}


def base_world(root, log: list) -> tuple:
    """(Env, S с ENS и контролем «копия MON», строка и условия контроля)."""
    e = Env(root, log, eq=False)
    D, S = e.D, {}
    mon_s = {s: D[f"m{s}"].to_numpy() for s in SEEDS}
    ens.add_series(e, S, "ENS", D["mon"].to_numpy(), mon_s, 0.0)
    ens.add_series(e, S, "CTL", D["mon"].to_numpy(), mon_s, 1 / 3)
    return e, S


def build(root, out=store.OUT, only: tuple = NEW, saved_path=None) -> dict:
    """Таблицы листа по готовым рядам членов (нет шага с текущим ключом — отказ)."""
    log: list = []
    e, S = base_world(root, log)
    D = e.D
    ctl_row, ctl_v = ens.judge(e, S, "CTL", D["mon"].to_numpy(), None)
    rows, verd, metas, raw = [ctl_row], list(ctl_v), [], {}
    for name in only:
        frames, ms = store.load_member(name, root, out)
        xs = {s: ens.align(D, frames[s]) for s in SEEDS}
        x = ens.geo(list(xs.values()))
        raw[name], metas = x, metas + ms
        if not np.isfinite(x).all() or not all(np.isfinite(v).all() for v in xs.values()):
            r, v = ens.nonfinite(name, x)
        else:
            ens.add_series(e, S, name, x, xs, 1 / 3)
            r, v = ens.judge(e, S, name, x, ctl_row["эффект_%"])
        rows, verd = rows + [r], verd + v
    meta = pd.DataFrame([{"member": mm["member"], "seed": mm["seed"], "year": mm["year"], "n_models": mm["n_models"], "n_trees": "/".join(map(str, mm["n_trees"])), "n_fit": mm["n_fit"],
                          "max_tp_fit": mm["max_tp_fit"], "n_nonfinite": mm["n_nonfinite"], "wall_s": mm["wall_s"], "n_jobs": mm["n_jobs"], "lightgbm": mm["lightgbm"],
                          "key12": mm["key"][:12], "code_sha12": mm["code_sha"][:12], "data_sha12": mm["data_sha"][:12]} for mm in metas])
    return {"e": e, "S": S, "raw": raw, "rows": pd.DataFrame(rows), "verdict": pd.DataFrame(verd), "meta": meta, "nest": nest(e, S, saved_path),
            "reads": pd.DataFrame(log).drop_duplicates().sort_values("file").reset_index(drop=True), "only": only}


def series_frames(R: dict) -> dict:
    """Ряды на диск: ансамбль-3 под слоями (`<имя>_ALL`, контроль CTL_ALL) и собственный ряд члена (`<имя>_RAW`, геом. среднее зёрен)."""
    D, out = R["e"].D, {}
    for n in ("CTL",) + tuple(k for k in R["only"] if f"{k}.ALL" in R["S"]):
        out[f"{n}_ALL"] = D[["date", "ticker", "rv"]].assign(f=R["S"][f"{n}.ALL"])
    for n, x in R["raw"].items():
        out[f"{n}_RAW"] = D[["date", "ticker", "rv"]].assign(f=x)
    return out
