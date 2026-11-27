"""T1 C3B_ADD1 (после просмотра): таблицы dev сильного контроля HAR-C из сохранённых рядов (CSV в docs/otchety/gl3v/T1/C3B/, префикс add1_). Только читает; пишет write_dev()."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, evalq
from models_v2.gl3v.t1 import engine, feat, rules
from models_v2.gl3v.t1c3b import ad_engine as E, cb_spec, cb_tables

DOCS = cb_tables.DOCS
NAMES = ("K6x0", "B0")  # базы: без проверяемого блока C и FINAL
# числа проверяющего (`VERIFY_R3_HG.md`, «Оценка контроля», строка «сильный контроль»): h -> (Δ RC против K6x0, среднее сдвигов против K6x0, макс сдвигов, p перестановок)
VERIFIER = {5: (1.11, -0.16, 0.28, 0.048), 22: (0.16, None, 0.24, 0.095)}


def ev(id: str, h: int, draw: int | None = None) -> pd.DataFrame:
    return cb_tables.ev(id, h, draw)


def frames(h: int) -> dict:
    fr = {"K6x0": ev(cb_spec.REFS["K6x0"], h), "B0": ev(cb_spec.REFS["B0"], h), "RC": ev(E.PFX + "RC", h)}
    fr.update({f"SC{j:02d}": ev(E.PFX + "SC", h, j) for j in range(cb_spec.K_DRAWS)})
    return fr


def rows_for(h: int) -> tuple:
    L = evalq.align(frames(h))
    rows, draws = [], []
    for base in NAMES:
        m = rules.metrics(L, base, "RC", h)
        q0 = float(evalq.d1(L, [base]).iloc[0])
        d = [evalq.rel_adv(float(evalq.d1(L, [f"SC{j:02d}"]).iloc[0]), q0) for j in range(cb_spec.K_DRAWS)]
        cs = cb_tables.ctrl_summary(d, m["delta"])
        rows.append({"h": h, "base": base, **{k: v for k, v in m.items() if k not in ("year_delta", "t_nw", "p1_rev")}, **cs,
                     "ctrl_share_pct": 100 * cs["ctrl_mean"] / m["delta"] if m["delta"] else float("nan")})
        draws += [{"h": h, "base": base, "draw": j, "delta": v} for j, v in enumerate(d)]
    return rows, draws, L


def jblock_table() -> pd.DataFrame:
    """Доля нулей J (ln с границей 1e-10 → −23,03) в панели dev по столбцам блока К0; число NaN исходного файла до заполнения; медиана заполнения."""
    p = engine.panel("dev")
    raw = pd.read_parquet(data.FEATURES_DISS, columns=["date"] + feat.JB)
    raw["date"] = pd.to_datetime(raw["date"])
    dev = raw[raw["date"] <= data.CUT["dev"]]
    med = raw[raw["date"] <= data.MEDIAN_TRAIN_END][feat.JB].median()
    return pd.DataFrame([{"column": c, "share_le_1e-10": float((p[c] <= feat.EPS).mean()), "ln_sentinel": float(np.log(feat.EPS)), "nan_before_fill_dev_rows": int(dev[c].isna().sum()),
                          "median_fill_value": float(med[c])} for c in feat.JB])


def build_dev() -> dict:
    stage, draws, m17 = [], [], []
    for h in cb_spec.H2:
        r, d, L = rows_for(h)
        stage += r
        draws += d
        names = ["K6x0", "B0", "RC"]
        T = cb_tables.m17_rows(L, names, cb_tables.DEV, h)
        m17.append(T)
    ver = pd.DataFrame([{"h": h, "delta_RC_vs_K6x0": v[0], "mean_shifts_vs_K6x0": v[1], "max_shifts_vs_K6x0": v[2], "p_perm": v[3]} for h, v in VERIFIER.items()])
    return {"add1_stage.csv": pd.DataFrame(stage).to_csv(index=False), "add1_draws.csv": pd.DataFrame(draws).to_csv(index=False),
            "add1_m17.csv": pd.concat(m17, ignore_index=True).to_csv(index=False), "add1_jblock.csv": jblock_table().to_csv(index=False),
            "add1_verifier.csv": ver.to_csv(index=False)}


def write_dev() -> None:
    for name, text in build_dev().items():
        (DOCS / name).write_text(text)
