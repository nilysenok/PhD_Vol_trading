"""W8_X: W8_CELLS — четыре клетки U (S-RCK, W1-A, W6-Q2, W8-U1) и сравнения, каждое в своей базе (план разд. 4, команда U).
Строки «new» — из W8_MAIN (новые испытания волны, Холм N или Бонферрони N ключа U). Строки «prior» — выписка из `W1/A/EVAL_STATS.csv` и `W6/Q/EVAL_STATS.csv` (прежние результаты с источником, sha и прежним N;
не пересчёт и не новые испытания). Взаимодействие и разность Δ не считаются (проценты не складываются)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import w8x_cfg as G

COLS = ["section", "series", "base", "n", "qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot", "p_holm_N", "n_holm", "source", "source_sha256", "note"]
CELLS = ("S-RCK", "W1-A", "W6-Q2", "W8-U1")
NEW = (("W8-U1", "W1-A", "main"), ("W8-U1", "S-RCK", "family"), ("W8-U1", "W6-Q2", "reference"))
NEWNOTE = {"main": "главная строка H-U:A: Холм N 1038 ключа S.W8.U.registered", "family": "строка семейства H-U2 (Холм N 1038 оценщика)", "reference": "справочно: Бонферрони N 1038, не механизм"}


def _blank() -> dict:
    return {c: np.nan for c in COLS}


def prior_rows() -> list:
    rows = []
    for chan, name, path, hyp in G.PRIOR:
        st = pd.read_csv(path, comment="#")
        f = st[(st["kind"] == "main") & (st["window"] == "M") & (st["hypothesis"] == hyp)]
        if len(f) != 1 or f.iloc[0]["series"] != name or f.iloc[0]["base"] != "S-RCK":
            raise SystemExit("%s: строка %s (%s против S-RCK) не найдена однозначно — отказ" % (path.name, hyp, name))
        r = f.iloc[0]
        rows.append({**_blank(), "section": "prior", "series": chan, "base": "S-RCK", "n": int(r["n"]), **{k: float(r[k]) for k in ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot", "p_holm_N")},
                     "n_holm": int(r["n_holm"]), "source": "%s (%s)" % (path.relative_to(G.ROOT), hyp), "source_sha256": G.sha(path), "note": "прежний результат, N прежней волны; не пересчёт и не новое испытание W8"})
    return rows


def cells(main: pd.DataFrame, ls: dict) -> pd.DataFrame:
    u = main[main["team"] == "U"]
    rows = [{**_blank(), "section": "cell", "series": s, "n": len(ls[s]), "qlike_h": float(ls[s].mean()), "note": "клетка; QLIKE на 2198 датах"} for s in CELLS]
    for h, b, kind in NEW:
        f = u[(u["series"] == h) & (u["base"] == b) & (u["kind"] == kind)]
        if len(f) != 1:
            raise SystemExit("строка %s против %s (%s) команды U не найдена однозначно — отказ" % (h, b, kind))
        r = f.iloc[0]
        rows.append({**_blank(), "section": "new", "series": h, "base": b, **{k: r[k] for k in ("n", "qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot", "p_holm_N", "n_holm")},
                     "source": "W8_MAIN.csv (%s)" % r["hypothesis"], "note": NEWNOTE[kind]})
    return pd.DataFrame(rows + prior_rows(), columns=COLS)
