"""S-RR-EVAL: проверки `--check` — только чтение. Ключ S.RR.eval ↔ таблицы; N Холма = N своей регистрации (М7, № 103, 178); Σ вкладов лет = Δ; коды RR-DEC и формулировки 5.5 выведены из таблиц заново и совпадают с таблицей и ключом;
подмена числа / кода / sha при согласованной подмене ловится (№ 182 б); ключ записан не позже таблиц (№ 30)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import rr_eval as E
from models_v2.s18 import rr_eval_cfg as C
from models_v2.s18 import rr_eval_chg as CH
from models_v2.s18 import rr_eval_dec as D
from models_v2.s18 import rr_eval_tab as T


def _key(ckpt: Path) -> dict:
    return json.loads(Path(ckpt).read_text(encoding="utf-8")).get(C.KEY) or {}


def problems(t: dict, inp: dict, rep: Path, ckpt: Path, tx: dict) -> list:
    k, bad = _key(ckpt), []
    own = json.loads(Path(ckpt).read_text(encoding="utf-8")).get(C.REG) or {}
    d = t["dec"].set_index("id")
    if not k:
        return ["нет ключа S.RR.eval"]
    bad += ["ключ outputs ≠ sha таблиц"] * (k.get("outputs") != {n: E._sha_text(v) for n, v in tx.items()})
    bad += ["N Холма в ключе ≠ S.RR.registered (М7)"] * (k.get("n_holm") != own.get("n") or k.get("n_holm_wide") != own.get("n_wide") or inp["N"] != own.get("n"))
    st = t["stats"]
    m = st[st["kind"] == "main"]
    bad += ["n_holm в таблице ≠ ключу"] * (not (m["n_holm"] == k.get("n_holm")).all() or len(m) != C.M_FAMILY)
    bad += ["Σ вкладов лет ≠ Δ (%.2e)" % t["identity"]] * (t["identity"] > 1e-12)
    bad += ["решение / ответ / П1 в ключе ≠ таблице"] * (k.get("decision") != d.loc["RR-DEC", "value"] or k.get("answer") != d.loc["ответ Ж-273", "value"] or k.get("p1") != bool(d.loc["П1", "passed"]))
    bad += ["числа гипотез в ключе ≠ таблице"] * (k.get("hyp") != E.hyp_numbers(st))
    bad += ["формулировки 5.5 в ключе ≠ таблице"] * (k.get("chg") != CH.texts(t["change"]))
    code, text, ans = D.decide(t["dec"], t["table"], st, CH.texts(t["change"]), t["guard"])
    bad += ["RR-DEC выведен не по таблицам"] * (d.loc["RR-DEC", "value"] != "RR-DEC-" + code or d.loc["RR-DEC", "text"] != text or ans != d.loc["ответ Ж-273", "value"])
    ts = [Path(rep) / n for n in E.OUTS if (Path(rep) / n).exists()]
    if ts and Path(ckpt).stat().st_mtime > min(p.stat().st_mtime for p in ts):
        bad.append("ключ S.RR.eval записан позже таблиц (№ 30)")
    bad += _qlike_by_rv(t, inp)
    return bad


def _qlike_by_rv(t: dict, inp: dict) -> list:
    """Оценка по обычной RV: QLIKE таблицы = среднее ℓ(rv реального, F) заново (М2)."""
    q = t["table"].set_index("series")["qlike"]
    bad = [k for k, f in inp["F"].items() if k in q.index and not np.isclose(q[k], float(np.mean(CH.ell(inp["rv"], f))), rtol=1e-12, atol=0)]
    rk = pd.read_parquet(C.RCK, columns=["rv"])["rv"].to_numpy(float) if Path(C.RCK).exists() and len(inp["rv"]) == C.N_D else inp["rv"]
    return (["QLIKE ряда ≠ пересчёту по RV: %s" % bad] * bool(bad)) + ["rv оценки ≠ rv rck.parquet"] * (not np.array_equal(rk, inp["rv"]))
