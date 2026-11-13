"""Проверка Y.G4 листа AM-SYN (`am_syn --check`): CSV и ключ `S.AM.SYN` против пересчёта g_s, k, Q_or, допуска и оракула. Только чтение (обёртка `run` — `am_syn_chk`)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import json
import re

import numpy as np
import pandas as pd

from models_v2.s18 import am_syn as S
from models_v2.s18 import r_loss as RL

CKPT = S.ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"


def _oracle(v: dict, key: dict) -> list:
    """oracle_dq_pct: пересчёт Qo независимо от `one_rep` — Qo = mean_{активные}(Z − ln Z − 1) (при Y = F*·Z), и через ℓ(Y, +ln F*) из `lnM`; сверка с таблицей."""
    w, bad = S.world(), []
    for name, th in (("mem", S.theta_mem(key["k"])), ("real", S.theta_mem(key["k_real"])), ("level", S.LEVEL), ("null", (0.0,) * 6)):
        zs = [S.noise_of(r) for r in range(key["reps"])]
        lnstar = w["lnf0"] if name == "null" else w["lnf0"] + w["pi"] * S.lnM("AM", th)
        q1 = float(np.mean([(z - np.log(z) - 1.0)[w["act"]].mean() for z in zs]))
        q2 = float(np.mean([RL.ell((np.exp(lnstar) * z)[w["act"]], lnstar[w["act"]]).mean() for z in zs]))
        qt = v["S.%s.AMT.Q" % name]
        dq = 100 * (q1 - qt) / qt
        print("оракул %-5s: Qo %.6f (через ℓ(Y, +ln F*): %.6f); oracle_dq_pct = %+.4f %% (таблица %+.4f %%)" % (name, q1, q2, dq, v["S.%s.oracle_dq_pct" % name]))
        if abs(q1 - q2) > 1e-12 or abs(dq - v["S.%s.oracle_dq_pct" % name]) > 1e-9:
            bad.append("%s: oracle_dq_pct в CSV ≠ независимому пересчёту (или знак ln F* перевёрнут)" % name)
    return bad


def check_syn() -> list:
    if not S.CSV.exists():
        return ["нет %s (сначала --write)" % S.CSV.name]
    df = pd.read_csv(S.CSV, dtype=str)
    v = {k: float(x) for k, x in zip(df["key"], df["value"])}
    key = json.loads(CKPT.read_text(encoding="utf-8")).get(S.KEY)
    if key is None:
        return ["в CHECKPOINT нет ключа %s" % S.KEY]
    bad, pl = [], S.plan(key["reps"])
    for k, g in pl["g_s"].items():
        print("g_s(k=%g) = %.6g (%.3f %% Q_or)" % (k, g, 100 * g / pl["Q_or"]))
        if abs(v["A.g_s.%g" % k] - g) > 1e-12 or abs(key["g_s"]["%g" % k] - g) > 1e-12:
            bad.append("g_s(%g) в CSV или ключе ≠ пересчёту" % k)
    if abs(v["A.Q_or"] - pl["Q_or"]) > 1e-12 or (v["A.k"], v["A.k_real"]) != (pl["k"], pl["k_real"]) or (key["k"], key["k_real"]) != (pl["k"], pl["k_real"]):
        bad.append("Q_or или выбранный k в CSV/ключе ≠ пересчёту")
    print("Q_or %.6g; выбранный k = %g (k_real %g)%s" % (pl["Q_or"], pl["k"], pl["k_real"], "; максимум в границах" if pl["bound"] else ""))
    adm = S.admission(v)
    for k in ("a", "v", "admitted", "a_vals", "v_vals"):
        if key.get(k) != adm[k]:
            bad.append("ключ %s: %s = %r ≠ выведенному из CSV %r" % (S.KEY, k, key.get(k), adm[k]))
    if (key.get("share_min"), key.get("null_min_pct")) != (0.15, -0.15) or (S.SHARE_MIN, S.NULL_MIN) != (0.15, -0.15):
        bad.append("пороги допуска ≠ 0,15 и −0,15 %")
    if key.get("csv_sha256") != hashlib.sha256(S.CSV.read_bytes()).hexdigest():
        bad.append("sha256 CSV ≠ ключу")
    if not re.fullmatch(r"[0-9a-f]{64}", key.get("spec_sha256", "")):
        bad.append("нет sha256 спецификации")
    print("(а) share_s %.3f (≥ 0,15), Δ(AM−AMT) %+.3f %%, Δ(AM−AMP) %+.3f %% → %s" % (*adm["a_vals"].values(), "пройден" if adm["a"] else "НЕ пройден"))
    print("(в) Δ(AM−AMT) %+.3f %%, Δ(AMP−AMT) %+.3f %%, Δ(AMX−AMT) %+.3f %% (≥ −0,15 %%) → %s" % (*adm["v_vals"].values(), "пройден" if adm["v"] else "НЕ пройден"))
    for k, x, s in zip(df["key"], df["value"], df["status"]):
        if k.startswith(("S.level.AM.dq", "S.real.AM.dq", "S.real.AM.share", "S.mem.AMX", "S.mem.AMP")) and k.split(".")[-1] in ("dq_pct", "share_s"):
            print("  [диагностика] %s = %.4g" % (k, float(x)))
    return bad + _oracle(v, key)
