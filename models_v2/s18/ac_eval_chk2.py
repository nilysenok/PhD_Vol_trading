"""Проверки S-AC-EVAL, продолжение (`ac_eval_chk`): `holm_indep` (независимый Холм), `p_key` (порядок ключа `S.AC.eval` и таблиц, № 30; хэши; N из ключа `S.AC.registered`), `problems_2x2` (E.G2 на записанных таблицах), `known_answer_2x2`
(известный ответ (i), (ii), (iii-о), (iii-н), I на синтетических рядах потерь + мутанты AC-M22: S-ACO / S-ACT перепутаны, угол I по S-ACT вместо S-RCK, знак; AC-M31: N Холма = 13 строк — каждый обязан быть пойман). Только чтение."""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_gd as GD
from models_v2.s18 import ac_eval_tab as T

AC = "S-AC"
MARK = "# исследовательский результат на изученной истории, не независимое подтверждение; эксперимент предложен после результатов AL (Ж-270, AL-DEC-0д), Ж-271"


def holm_indep(p, N: int) -> np.ndarray:
    o, out, run = np.argsort(p, kind="stable"), np.zeros(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (N - r) * p[i]))
        out[i] = run
    return out


def p_key(t: dict, rep, ckpt, tx: dict) -> list:
    from models_v2.s18 import ac_eval as E
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k = cp.get(C.KEY)
    if not k:
        return ["ключа S.AC.eval нет"]
    pt = lambda s: dt.datetime.strptime(s, "%d.%m.%Y %H:%M:%S")  # noqa: E731
    bad = ["S.AC.eval не позже регистрации S.AC.registered"] * (not (C.REG in cp and pt(cp[C.REG]["registered_at"]) < pt(k["written_at"])))
    first = min((dt.datetime.fromtimestamp((rep / n).stat().st_mtime) for n in tx if (rep / n).exists()), default=None)
    bad += ["ключ S.AC.eval позже самой ранней таблицы"] * (first is not None and pt(k["written_at"]) > first.replace(microsecond=0) + dt.timedelta(seconds=1))
    bad += ["хэш таблицы %s ≠ ключу" % n for n, v in tx.items() if k["outputs"].get(n) != hashlib.sha256(v.encode("utf-8")).hexdigest()]
    bad += ["n_holm в ключе S.AC.eval ≠ S.AC.registered"] * ((k.get("n_holm"), k.get("n_holm_wide")) != (cp[C.REG]["n"], cp[C.REG]["n_wide"]))
    d = pd.read_csv(rep / "S_AC_DEC.csv", comment="#").set_index("id") if (rep / "S_AC_DEC.csv").exists() else None
    bad += ["решение и ответ в ключе ≠ таблице DEC"] * (d is not None and (k.get("decision"), k.get("answer")) != (str(d.loc["AC-DEC", "value"]), str(d.loc["ответ Ж-271", "value"])))
    bad += ["2 × 2 в ключе ≠ таблице STATS"] * (k.get("two_by_two") != E.two_by_two(t["stats"]))
    return bad + ["первая строка таблицы не пометка"] * (not all(v.startswith(MARK) for v in tx.values()))


def problems_2x2(rep, ckpt) -> list:
    """E.G2 на записанных таблицах: четыре разности и I из S_AC_STATS равны своим определениям через QLIKE S_AC_TABLE; плюс известный ответ с мутантами."""
    rd = lambda n: pd.read_csv(rep / n, comment="#")  # noqa: E731
    q, st = rd("S_AC_TABLE.csv").set_index("series")["qlike"], rd("S_AC_STATS.csv")
    m, bad = st[st["kind"] == "main"].set_index(["series", "base"]), []
    for lab, h, b, _w in GD.TWO:
        bad += ["%s: Δ ≠ 100·(Q(%s) − Q(%s))/Q(%s)" % (lab, h, b, b)] * (abs(m.loc[(h, b), "delta_pct"] - 100.0 * (q[h] - q[b]) / q[b]) > 1e-9)
    i = 100.0 * ((q[AC] - q["S-ACT"]) - (q["S-ACO"] - q["S-RCK"])) / q["S-ACT"]
    bad += ["I: Δ ≠ [Q(S-AC) − Q(S-ACT)] − [Q(S-ACO) − Q(S-RCK)] в % Q(S-ACT)"] * (abs(m.loc[(AC, T.I), "delta_pct"] - i) > 1e-9)
    return bad + known_answer_2x2()


def _synth(n: int = 600, seed: int = 3) -> tuple:
    rng = np.random.default_rng(seed)
    z = lambda m: m + (lambda e: e - e.mean())(rng.normal(0, 0.05, n))  # noqa: E731
    ls = {"S-RCK": z(1.0), "S-ACT": z(0.9), "S-ACO": z(0.95), "S-AC": z(0.8), "S-ACP": z(0.9)}
    return ls, pd.bdate_range("2018-01-04", periods=n)


def known_answer_2x2() -> list:
    ls, tp = _synth()
    bad, allm = [], np.ones(600, bool)
    want = {("S-ACT", "S-RCK"): -10.0, (T.AC, "S-ACO"): 100 * (0.8 - 0.95) / 0.95, ("S-ACO", "S-RCK"): -5.0, (T.AC, "S-ACT"): 100 * (0.8 - 0.9) / 0.9, (T.AC, T.I): 100 * ((0.8 - 0.9) - (0.95 - 1.0)) / 0.9}
    get = lambda q, h, b: T._pair(q, tp, allm, h, b, "main", "M")["delta_pct"]  # noqa: E731
    for (h, b), w in want.items():
        bad += ["известный ответ %s|%s: %.6f ≠ %.6f" % (h, b, get(ls, h, b), w)] * (abs(get(ls, h, b) - w) > 1e-9)
    sw = dict(ls, **{"S-ACT": ls["S-ACO"], "S-ACO": ls["S-ACT"]})                                      # AC-M22: S-ACO и S-ACT перепутаны
    ang = dict(ls, **{"S-RCK": ls["S-ACT"]})                                                           # AC-M22: угол I по S-ACT вместо S-RCK
    mut = {"AC-M22 перестановка": get(sw, T.AC, T.I), "AC-M22 угол": get(ang, T.AC, T.I), "AC-M22 знак": -get(ls, T.AC, T.I)}
    bad += ["мутант %s не пойман" % k for k, v in mut.items() if abs(v - want[(T.AC, T.I)]) < 1e-9]
    p = np.array([0.001] * 4 + [0.5] * 9)
    bad += ["мутант AC-M31 (N Холма = 13 строк) не пойман"] * (np.allclose(holm_indep(p, 13), holm_indep(p, 881)))
    return bad
