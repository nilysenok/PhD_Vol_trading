"""W6_DX (Ж-283, 5а): синтетика с известным ответом для строк Q2L / H-R1 — направление, N из своего ключа (№ 103, 178), SPA, вердикт. Мир A: Q2 лучше Q2L на t ≈ 6,5 (p ≈ 6e-13; «1 − p обратной строки» даёт ошибку 3e-5); мир B: p ≈ 2e-3, N·p > 1.
`table` вызывается напрямую (`pairs` и `REG.CKPT` подменены monkeypatch: чужой ключ 5000 как приманка), боевые файлы не читаются на запись. Мутанты — копии `w6dx.py` в tmp_path."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import test_s18_w6dx_mut as M
import test_s18_w6dx_ver as V
from models_v2.s18 import w6dx as WD

N = 2198
MU = 0.0277


def world(mu: float) -> dict:
    rng = np.random.default_rng(7001)
    lb = 0.2 * np.exp(0.5 * rng.standard_normal(N))
    e, e2 = 0.2 * rng.standard_normal(N), 0.2 * np.random.default_rng(7002).standard_normal(N)
    return {"W7-Q2L": lb, "W5-P1": lb, "W6-Q2": lb - mu + e, "W6-Q1": lb - mu + e, "K2": lb + mu + e2}


def run_table(m, mp, tmp, ls, pairs, spa=None):
    ck = tmp / "ck.json"
    ck.write_text(json.dumps({"S.W6.Q.registered": {"n": 1026}, "S.W7.R.registered": {"n": 1027}, "S.W9.Z.registered": {"n": 5000}}), encoding="utf-8")
    mp.setattr(m.REG, "CKPT", ck)
    mp.setattr(m, "pairs", lambda ready: pairs(m))
    if spa is not None:
        mp.setattr(m.ET, "spa_blocks", lambda ls_, fam: {"W7-Q2L": (["W6-Q2"], {"p_c": spa})})
    try:
        return m.table(pd.DatetimeIndex(pd.bdate_range("2018-01-01", periods=N)), ls, True)
    except SystemExit:
        raise
    except Exception as e:      # noqa: BLE001
        raise AssertionError("table упал: %s: %s" % (type(e).__name__, str(e)[:80])) from e


def row(t, h, b):
    g = t[(t["series"] == h) & (t["base"] == b)]
    assert len(g) == 1, "строки %s против %s нет (направление строки H-R1 — Q2 против Q2L)" % (h, b)
    return g.iloc[0]


def rel(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * abs(float(b))


def s_n_keys(m, mp, tmp):
    ls = world(MU)
    t = run_table(m, mp, tmp, ls, lambda m_: [m_.H_R1, ("W7-Q2L", "K2"), ("W6-Q1", "W5-P1")], spa=1e-9)
    for (h, b), N_, kind in ((("W6-Q2", "W7-Q2L"), 1027, "Холм"), (("W7-Q2L", "K2"), 1027, "Бонф"), (("W6-Q1", "W5-P1"), 1026, "Бонф")):
        r, p = row(t, h, b), V.p_dm(ls[b], ls[h])
        assert p < 1e-9 and rel(r.p_dm, p), "%s|%s: p DM ≠ своему (направление / 1 − p): %.3e против %.3e" % (h, b, r.p_dm, p)
        assert rel(r.p_adj, min(1.0, N_ * p)) and str(N_) in r.adj and r.adj.startswith(kind if kind == "Холм" else "Бонферрони"), "%s|%s: p скорр. / N %d: %s" % (h, b, N_, r.adj)
    assert row(t, "W6-Q2", "W7-Q2L").family_hyp == "H-R1" and row(t, "W7-Q2L", "K2").family_hyp == ""


def s_spa_real_and_gate(m, mp, tmp):
    ls = world(MU)
    t = run_table(m, mp, tmp, ls, lambda m_: [m_.H_R1])
    r = row(t, "W6-Q2", "W7-Q2L")
    assert r.verdict.startswith("Q2 лучше Q2L; подтверждено") and r.p_spa_c < 0.05, "реальный SPA на мире A: %s" % r.verdict
    with mp.context() as c:
        t = run_table(m, c, tmp, ls, lambda m_: [m_.H_R1], spa=0.5)
    r = row(t, "W6-Q2", "W7-Q2L")
    assert r.p_spa_c == 0.5 and r.verdict.startswith("Q2 численно лучше Q2L; не подтверждено"), "p SPA 0,5 обязан блокировать «подтверждено»: %s" % r.verdict


def s_holm_gate(m, mp, tmp):
    ls = world(0.01)
    t = run_table(m, mp, tmp, ls, lambda m_: [m_.H_R1, ("W6-Q1", "W5-P1"), ("W7-Q2L", "K2")], spa=0.001)
    r, p = row(t, "W6-Q2", "W7-Q2L"), V.p_dm(ls["W7-Q2L"], ls["W6-Q2"])
    assert 1e-5 < p < 0.05 and r.p_adj == 1.0 and r.verdict.startswith("Q2 численно лучше Q2L; не подтверждено"), "p DM < 0,05, но p Холма N ≥ 0,05 — «подтверждено» запрещено: %s" % r.verdict
    assert row(t, "W6-Q1", "W5-P1").p_adj == 1.0 and row(t, "W7-Q2L", "K2").p_adj == 1.0, "Бонферрони обязан быть обрезан единицей (W6 и W7)"


HONEST = (s_n_keys, s_spa_real_and_gate, s_holm_gate)
AR = 'r = AT._row("full", "M", "", h, b, ls, tp, allm)'
MUT = {
    "y01_N_chuzhogo_klyucha": ([("N = _n_key(K_REG)", "N = _n_key(WQ.KEY)")], [s_n_keys]),
    "y02_N_maksimum_po_klyucham": ([("N = _n_key(K_REG)", 'N = max(v["n"] for v in C.read_cp(REG.CKPT).values() if isinstance(v, dict) and isinstance(v.get("n"), int))')], [s_n_keys]),
    "y03_N_chislo_strok": ([("N = _n_key(K_REG)", "N = 1")], [s_n_keys]),
    "y04_N_W6_iz_klyucha_W7": ([("N = _n_key(WQ.KEY)", "N = _n_key(K_REG)")], [s_n_keys]),
    "y05_H_R1_perevernuta": ([('("W6-Q2", "W7-Q2L")', '("W7-Q2L", "W6-Q2")')], [s_n_keys]),
    "y06_edinitsa_minus_p_obratnoj_stroki": ([(AR, AR + '\n        if (h, b) == H_R1:\n            r["p_dm"] = 1.0 - AT._row("full", "M", "", b, h, ls, tp, allm)["p_dm"]')], [s_n_keys]),
    "y07_SPA_ignoriruetsya": ([('AC.verdict(r["delta_pct"], padj, spa, "Q2L")', 'AC.verdict(r["delta_pct"], padj, None, "Q2L")')], [s_spa_real_and_gate]),
    "y08_SPA_po_obratnoj_pare": ([('[("H-R1",) + H_R1]', '[("H-R1", H_R1[1], H_R1[0])]')], [s_spa_real_and_gate]),
    "y09_verdikt_po_syromu_p": ([('AC.verdict(r["delta_pct"], padj, spa', 'AC.verdict(r["delta_pct"], r["p_dm"], spa')], [s_holm_gate]),
    "y10_Holm_zamenyon_syrym_p": ([('return float(S.holm_n([float(r["p_dm"])], N)[0]), "Холм N', 'return float(r["p_dm"]), "Холм N')], [s_n_keys]),
    "y11_Bonferroni_W6_bez_obrezki": ([('return min(1.0, N * float(r["p_dm"])), "Бонферрони min(1, %d·p), N из %s — верхняя граница, справочно" % (N, WQ.KEY)', 'return N * float(r["p_dm"]), "Бонферрони min(1, %d·p), N из %s — верхняя граница, справочно" % (N, WQ.KEY)')], [s_holm_gate]),
    "y12_Bonferroni_W7_bez_obrezki": ([('return min(1.0, N * float(r["p_dm"])), "Бонферрони min(1, %d·p), N из %s — верхняя граница, справочно" % (N, K_REG)', 'return N * float(r["p_dm"]), "Бонферрони min(1, %d·p), N из %s — верхняя граница, справочно" % (N, K_REG)')], [s_holm_gate]),
}


@pytest.mark.parametrize("fn", HONEST, ids=lambda f: f.__name__)
def test_honest(fn, monkeypatch, tmp_path):
    fn(WD, monkeypatch, tmp_path)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_mutant_caught(k, monkeypatch, tmp_path):
    edits, checks = MUT[k]
    m = M.attach(monkeypatch, tmp_path, "self", edits)
    why = None
    for i, c in enumerate(checks):
        sub = tmp_path / ("c%d" % i)
        sub.mkdir()
        try:
            c(m, monkeypatch, sub)
        except (AssertionError, SystemExit) as e:
            why = "%s: %s" % (c.__name__, str(e)[:100])
            break
    print("ПОЙМАН", k, why)
    assert why, "мутант %s не пойман проверками %s" % (k, [c.__name__ for c in checks])
