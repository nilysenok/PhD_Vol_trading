"""UE, Т-Б (не автор): проверки `--pre` модуля `due_syn_pre` (scan, frame, nest, kkt, fix, pit, reg) на seeds теста 49400…49405 (подмена `PRE`) и мутанты: `k_scan` ловит запрещённые импорты, чтение `D["x"]["rv"]`, файлов и
значений DRe / RG-e, вызовы `drg_rule` / `due_rule` в генераторе (№ 196), `np.roll` / `ffill`; `k_frame` — состав кадра (1548, 75, 2022-04-29); `k_fix`, `k_pit`, `k_nest`, `k_kkt` падают на подложенных ошибках мира и правила.
`k_inputs` не запускается (читает сохранённые rv — реальная RV, запрещено заданием), `k_seeds` не запускается (сам считает мир с seed допуска 49690 при admit=True) — сторож проверяется в test_s18_due_syn_chk.py.
Мутанты — копии модулей в scratchpad ut_b/; нет якоря — RuntimeError."""
from __future__ import annotations

import ast
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

import s18_due_syn_helpers as H
from models_v2.s18 import due_syn as SY
from models_v2.s18 import due_syn_pre as PR

guard = H.guard
D = H.frame()
PRE_T = dict(null=49400, ue=49401, pit=49402, rev=49403, c=49404, w0w=49405)


@pytest.fixture
def pre(monkeypatch):
    monkeypatch.setattr(PR, "PRE", dict(PRE_T))
    monkeypatch.setattr(PR, "_C", {"D": D})
    return PR


def bad(fn) -> bool:
    """Проверка «поймала»: непустой список провалов или исключение."""
    try:
        r = fn()
        if r and os.environ.get("DUE_DIAG"):
            print("DIAG bad: %s" % str(r)[:110])
        return bool(r)
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        if os.environ.get("DUE_DIAG"):
            print("DIAG %s: %s" % (type(e).__name__, str(e)[:110].replace("\n", " ")))
        return True


@pytest.mark.parametrize("name", ["frame", "nest", "kkt", "fix", "pit", "scan", "reg"])
def test_pre_check_honest(name, pre):
    assert PR.CHECKS[name]() == []


# ---- кадр: независимый пересчёт S ----
def c_frame(M):
    F = M.frame()
    n, ts, tp = len(F["F0"]), pd.DatetimeIndex(F["d"]), pd.DatetimeIndex(F["tp"])
    assert n == 2198 and F["tp_incr"] and np.isnan(F["rv"]).all()
    starts = [i for i in range(n) if i == 0 or (ts[i].year, ts[i].month) != (ts[i - 1].year, ts[i - 1].month)]
    S = np.zeros(n, bool)
    for a, b in zip(starts, starts[1:] + [n]):
        S[a:b] = int((tp <= ts[a]).sum()) >= 630
    pos = {t: k for k, t in enumerate(tp)}
    cnt = np.array([int(pos.get(ts[i], n) < i) for i in range(n)])
    assert np.array_equal(F["S"], S & (cnt == 1)) and int(F["S"].sum()) == H.N_S, "S ≠ активные месяцы с парой сессии"
    assert F["n_act"] == 75 and pd.Timestamp(F["first_act"]) == pd.Timestamp("2020-08-03")
    assert [str(ts[i].date()) for i in F["nopair"]] == ["2018-01-03", "2022-04-29"] and F["multipair"] == 0


def test_frame_honest():
    c_frame(SY)


FMUT = [
    ("S_without_pair_condition", [("S=S_act & (npair == 1)", "S=S_act")]),
    ("min_pool_300", [("RW.MIN_POOL", "300")]),
]


@pytest.mark.parametrize("tag,pairs", FMUT, ids=[m[0] for m in FMUT])
def test_frame_mutant_caught(tag, pairs, monkeypatch):
    M = H.mutant("due_syn", pairs, tag="f_" + tag)
    assert H.caught(lambda: c_frame(M)), "кадр: мутант %s не пойман" % tag
    monkeypatch.setattr(PR, "SY", M)
    monkeypatch.setattr(PR, "_C", {"D": M.frame()})
    assert bad(PR.k_frame), "k_frame не поймала мутант %s" % tag


# ---- scan ----
def _scan(mp, name, pairs):
    src = H.mutant_src(name[:-3], pairs)
    orig = PR._tree
    mp.setattr(PR, "_tree", lambda n: ast.parse(src) if n == name else orig(n))
    return PR.k_scan()


FUT = "from __future__ import annotations\n"
DS = '    Ds = KS.with_rv(D, Y)\n    de = '
SCAN = [
    ("x_rv_in_path", "due_syn.py", [(DS, '    Ds = KS.with_rv(D, Y)\n    _r = D["x"]["rv"]\n    de = ')]),
    ("np_roll", "due_syn.py", [("    return np.random.default_rng(seed).standard_normal(n)", "    np.roll(np.arange(3), 1)\n    return np.random.default_rng(seed).standard_normal(n)")]),
    ("ffill", "due_syn.py", [("    Y, mu, RGg, DRe, X = (np.full(n, np.nan) for _ in range(5))", "    Y, mu, RGg, DRe, X = (np.full(n, np.nan) for _ in range(5))\n    _f = np.arange(3).ffill")]),
    ("reads_parquet", "due_syn.py", [(DS, '    Ds = KS.with_rv(D, Y)\n    _p = __import__("pandas").read_parquet\n    de = ')]),
    ("const_w15_dre", "due_syn.py", [(DS, '    Ds = KS.with_rv(D, Y)\n    _s = "data/W15-DRe.parquet"\n    de = ')]),
    ("const_rg_e", "due_syn.py", [(DS, '    Ds = KS.with_rv(D, Y)\n    _s = "RG-e.parquet"\n    de = ')]),
    ("gen_calls_drg_rule", "due_syn.py", [('    n, d, tp, w9 = len(xi), D["d"], D["tp"], D["F0"]\n', '    n, d, tp, w9 = len(xi), D["d"], D["tp"], D["F0"]\n    GR.labels(d, tp, np.ones(n))\n')]),
    ("x_gen_calls_due_rule", "due_syn.py", [("    m = np.flatnonzero((tp == d[i])", "    DU.xd(d, tp, y, w9, dre)\n    m = np.flatnonzero((tp == d[i])")]),
    ("world_calls_rule", "due_syn.py", [('    guard(seed, admit)\n    if kind == "w0w":', '    guard(seed, admit)\n    GR.labels(0, 0, 0)\n    if kind == "w0w":')]),
    ("rule_dynamic_import", "due_rule.py", [(FUT, FUT + "__import__('x')\n")]),
    ("chk_x_rv", "due_syn_chk.py", [("    return SY.syn(_D(), cfg, admit)", '    _r = _D()["x"]["rv"]\n    return SY.syn(_D(), cfg, admit)')]),
    ("pre_roll", "due_syn_pre.py", [("    return np.ascontiguousarray(a, float).tobytes() == np.ascontiguousarray(b, float).tobytes()", "    np.roll(a, 1)\n    return np.ascontiguousarray(a, float).tobytes() == np.ascontiguousarray(b, float).tobytes()")]),
] + [("rule_imports_" + m, "due_rule.py", [(FUT, FUT + "from models_v2.s18 import %s\n" % m)]) for m in ("due_syn", "due_syn_chk", "due_eval", "due_eval_t", "due_doc", "dre_dx_t", "dre_orc_x", "drg_syn", "drg_eval_t")]


def test_scan_honest():
    assert PR.k_scan() == []


@pytest.mark.parametrize("tag,name,pairs", SCAN, ids=[m[0] for m in SCAN])
def test_scan_catches_mutant(tag, name, pairs, monkeypatch):
    assert _scan(monkeypatch, name, pairs), "scan не поймал %s" % tag


# ---- fix / pit / nest / kkt ловят подложенные ошибки мира и правила ----
SYN_MUT = [
    ("x_gen_min_den", "fix", [("np.maximum(np.float64(w9[k]), np.float64(dre[k]))", "np.minimum(np.float64(w9[k]), np.float64(dre[k]))")]),
    ("labels_by_real_rv_gen", "fix", [("lab[i] = RS._lab_i(d, tp, Y, i)", 'lab[i] = RS._lab_i(d, tp, np.asarray(D["x"]["rv"], float), i)')]),
    ("archive_dre_in_world", "fix", [('DRe[a:b] = DW.assemble(Ds, "wdre", parts)["F"].to_numpy()[a:b]', 'DRe[a:b] = __import__("pandas").read_parquet(r"%s", columns=["F"])["F"].to_numpy(float)[a:b]' % H.ARCH_DRE)]),
    ("gen_uses_next_xi", "pit", [("S0 * xi[i])", "S0 * xi[min(i + 1, n - 1)])")]),
    ("gen_pool_with_future", "fix", [('        parts = DW.walk(Ds, "wdre", pool=lambda a_, P=P, a=a: P if a_ == a else empty)', '        P = np.arange(n)\n        parts = DW.walk(Ds, "wdre", pool=lambda a_, P=P, a=a: P if a_ == a else empty)')]),
]
DU_MUT = [
    ("kkt_lambda_half", "kkt", [("LAM_L, ZCLIP, N_D = 0.25, M.ZCLIP, 2198", "LAM_L, ZCLIP, N_D = 0.5, M.ZCLIP, 2198")], "SY"),
    ("xd_den_min", "fix", [("np.maximum(W9[kc], DRe[kc])", "np.minimum(W9[kc], DRe[kc])")], "DU"),
    ("zx_centered", "fix", [("zT = np.minimum(xT, cap) / s", "zT = (np.minimum(xT, cap) - m) / s")], "DU"),
    ("nest_beta_of_ignored", "nest", [('fit_beta(Z["zT"], U[T]) if beta_of is None else float(beta_of(Z["zT"], U[T], a))', 'fit_beta(Z["zT"], U[T])')], "DU"),
    ("nest_c_of_ignored", "nest", [('fit_c(U[T]) if c_of is None else float(c_of(U[T], a))', "fit_c(U[T])")], "DU"),
    ("nest_pool_ignored", "nest", [("    pool = pool or (lambda a: RL.pool_of(\"CK\", None, xdf, a))", "    pool = lambda a: RL.pool_of(\"CK\", None, xdf, a)")], "DU"),
    ("pit_guard_removed", "pit", [("        if len(P) and tp[P].max() > d[a]:", "        if False:")], "DU"),
    ("pit_pool_from_future", "pit", [("    pool = pool or (lambda a: RL.pool_of(\"CK\", None, xdf, a))", "    pool = pool or (lambda a: RL.pool_of(\"CK\", None, xdf, min(a + 40, n - 1)))")], "DU"),
]


@pytest.mark.parametrize("tag,check,pairs", SYN_MUT, ids=["%s[%s]" % (m[0], m[1]) for m in SYN_MUT])
def test_pre_catches_world_mutant(tag, check, pairs, pre, monkeypatch):
    M = H.mutant("due_syn", pairs, tag="p_" + tag)
    monkeypatch.setattr(PR, "SY", M)
    assert bad(PR.CHECKS[check]), "k_%s не поймала мутант мира %s" % (check, tag)


@pytest.mark.parametrize("tag,check,pairs,where", DU_MUT, ids=["%s[%s]" % (m[0], m[1]) for m in DU_MUT])
def test_pre_catches_rule_mutant(tag, check, pairs, where, pre, monkeypatch):
    M = H.mutant("due_rule", pairs, tag="p_" + tag)
    monkeypatch.setattr(PR, "DU", M)
    if where == "SY":
        monkeypatch.setattr(SY, "DU", M)
    assert bad(PR.CHECKS[check]), "k_%s не поймала мутант правила %s" % (check, tag)


# ---- reg ----
def _reg_dir(tmp):
    shutil.copy(H.UE / "CARD.md", tmp / "CARD.md")
    return json.loads((H.UE / "REG.json").read_text(encoding="utf-8"))


def _put(tmp, r, sane_card=True):
    if sane_card:
        r["card_sha256"] = H.sha(tmp / "CARD.md")
    (tmp / "REG.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")


def c_reg(M, tmp):
    r = _reg_dir(tmp)
    _put(tmp, dict(r))
    assert M.k_reg() == [], "честная копия REG.json отвергнута"
    for nm, f in (("команда", lambda x: x.update(team="XX")), ("роль UE-x", lambda x: [row.update(role="ctrl") for row in x["rows"] if row["id"] == "UE-x"]),
                  ("нет строки", lambda x: x.update(rows=[row for row in x["rows"] if row["id"] != "UE-k"]))):
        r = _reg_dir(tmp)
        f(r)
        _put(tmp, r)
        assert M.k_reg(), "k_reg не поймала порчу: " + nm
    r = _reg_dir(tmp)
    r["card_sha256"] = "0" * 64
    _put(tmp, r, sane_card=False)
    assert M.k_reg(), "k_reg не поймала чужой card_sha256"


def test_reg_honest_real_and_doctored(tmp_path, monkeypatch):
    assert PR.k_reg() == []
    monkeypatch.setattr(PR, "OUTD", tmp_path)
    c_reg(PR, tmp_path)


REG_MUT = [
    ("team_unchecked", [('r.get("team") == "UE" and got == ROLES', "got == ROLES")]),
    ("card_unchecked", [("got == ROLES and card and not parse", "got == ROLES and not parse")]),
    ("roles_unchecked", [('r.get("team") == "UE" and got == ROLES and card', 'r.get("team") == "UE" and card')]),
]


@pytest.mark.parametrize("tag,pairs", REG_MUT, ids=[m[0] for m in REG_MUT])
def test_reg_mutant_caught(tag, pairs, tmp_path):
    M = H.mutant("due_syn_pre", pairs, tag="r_" + tag)
    M.OUTD = tmp_path
    assert H.caught(lambda: c_reg(M, tmp_path)), "k_reg: мутант %s не пойман" % tag
