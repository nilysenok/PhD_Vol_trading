"""W15-EW-T, `w15_wp.py` и режимы `--commit-wp` / `--check-wp` `w15_eval.py` (план W15 разд. 2.2, 5.7, 6в).
Мир — КОПИЯ нужных боевых файлов в tmp (ключ `S.W15.WP.eval` из копии CHECKPOINT удалён); боевые файлы тесты не пишут. Мутанты — копия исходника в памяти (`mutant`);
мутант «пойман», если исход `commit` (отказ/сообщение/дерево файлов) отличается от честного. Известный ответ — независимый расчёт Q, Δ %, p DM из parquet (`W15/VERIFY_BR_TW_WP.md`: к W9 −0,311 % p 0,061; к DRr +0,273 % p 0,873)."""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_w15_helpers import ROOT, mutant  # noqa: E402
from models_v2.s18 import w15_eval as E  # noqa: E402
from models_v2.s18 import w15_wp as W  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402

WV = "W15"
WP1, DRR, W9 = W.MAIN, W.DRR, "W9-U1n"
EK, RK = C.eval_key("WP", WV), C.reg_key("WP", WV)
P0 = C.Paths(root=ROOT, wave=WV)


# ---------- помощники ----------

def _files():
    rep = P0.team_rep("WP")
    own = [P0.ckpt, P0.trials, P0.rck, P0.rcd, P0.plan, W._dr(P0), P0.team_dir("WP") / (WP1 + ".parquet"), rep / "REG.json", rep / "CARD.md", rep / "ADMIT.json"]
    return own + [ROOT / rel for _, rel, _ in P0.wave.saved]


def build(dst: Path) -> C.Paths:
    for p in _files():
        q = dst / p.relative_to(ROOT)
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
    ps = C.Paths(root=dst, wave=WV)
    cp = C.read_cp(ps.ckpt)
    cp.pop(EK, None)
    ps.ckpt.write_text(W._dump(cp), encoding="utf-8")
    return ps


def tree(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def edit_cp(ps, f):
    cp = C.read_cp(ps.ckpt)
    f(cp)
    ps.ckpt.write_text(W._dump(cp), encoding="utf-8")


def run(fn, *a, **k):
    try:
        fn(*a, **k)
        return "ok", ""
    except SystemExit as e:
        return "exit", str(e)
    except Exception as e:      # мутант упал иначе — тоже отличие от честного исхода
        return "exc", type(e).__name__


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    d = tmp_path_factory.mktemp("pristine")
    build(d)
    return d


@pytest.fixture
def fresh(pristine, tmp_path):
    d = tmp_path / "r"
    shutil.copytree(pristine, d)
    return C.Paths(root=d, wave=WV)


@pytest.fixture(scope="module")
def done(pristine, tmp_path_factory):
    d = tmp_path_factory.mktemp("done") / "r"
    shutil.copytree(pristine, d)
    ps = C.Paths(root=d, wave=WV)
    assert W.commit(ps, "T") == EK
    return ps, tree(d)


@pytest.fixture
def after(done, tmp_path):
    d = tmp_path / "a"
    shutil.copytree(done[0].root, d)
    return C.Paths(root=d, wave=WV)


def refused(mod, ps, sub):
    before = tree(ps.root)
    st, msg = run(mod.commit, ps, "T")
    return st == "exit" and sub in msg and tree(ps.root) == before


# ---------- известный ответ: независимый расчёт ----------

def _l(rv, f):
    r = rv / f
    return r - np.log(r) - 1


def _dm_p(lb, lh, L):
    d = lb - lh
    n, m = len(d), d.mean()
    e = d - m
    g = lambda k: float(np.sum(e[k:] * e[:n - k])) / n      # noqa: E731
    v = (g(0) + 2 * sum((1 - k / (L + 1)) * g(k) for k in range(1, L + 1))) / n
    return 0.5 * math.erfc(m / math.sqrt(v) / math.sqrt(2))


@pytest.fixture(scope="module")
def indep():
    rv = pd.read_parquet(P0.rck)["rv"].to_numpy(float)
    ps = {WP1: W._dr(P0).with_name(WP1 + ".parquet").parent.parent / "WP" / (WP1 + ".parquet"), DRR: W._dr(P0), W9: P0.root / dict((n, r) for n, r, _ in P0.wave.saved)[W9]}
    return {k: _l(rv, pd.read_parquet(p)["F"].to_numpy(float)) for k, p in ps.items()}


def test_known_answer_numbers_equal_independent_and_verifier(done, indep):
    ps, _ = done
    k = C.read_cp(ps.ckpt)[EK]
    for b, hid, dpct, p_v in ((W9, "H-WP:U1n", -0.311, 0.061), (DRR, "H-WP:ctl", 0.273, 0.873)):
        qh, qb = indep[WP1].mean(), indep[b].mean()
        h = k["hyp"][hid]
        assert h["delta_pct"] == pytest.approx(100 * (qh / qb - 1), abs=1e-9) and h["base"] == b and h["series"] == WP1
        assert h["delta_pct"] == pytest.approx(dpct, abs=6e-4) and h["p_dm"] == pytest.approx(p_v, abs=6e-4)
        assert h["p_dm"] == pytest.approx(_dm_p(indep[b], indep[WP1], 8), abs=1e-9)         # тот же лаг 8, что у оценщика
        assert abs(h["p_dm"] - _dm_p(indep[b], indep[WP1], 5)) > 1e-4                          # лаг 5 — другое число
    assert k["hyp"]["H-WP:ctl"]["delta_pct"] > 0 > k["hyp"]["H-WP:U1n"]["delta_pct"] and k["hyp"]["H-WP:ctl"]["verdict"].endswith("пользы не показала")
    assert (k["n"], k["n_holm"], k["n_holm_wide"], k["m_wave"], k["lag_main"], k["boot"], k["boot_block"], k["boot_seed"], k["v"], k["written_at"]) == (2198, 1091, 3923, 9, 8, 10000, 20, 0, W.V, "T")
    assert indep[WP1].mean() == pytest.approx(0.210740194981, abs=1e-11)


def test_equals_battle_key_of_coordinator(done):
    """Копия даёт тот же ключ, что записал координатор (кроме времени и пути кода)."""
    bk = C.read_cp(P0.ckpt).get(EK)
    if bk is None:
        pytest.skip("боевого ключа нет")
    k = C.read_cp(done[0].ckpt)[EK]
    for f in ("hyp", "outputs", "inputs", "n_holm", "n_holm_wide", "m_wave", "lag_main", "plan_sha256"):
        assert k[f] == bk[f], f


def test_tables_known_answers_signs_years(done, indep):
    ps, _ = done
    rd = lambda n: pd.read_csv(ps.team_rep("WP") / n, comment="#")      # noqa: E731
    t = rd("EVAL_TABLE.csv").set_index("series")
    for b in (W9, DRR):
        assert t.loc[WP1, "d_%s_pct" % b] == pytest.approx(100 * (indep[WP1].mean() / indep[b].mean() - 1), abs=1e-9)
        assert t.loc[b, "d_%s_pct" % W9] == pytest.approx(100 * (indep[b].mean() / indep[W9].mean() - 1), abs=1e-9) if b != W9 else True
    assert t.loc[WP1, "qlike"] == pytest.approx(indep[WP1].mean(), abs=1e-11) and t.loc[W9, "d_%s_pct" % W9] == 0
    assert t.loc[DRR, "lo90_%s" % W9] != t.loc[DRR, "lo90_%s" % W9] and t.loc[WP1, "lo90_%s" % W9] < t.loc[WP1, "hi90_%s" % W9]
    y = rd("EVAL_YEARS.csv")
    for b in (W9, DRR, "K1", "K2", "K3"):
        z = y[(y.series == WP1) & (y.base == b) & (y.kind == "period")]
        assert len(z) and z["contrib_pct"].sum() == pytest.approx(z["delta_total_pct"].iloc[0], abs=1e-10)
    assert y[(y.series == WP1) & (y.base == W9)]["delta_total_pct"].iloc[0] == pytest.approx(-0.311168655307, abs=1e-9)
    s = rd("EVAL_STATS.csv")
    assert list(s["hypothesis"][:2]) == ["H-WP:ctl", "ref|W15-WP1|W9-U1n"] and (s["n_holm"] == 1091).all() and (s["B"] == 10000).all()
    assert s["series"].eq(WP1).all() and len(s) == 2 + len(E.REFS) + len(E.NUM_ONLY)


def test_merge_not_overwrite_and_format(pristine, done):
    ps, _ = done
    old, new = C.read_cp(pristine / P0.ckpt.relative_to(ROOT)), C.read_cp(ps.ckpt)
    assert set(new) - set(old) == {EK} and all(new[k] == old[k] for k in old)
    assert ps.ckpt.read_text(encoding="utf-8") == W._dump(new)
    assert (ps.trials.read_bytes() == (pristine / P0.trials.relative_to(ROOT)).read_bytes())
    assert sorted(p.name for p in ps.team_rep("WP").glob("EVAL_*.csv")) == sorted(W.OUTS)
    assert not list(ps.team_rep("WP").glob("*.tmp"))


# ---------- отказы ДО записи ----------

def _admit(f):
    def g(ps):
        p = ps.team_rep("WP") / "ADMIT.json"
        a = json.loads(p.read_text(encoding="utf-8"))
        f(a)
        p.write_text(json.dumps(a, indent=1), encoding="utf-8")
    return g


def _dr_changed(ps):
    p = W._dr(ps)
    a = pd.read_parquet(p)
    a["F"] = a["F"] * (1 + 1e-7)
    a.to_parquet(p)


def _bad_sha(a):
    a["sha256"]["files"] = {k: ("0" * 64 if k.endswith("REG.json") else v) for k, v in a["sha256"]["files"].items()}


def _append(name, s):
    return lambda ps: (ps.team_rep("WP") / name).write_text((ps.team_rep("WP") / name).read_text(encoding="utf-8") + s, encoding="utf-8")


SC = {
    "reg_sha": (_append("REG.json", "\n"), "REG.json ≠ reg_sha256"), "card_sha": (_append("CARD.md", " "), "CARD.md ≠ card_sha256"),
    "admit_false": (_admit(lambda a: a.update(admitted=False)), "допуск не пройден"), "admit_fail": (_admit(lambda a: a.update(fail={"x": 1})), "допуск не пройден"),
    "admit_ro": (_admit(lambda a: a.update(read_only=False)), "допуск не пройден"), "admit_missing": (lambda ps: (ps.team_rep("WP") / "ADMIT.json").unlink(), "допуск не пройден"),
    "admit_sha": (_admit(_bad_sha), "≠ sha в ADMIT.json"),
    "extra_row": (lambda ps: shutil.copy2(ps.team_dir("WP") / (WP1 + ".parquet"), ps.team_dir("WP") / "W15-WP2.parquet"), "ряды WP"),
    "missing_row": (lambda ps: (ps.team_dir("WP") / (WP1 + ".parquet")).unlink(), "ряды WP"),
    "dr_changed": (_dr_changed, "sha W15-DRr ≠ входам"), "dr_key_missing": (lambda ps: edit_cp(ps, lambda c: c.pop(C.eval_key("DR", WV))), "нет ключа S.W15.DR.eval"),
    "dr_n": (lambda ps: edit_cp(ps, lambda c: c[C.reg_key("DR", WV)].update(n=1000)), "N регистрации DR"),
    "key_exists": (lambda ps: edit_cp(ps, lambda c: c.update({EK: {"v": "x"}})), "уже есть"),
    "pre_existing_file": (lambda ps: (ps.team_rep("WP") / "EVAL_STATS.csv").write_text("мусор", encoding="utf-8"), "перезапись отказана"),
    "ckpt_format": (lambda ps: ps.ckpt.write_text(json.dumps(C.read_cp(ps.ckpt), indent=2), encoding="utf-8"), "формат"),
    "no_registered": (lambda ps: edit_cp(ps, lambda c: c.pop(RK)), "нет S.W15.WP.registered"),
}


@pytest.mark.parametrize("name", sorted(SC))
def test_refusal_before_any_write_honest(fresh, name):
    SC[name][0](fresh)
    assert refused(W, fresh, SC[name][1])


ORD_OLD = '    if bad:\n        raise SystemExit("; ".join(bad) + " — запись отказана до первого файла")\n    inp, hyp, tx = compute(ps)\n'
ORD_NEW = '    inp, hyp, tx = compute(ps)\n    for n, s in tx.items():\n        _put(ps.team_rep(X) / n, s)\n    if bad:\n        raise SystemExit("; ".join(bad) + " — запись отказана до первого файла")\n'
MUT_REF = [
    ("reg_sha", 'or C.sha(rep / f) != k.get(nm)', 'or False'), ("card_sha", 'or C.sha(rep / f) != k.get(nm)', 'or False'),
    ("admit_false", 'a.get("admitted") is True and', 'True and'), ("admit_fail", 'a.get("fail") == {} and', 'True and'), ("admit_ro", 'and a.get("read_only") is True', 'and True'),
    ("admit_missing", 'if ap.exists() else {}', 'if ap.exists() else dict(admitted=True, fail={}, read_only=True)'), ("admit_sha", 'C.sha(ps.root / rel) != h', 'False'),
    ("extra_row", 'if have != [MAIN]:', 'if False:'), ("missing_row", 'if have != [MAIN]:', 'if False:'),
    ("dr_changed", 'or dk.get("inputs", {}).get(_rel(d, ps)) != C.sha(d)', 'or False'), ("dr_key_missing", 'if dk is None:', 'if False:'),
    ("dr_n", 'or cp[C.reg_key("DR", ps.wave)].get("n") != k.get("n")', 'or False'),
    ("key_exists", 'if ek in cp:', 'if False:'), ("pre_existing_file", 'if p.exists() and p.read_text(encoding="utf-8") != s:', 'if False:'),
    ("ckpt_format", 'if _dump(cp) != raw:', 'if False:'),
    ("reg_sha", ORD_OLD, ORD_NEW), ("admit_false", ORD_OLD, ORD_NEW), ("dr_n", ORD_OLD, ORD_NEW), ("dr_changed", ORD_OLD, ORD_NEW),      # запись до отказа (№ 174)
]


@pytest.mark.parametrize("name,old,new", MUT_REF, ids=["%s-%d" % (m[0], i) for i, m in enumerate(MUT_REF)])
def test_refusal_mutants_are_caught(fresh, name, old, new):
    SC[name][0](fresh)
    assert not refused(mutant("w15_wp", old, new), fresh, SC[name][1])


def _race(mod, monkeypatch):
    orig = mod.compute

    def wrap(ps):
        r = orig(ps)
        ps.trials.write_text(ps.trials.read_text(encoding="utf-8") + "z,1\n", encoding="utf-8")
        return r
    monkeypatch.setattr(mod, "compute", wrap)


def test_race_guard_blocks_tables_and_mutant_caught(fresh, monkeypatch):
    _race(W, monkeypatch)
    st, msg = run(W.commit, fresh, "T")
    assert st == "exit" and "изменились во время расчёта" in msg and not list(fresh.team_rep("WP").glob("EVAL_*"))
    assert EK not in C.read_cp(fresh.ckpt)
    m = mutant("w15_wp", "    if E._hashes(ps) != h0:\n", "    if False:\n")
    _race(m, monkeypatch)
    run(m.commit, fresh, "T")
    assert list(fresh.team_rep("WP").glob("EVAL_*"))


def test_nothing_written_on_load_failure_rows_not_one_main(fresh):
    """Роль строки ≠ main: отказ в `load` до записи; мутант без проверки ролей считает дальше."""
    p = fresh.team_rep("WP") / "REG.json"
    a = json.loads(p.read_text(encoding="utf-8"))
    a["rows"][0]["role"] = "abl"
    p.write_text(json.dumps(a), encoding="utf-8")
    st, msg = run(W.load, fresh)
    assert st == "exit" and "не одна строка main" in msg
    m = mutant("w15_wp", 'if [(r["id"], r["role"]) for r in rows] != [(MAIN, "main")]:', "if False:")
    assert run(m.load, fresh)[0] == "ok"


# ---------- мутанты расчёта: исход commit отличается от честного ----------

MUT_CALC = {
    "shift_plus_1_day": ('F = {n: a["F"].to_numpy(float) for n, a in fr.items()}', 'F = {n: (np.roll(a["F"].to_numpy(float), -1) if n == MAIN else a["F"].to_numpy(float)) for n, a in fr.items()}'),
    "shift_minus_1_day": ('F = {n: a["F"].to_numpy(float) for n, a in fr.items()}', 'F = {n: (np.roll(a["F"].to_numpy(float), 1) if n == MAIN else a["F"].to_numpy(float)) for n, a in fr.items()}'),
    "N_rows": ('N=k["n"]', 'N=len(rk)'), "N_wide_rows": ('N_wide=k["n_wide"]', 'N_wide=len(rk)'),
    "swap_bases_ctl_w9": ('_fam("main", "H-WP:ctl", DRR, ls, tp, N, DRR), _fam("reference", "ref|%s|%s" % (MAIN, B.W9), B.W9, ls, tp, N, "")',
                          '_fam("main", "H-WP:ctl", B.W9, ls, tp, N, DRR), _fam("reference", "ref|%s|%s" % (MAIN, B.W9), DRR, ls, tp, N, "")'),
    "table_sign": ('100.0 * (q[k] - q[b]) / q[b]', '100.0 * (q[b] - q[k]) / q[b]'), "table_base": ('100.0 * (q[k] - q[b]) / q[b]', '100.0 * (q[k] - q[b]) / q[k]'),
    "dm_lag5": ('r = AT._row(kind, "M", hid, MAIN, b, ls, tp, np.ones(len(tp), bool))', 'r = AT._row(kind, "M", hid, MAIN, b, ls, tp, np.ones(len(tp), bool)); r["p_dm"] = r["p_dm_lag5"]'),
    "years_swapped": ('[(MAIN, b) for b in YB]', '[(b, MAIN) for b in YB]'), "lag_in_key": ('lag_main=S.nw_lag(len(inp["tp"]))', 'lag_main=S.LAG_REF'),
    "wave_m_as_N": ('C.wave_of(E.WAVE).m_wave, boot=S.B', '1, boot=S.B'),
    "n_holm_key_wide": ('n_holm=inp["N"], n_holm_wide=inp["N_wide"]', 'n_holm=inp["N_wide"], n_holm_wide=inp["N"]'),
    "key_overwrite_not_merge": ('_put(ps.ckpt, _dump(cp))', '_put(ps.ckpt, _dump({ek: cp[ek]}))'),
    "key_without_inputs": ('inputs=inp["inputs"], code', 'inputs={}, code'),
}


@pytest.mark.parametrize("name", sorted(MUT_CALC))
def test_calc_mutants_change_outcome(pristine, done, tmp_path, name):
    d = tmp_path / "m"
    shutil.copytree(pristine, d)
    ps = C.Paths(root=d, wave=WV)
    m = mutant("w15_wp", *MUT_CALC[name])
    run(m.commit, ps, "T")
    assert tree(d) != done[1]


def test_N_from_own_key_not_max_over_keys_and_decoy(pristine, tmp_path):
    d = tmp_path / "x"
    shutil.copytree(pristine, d)
    ps = C.Paths(root=d, wave=WV)
    edit_cp(ps, lambda c: c.update({"S.W15.ZZ.registered": {"n": 5000, "n_wide": 9000}}))
    inp = W.load(ps)
    assert (inp["N"], inp["N_wide"]) == (1091, 3923)
    m = mutant("w15_wp", 'N=k["n"]', 'N=max(v["n"] for v in cp.values() if isinstance(v, dict) and "n" in v)')
    assert m.load(ps)["N"] != 1091


# ---------- p Холма N и вердикт: известный ответ на заглушках ----------

def _stub(monkeypatch, delta, p, p_spa):
    monkeypatch.setattr(W.AT, "_row", lambda *a, **k: dict(first="a", last="b", lag=8, qlike_h=1.0, qlike_b=2.0, delta_pct=delta, p_dm=p, p_dm_lag5=p, p_boot=p))
    monkeypatch.setattr(W.T, "spa_blocks", lambda ls, fam: {fam[0][2]: (None, {"p_c": p_spa})})


def _fam_of(mod, N, ctl=DRR):
    return mod._fam("main", "H-WP:ctl", DRR, {}, pd.bdate_range("2018-01-04", periods=50), N, ctl)


@pytest.mark.parametrize("delta,p,p_spa,N,start", [
    (-1.0, 4e-4, 0.01, 1091, "вклад механизма «убыточные периоды» сверх W15-DRr: номинально"), (-1.0, 4e-4, 0.01, 7, "вклад механизма «убыточные периоды» сверх W15-DRr: подтверждено"),
    (-1.0, 4e-4, 0.2, 7, "вклад механизма «убыточные периоды» сверх W15-DRr: номинально"), (1.0, 4e-4, 0.01, 7, "вклад механизма «убыточные периоды» сверх W15-DRr: пользы не показала"),
    (-1.0, 0.9, 0.01, 1091, "вклад механизма «убыточные периоды» сверх W15-DRr: численно лучше")])
def test_fam_holm_n_known_answer_and_verdict(monkeypatch, delta, p, p_spa, N, start):
    _stub(monkeypatch, delta, p, p_spa)
    r = _fam_of(W, N)
    assert r["p_holm_N"] == pytest.approx(min(1.0, N * p), abs=1e-12) and r["n_holm"] == N and r["p_holm_wave"] == pytest.approx(min(1.0, 9 * p), abs=1e-12)
    assert r["verdict"].startswith(start) and r["p_spa_c"] == p_spa
    assert math.isnan(_fam_of(W, N, "")["p_holm_wave"])


@pytest.mark.parametrize("old,new", [
    ('S.holm_n([r["p_dm"]], N)[0]', 'S.holm_n([r["p_dm"]], len(tp))[0]'), ('ph = float(S.holm_n([r["p_dm"]], N)[0])', 'ph = r["p_dm"]'), ('S.holm_n([r["p_dm"]], N)[0]', 'S.holm_n([r["p_dm"]], 1)[0]'),
    ('S.holm_n([r["p_dm"]], C.wave_of(E.WAVE).m_wave)', 'S.holm_n([r["p_dm"]], N)'), ('verdict=E._verdict(r["delta_pct"], r["p_dm"], ph, ps_,', 'verdict=E._verdict(r["delta_pct"], r["p_dm"], r["p_dm"], ps_,'),
    ('verdict=E._verdict(r["delta_pct"], r["p_dm"], ph, ps_,', 'verdict=E._verdict(r["delta_pct"], r["p_dm"], ph, 0.0,'), ('verdict=E._verdict(r["delta_pct"], r["p_dm"], ph, ps_,', 'verdict=E._verdict(-r["delta_pct"], r["p_dm"], ph, ps_,'),
    ('["p_c"])', '["p_c"]) * 0 + 0.0')])
def test_fam_mutants_are_caught(monkeypatch, old, new):
    m = mutant("w15_wp", old, new)
    diffs = []
    for delta, p, p_spa, N in ((-1.0, 4e-4, 0.01, 1091), (-1.0, 4e-4, 0.01, 7), (-1.0, 4e-4, 0.2, 7), (1.0, 4e-4, 0.01, 7), (-1.0, 0.04, 0.01, 7)):
        _stub(monkeypatch, delta, p, p_spa)
        a = _fam_of(W, N)
        b = _fam_of(m, N)
        diffs.append(any(a[k] != b[k] and not (a[k] != a[k] and b[k] != b[k]) for k in ("p_holm_N", "p_holm_wave", "verdict", "p_spa_c", "delta_pct")))
    assert any(diffs)


def test_stats_synthetic_world_small_p_holm_is_min1_Np():
    n = 700
    rng = np.random.default_rng(5)
    z = rng.gamma(2.0, 0.5, n)
    tp = pd.bdate_range("2018-01-04", periods=n)
    ls = {k: z * (1 + 0.05 * rng.standard_normal(n) ** 2) for k in (W9, DRR, "S-RCK", "S-RCD", "K1", "K2", "K3", *E.REFS, *E.NUM_ONLY)}
    ls[W9] = z.copy()
    ls[DRR] = z * (1 + 0.04 * rng.standard_normal(n))
    ls[WP1] = ls[DRR] * 0.99 * (1 + 0.04 * rng.standard_normal(n))
    df, hyp = W.stats(ls, tp, 17)
    for lab, b in (("H-WP:ctl", DRR), ("H-WP:U1n", W9)):
        h = hyp[lab]
        assert h["base"] == b and h["delta_pct"] == pytest.approx(100 * (ls[WP1].mean() / ls[b].mean() - 1), abs=1e-9) and h["delta_pct"] < 0
        assert h["p_dm"] == pytest.approx(_dm_p(ls[b], ls[WP1], math.ceil(4 * (n / 100) ** (2 / 9))), rel=1e-9) and math.ceil(4 * (n / 100) ** (2 / 9)) == 7
        assert 0 < h["p_dm"] < 1e-3 and h["p_holm_N"] == pytest.approx(min(1.0, 17 * h["p_dm"]), abs=1e-12)
    assert hyp["H-WP:ctl"]["verdict"].startswith("вклад механизма «убыточные периоды» сверх W15-DRr: ")
    assert len(df) == 2 + len(E.REFS) + len(E.NUM_ONLY) and (df["n_holm"] == 17).all()


# ---------- --check-wp: только читает, ловит подмены ----------

def test_check_clean_is_empty_and_reads_only(after):
    before = tree(after.root)
    assert W.check(after) == [] and tree(after.root) == before


def test_check_no_key_before_commit(fresh):
    assert W.check(fresh) == ["нет ключа %s" % EK]


def _body(ps, old="0.872508990406", new="0.972508990406"):
    p = ps.team_rep("WP") / "EVAL_STATS.csv"
    s = p.read_text(encoding="utf-8")
    assert old in s
    p.write_text(s.replace(old, new), encoding="utf-8")


def _key(f):
    return lambda ps: edit_cp(ps, lambda c: f(c[EK]))


def _shift_wp1(ps):
    p = ps.team_dir("WP") / (WP1 + ".parquet")
    a = pd.read_parquet(p)
    a["F"] = np.roll(a["F"].to_numpy(float), 1)
    a.to_parquet(p)


CHK = {
    "stats_number": (_body, "EVAL_STATS.csv: файл ≠ пересчёту"), "table_deleted": (lambda ps: (ps.team_rep("WP") / "EVAL_TABLE.csv").unlink(), "EVAL_TABLE.csv: файл ≠ пересчёту"),
    "key_outputs": (_key(lambda k: k["outputs"].__setitem__("EVAL_YEARS.csv", "0" * 64)), "sha таблиц ≠ ключу"),
    "key_hyp": (_key(lambda k: k["hyp"]["H-WP:ctl"].__setitem__("delta_pct", -5.0)), "hyp / inputs / v"), "key_inputs": (_key(lambda k: k["inputs"].__setitem__(next(iter(k["inputs"])), "0" * 64)), "hyp / inputs / v"),
    "key_v": (_key(lambda k: k.__setitem__("v", "w15-eval-0")), "hyp / inputs / v"), "key_n_holm": (_key(lambda k: k.__setitem__("n_holm", 7)), "N ключа оценки ≠ N своей регистрации"),
    "key_n_wide": (_key(lambda k: k.__setitem__("n_holm_wide", 7)), "N ключа оценки ≠ N своей регистрации"),
    "series_shifted": (_shift_wp1, "файл ≠ пересчёту"), "dr_changed": (_dr_changed, "sha W15-DRr ≠ входам"), "admit_false": (_admit(lambda a: a.update(admitted=False)), "допуск не пройден"),
}


@pytest.mark.parametrize("name", sorted(CHK))
def test_check_flags_tamper_and_reads_only(after, name):
    CHK[name][0](after)
    before = tree(after.root)
    bad = W.check(after)
    assert any(CHK[name][1] in b for b in bad) and tree(after.root) == before


CMUT = [
    ("stats_number", 'bad += [] if p.exists() and p.read_text(encoding="utf-8") == s else ["%s: файл ≠ пересчёту из рядов" % n]', 'bad += []'),
    ("stats_number", 'p.exists() and p.read_text(encoding="utf-8") == s else', 'p.exists() and p.read_text(encoding="utf-8")[:300] == s[:300] else'),
    ("table_deleted", ' if p.exists() and p.read_text(encoding="utf-8") == s else', ' if not p.exists() or p.read_text(encoding="utf-8") == s else'),
    ("key_outputs", 'bad += [] if k.get("outputs") == {n: sha_text(s) for n, s in tx.items()} else ["sha таблиц ≠ ключу %s" % ek]', 'bad += []'),
    ("key_hyp", 'k.get("hyp") == hyp and', 'True and'), ("key_inputs", 'k.get("inputs") == inp["inputs"] and', 'True and'), ("key_v", 'k.get("v") == V else', 'True else'),
    ("key_n_holm", '(k.get("n_holm"), k.get("n_holm_wide")) == (reg["n"], reg["n_wide"])', '(k.get("n_holm"), k.get("n_holm_wide")) == (k.get("n_holm"), k.get("n_holm_wide"))'),
    ("key_n_wide", '(k.get("n_holm"), k.get("n_holm_wide")) == (reg["n"], reg["n_wide"])', '(k.get("n_holm"),) == (reg["n"],)'),
    ("dr_changed", '    bad = refusals(ps, cp, reg)\n    inp', '    bad = []\n    inp'), ("admit_false", '    bad = refusals(ps, cp, reg)\n    inp', '    bad = []\n    inp'),
]


@pytest.mark.parametrize("name,old,new", CMUT, ids=["%s-%d" % (m[0], i) for i, m in enumerate(CMUT)])
def test_check_blind_mutants_are_caught(after, name, old, new):
    CHK[name][0](after)
    assert not any(CHK[name][1] in b for b in mutant("w15_wp", old, new).check(after))


WR_OLD = ('bad += [] if p.exists() and p.read_text(encoding="utf-8") == s else', '_put(p, s); bad += [] if p.exists() and p.read_text(encoding="utf-8") == s else')
WR_TRIALS = ('    inp, hyp, tx = compute(ps)\n    for n, s in tx.items():\n        p = ps.team_rep(X) / n\n        bad',
             '    inp, hyp, tx = compute(ps)\n    ps.trials.write_text(ps.trials.read_text(encoding="utf-8") + "z,1\\n", encoding="utf-8")\n    for n, s in tx.items():\n        p = ps.team_rep(X) / n\n        bad')


@pytest.mark.parametrize("old,new", [WR_OLD, WR_TRIALS], ids=["writes_table", "writes_trials"])
def test_check_writing_mutants_are_caught(after, old, new):
    """№ 123: `--check-wp`, пишущий таблицу или ALL_TRIALS, ловится снимком дерева и собственной сверкой «до/после»."""
    _body(after)
    before = tree(after.root)
    res = mutant("w15_wp", old, new).check(after)
    assert tree(after.root) != before and any("изменил выходы" in b for b in res)


# ---------- CLI ----------

def test_cli_commit_and_check_via_eval_and_wp(pristine, tmp_path, monkeypatch, capsys):
    d = tmp_path / "cli"
    shutil.copytree(pristine, d)
    monkeypatch.setenv("W1_ROOT", str(d))
    assert E.main(["--commit-wp"]) == 0 and "записан ключ %s" % EK in capsys.readouterr().out
    assert E.main(["--check-wp"]) == 0 and "OK" in capsys.readouterr().out
    assert W.main(["--check-wp"]) == 0 and W.main([]) == 2 and E.main(["--x"]) == 2
    _body(C.Paths(root=d, wave=WV))
    assert E.main(["--check-wp"]) == 1 and "FAIL" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        E.main(["--commit-wp"])      # повторная запись отказана


def test_cli_delegation_mutants_are_caught(monkeypatch):
    calls = []
    monkeypatch.setattr(W, "main", lambda a: calls.append(a) or 0)
    for a in (["--commit-wp"], ["--check-wp"]):
        assert E.main(a) == 0
    assert calls == [["--commit-wp"], ["--check-wp"]]
    for old, new in (('if a in (["--commit-wp"], ["--check-wp"]):', 'if a in (["--commit-wp"],):'), ('if a in (["--commit-wp"], ["--check-wp"]):', 'if a in (["--check-wp"],):')):
        calls.clear()
        m = mutant("w15_eval", old, new)
        assert sorted(m.main(a) for a in (["--commit-wp"], ["--check-wp"])) != [0, 0] or len(calls) != 2
