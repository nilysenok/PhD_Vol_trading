"""RR-EVAL-T (ET.G1): оценка пилота S-RR (`rr_eval*.py`) на СИНТЕТИЧЕСКИХ рядах во временном каталоге. Боевые таблицы, CHECKPOINT, реестр, ряды RR не читаются и не пишутся; QLIKE реальных рядов не считается.
Ожидания выписаны независимо от кода автора (numpy, hashlib). Мутанты М2, М7, М9 и порядок записи — `test_s18_rr_eval_mut.py` (копии модулей через `RR_MUT_DIR`, подпроцесс)."""
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import s18_rr_eval_helpers as H
from s18_rr_eval_helpers import C, CH, D, E, K, T

BOGUS = dict(n=9999, n_wide=99999, n_base=9995, n_wide_base=99991)


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _holm(p, N):
    """Холм step-down, N испытаний программы (независимая запись): (N − r)·p в порядке возрастания p, монотонно."""
    p = np.asarray(p, float)
    out, run = np.zeros(len(p)), 0.0
    for r, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (N - r) * p[i]))
        out[i] = run
    return out


def _ell(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def _strong(inp: dict) -> dict:
    """S-RRK и S-RRD почти точны: p сырые ≪ 1/N — множитель Холма N виден (М7)."""
    r = np.random.default_rng(3)
    for k in ("S-RRK", "S-RRD"):
        inp["F"][k] = inp["rv"] * np.exp(r.normal(0, 0.02, len(inp["rv"])))
    inp["F"]["X1_R(S-RRK)"] = inp["F"]["S-RRK"] * 1.01
    return inp


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    td = tmp_path_factory.mktemp("rr_eval")
    mp = pytest.MonkeyPatch()
    H.isolate(mp, td)
    inp, rep = _strong(H.inputs()), td / "rep"
    rep.mkdir()
    ck = H.make_ckpt(td, extra={"S.ZZ.registered": BOGUS})
    paths = dict(rrdir=td / "RR", rck=td / "rck.parquet", rcd=td / "rcd.parquet")
    events, orig = [], E._put

    def put(c, cp):
        events.append([n for n in E.OUTS if (rep / n).exists()])      # какие таблицы уже лежат в момент записи ключа
        return orig(c, cp)
    mp.setattr(E, "_put", put)
    t = E.write(rep, ck, inp, **paths)
    mp.setattr(E, "_put", orig)
    yield dict(td=td, rep=rep, ck=ck, inp=inp, t=t, paths=paths, events=events)
    mp.undo()


def _copy(w, name):
    d = w["td"] / name
    shutil.copytree(w["rep"], d / "rep")
    shutil.copy2(w["ck"], d / "CHECKPOINT.json")      # copy2: сохраняет mtime (порядок «ключ раньше таблиц», № 30)
    return d / "rep", d / "CHECKPOINT.json"


def _key(w, ck=None):
    return json.loads(Path(ck or w["ck"]).read_text(encoding="utf-8"))[C.KEY]


# ---------- порядок записи (№ 30) ----------
def test_key_is_written_before_any_table_and_covers_their_sha(world):
    assert world["events"] == [[]], "ключ S.RR.eval записан после таблиц с p: %s" % world["events"]
    k = _key(world)
    assert set(k["outputs"]) == set(E.OUTS) and len(E.OUTS) == 9
    for n, v in k["outputs"].items():
        assert _sha(world["rep"] / n) == v


def test_second_write_and_write_over_tables_refused(world):
    ck2, rep2 = world["td"] / "ck2", world["td"] / "rep2"
    ck2.mkdir()
    rep2.mkdir()
    before = _sha(world["ck"])
    with pytest.raises(SystemExit):
        E.write(world["rep"], world["ck"], world["inp"], **world["paths"])
    assert _sha(world["ck"]) == before
    ckn = H.make_ckpt(ck2)
    with pytest.raises(SystemExit):
        E.write(world["rep"], ckn, world["inp"], **world["paths"])
    assert C.KEY not in json.loads(ckn.read_text(encoding="utf-8"))      # отказ — до записи ключа (№ 174)
    empty = world["td"] / "rep_empty"
    empty.mkdir()
    before = H.snap(world["ck"])
    with pytest.raises(SystemExit):                                      # ключ уже есть, таблиц нет: перезапись ключа отказана
        E.write(empty, world["ck"], world["inp"], **world["paths"])
    assert H.snap(world["ck"]) == before and list(empty.iterdir()) == []


def test_check_flags_key_newer_than_tables(world):
    rep, ck = _copy(world, "mt")
    t0 = min(p.stat().st_mtime for p in rep.glob("S_RR_*.csv"))
    os.utime(ck, (t0 + 100, t0 + 100))
    bad = E.check(rep, ck, world["inp"], **world["paths"])
    assert any("№ 30" in b for b in bad), bad


# ---------- М7: N Холма ----------
def test_registered_n_from_own_key_known_answer(world):
    assert C.registered_n(world["ck"]) == (885, 3475, 881, 3467)      # при постороннем ключе с N = 9999 (№ 178)
    td = world["td"] / "reg"
    td.mkdir()
    with pytest.raises(SystemExit):
        C.registered_n(H.make_ckpt(td, extra={"S.ZZ.registered": BOGUS}, reg=None))
    for bad in (dict(H.N_REG, n=886), dict(H.N_REG, n_wide=3476), dict(H.N_REG, n_base=880)):
        with pytest.raises(SystemExit):
            C.registered_n(H.make_ckpt(td, reg=bad))


def test_holm_n_is_registered_n_not_rows_not_max_over_keys(world):
    st, k = world["t"]["stats"], _key(world)
    m = st[st["kind"] == "main"]
    assert len(m) == 10 and (m["m_family"] == 10).all()
    assert (k["n_holm"], k["n_holm_wide"], k["m_family"]) == (885, 3475, 10)
    assert (m["n_holm"] == 885).all() and (m["n_holm_wide"] == 3475).all()
    p = m["p_dm"].to_numpy()
    assert p.min() < 1e-6, "синтетика не различает множители Холма"
    np.testing.assert_allclose(m["p_holm_N"], _holm(p, 885), rtol=1e-12)
    np.testing.assert_allclose(m["p_holm_Nwide"], _holm(p, 3475), rtol=1e-12)
    np.testing.assert_allclose(m["p_holm_m"], _holm(p, 10), rtol=1e-12)
    assert not np.allclose(m["p_holm_N"], m["p_holm_m"], rtol=1e-3, atol=0), "N = числу строк неотличим от 885"
    assert not np.allclose(m["p_holm_N"], _holm(p, 9999), rtol=1e-3, atol=0), "N = максимум по ключам неотличим от 885"


def test_check_catches_foreign_n_in_key_or_registration(world):
    rep, ck = _copy(world, "n1")
    cp = json.loads(ck.read_text(encoding="utf-8"))
    cp[C.KEY]["n_holm"] = 9999
    ck.write_text(H.RR._dump(cp), encoding="utf-8")
    assert any("М7" in b for b in E.check(rep, ck, world["inp"], **world["paths"]))
    rep2, ck2 = _copy(world, "n2")
    cp = json.loads(ck2.read_text(encoding="utf-8"))
    cp[C.REG].update(n=886, n_base=882)
    ck2.write_text(H.RR._dump(cp), encoding="utf-8")
    assert any("М7" in b for b in E.check(rep2, ck2, world["inp"], **world["paths"]))


# ---------- М2: оценка по обычной RV ----------
def test_qlike_and_deltas_are_by_rv_not_by_training_target(world):
    inp, tb = world["inp"], world["t"]["table"].set_index("series")
    assert not np.allclose(inp["rr"], inp["rv"])
    for k, f in inp["F"].items():
        assert tb.at[k, "qlike"] == pytest.approx(float(np.mean(_ell(inp["rv"], f))), rel=1e-12), k
        assert tb.at[k, "qlike"] != pytest.approx(float(np.mean(_ell(inp["rr"], f))), rel=1e-6), k
    for b in C.FAM:
        want = 100 * (tb.at["S-RRK", "qlike"] - tb.at[b, "qlike"]) / tb.at[b, "qlike"]
        assert tb.at["S-RRK", "d_%s_pct" % b] == pytest.approx(want, rel=1e-10)
    st = world["t"]["stats"]
    r = T._r(st, "S-RRK", "S-RCK")
    assert r["delta_pct"] == pytest.approx(tb.at["S-RRK", "d_S-RCK_pct"], rel=1e-9)


def test_change_table_is_by_rv_known_numbers(world):
    inp, ch = world["inp"], world["t"]["change"]
    act = np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM))
    for a, b in CH.PAIRS:
        rv, Fh, Fb = inp["rv"], inp["F"][a], inp["F"][b]
        x, d = np.log(Fh / Fb), _ell(rv, Fh) - _ell(rv, Fb)
        q = _ell(rv, Fb).mean()
        g = ch[ch["pair"] == "%s|%s" % (a, b)].set_index("key")["value"]
        assert g["p1"] == pytest.approx((np.abs(x[act]) > 0.01).mean(), rel=1e-12)
        assert g["S"] == pytest.approx(100 * np.abs(d).mean() / q, rel=1e-10)
        assert g["kappa"] == pytest.approx(abs(d.sum()) / np.abs(d).sum(), rel=1e-10)
        assert g["delta"] == pytest.approx(100 * d.mean() / q, rel=1e-10)
        assert g["nz"] == pytest.approx(100 * 0.5 * np.mean(rv / Fb * x ** 2) / q, rel=1e-10)


def test_check_is_empty_and_flags_tampered_table(world):
    assert E.check(world["rep"], world["ck"], world["inp"], **world["paths"]) == []
    rep, ck = _copy(world, "tamper")
    p = rep / "S_RR_TABLE.csv"
    s = p.read_text(encoding="utf-8").split("\n")
    s[3] = s[3].replace(s[3].split(",")[4], "0.123456", 1)
    p.write_text("\n".join(s), encoding="utf-8")
    assert E.check(rep, ck, world["inp"], **world["paths"])
    rep2, ck2 = _copy(world, "tamper2")
    d = rep2 / "S_RR_DEC.csv"
    d.write_text(d.read_text(encoding="utf-8").replace("RR-DEC-", "RR-DEC-9", 1), encoding="utf-8")
    assert E.check(rep2, ck2, world["inp"], **world["paths"])


def test_year_contributions_sum_to_delta(world):
    assert world["t"]["identity"] <= 1e-12


# ---------- М9: --check только читает ----------
def test_check_changes_no_file(world):
    rep, ck = _copy(world, "ro")
    before = H.snap(rep, ck)
    assert E.check(rep, ck, world["inp"], **world["paths"]) == []
    assert H.snap(rep, ck) == before


def test_detector_catches_a_check_that_writes(world, monkeypatch):
    rep, ck = _copy(world, "wr")

    def writer(t, inp, r, c, tx):
        (Path(r) / "S_RR_POWER.csv").write_text("x", encoding="utf-8")
        return []
    monkeypatch.setattr(K, "problems", writer)
    assert any("М9" in b for b in E.check(rep, ck, world["inp"], **world["paths"]))


# ---------- правило 5.5: известные ответы ----------
def _c(**kw):
    return dict(dict(p1=0.8, S=2.0, kappa=0.9, delta=-1.0, nz=1.0), **kw)


@pytest.mark.parametrize("c,want", [
    (_c(p1=0.2, S=0.1), "алгоритмы почти не меняют прогноз"),
    (_c(p1=0.2, S=C.THR["У1-S"] - 1e-9), "алгоритмы почти не меняют прогноз"),
    (_c(p1=0.5, S=0.1, kappa=0.1, delta=0.0, nz=1.0), "не как случайный шум"),               # p1 = 0,50 — не «мало»
    (_c(p1=0.2, S=C.THR["У1-S"], kappa=0.1, delta=0.0), "изменения редкие, но крупные"),        # S = 0,415 — не «мало»
    (_c(kappa=0.1, delta=0.5, nz=1.0), "не как случайный шум"),                                  # Δ = ½·Nz — ещё «не как шум»
    (_c(kappa=0.1, delta=0.5 + 1e-9, nz=1.0), "ведут себя как случайный шум того же размера"),
    (_c(kappa=0.5, delta=-1.0), "однонаправленно (лучше)"),                                      # κ = 0,50 — не «компенсируются»
    (_c(kappa=0.5, delta=0.0), "однонаправленно (хуже)"),
    (_c(kappa=0.49, delta=1.0, nz=1.0), "компенсируются"),
])
def test_formulate_table_of_known_answers(c, want):
    assert want in CH.formulate(c)
    if want == "алгоритмы почти не меняют прогноз":
        assert CH.formulate(c) == want


def test_three_synthetic_pairs_exact_known_answers():
    n = 400
    act = np.ones(n, bool)
    rv = np.exp(np.random.default_rng(5).normal(0, 0.3, n))
    Fb = rv * np.exp(np.random.default_rng(6).normal(0, 0.2, n))
    # (а) почти не меняет: сдвиг 1e-4
    Fh = Fb * (1 + 1e-4 * np.random.default_rng(1).normal(size=n))
    assert CH.formulate(CH.contrast(rv, Fh, Fb, act)) == "алгоритмы почти не меняют прогноз"
    # (б) компенсация точная: пары дат с обменом ролей (d2 = −d1, κ = 0), |ln F_h/F_b| = 0,3 > 1 %
    rv2, Fb2 = np.repeat(rv[:200], 2), np.repeat(Fb[:200], 2)
    Fh2 = Fb2 * np.exp(0.3)
    Fb2[1::2], Fh2[1::2] = Fh2[::2].copy(), Fb2[::2].copy()
    c = CH.contrast(rv2, Fh2, Fb2, act)
    assert c["kappa"] == pytest.approx(0.0, abs=1e-12) and c["delta"] == pytest.approx(0.0, abs=1e-9) and c["p1"] == 1.0
    assert CH.formulate(c) == "прогнозы меняются, но выигрыши и проигрыши компенсируются; изменения не как случайный шум: направленная часть гасит цену разброса"
    # (в) однонаправленно: rv = 1, база 2, ряд 1 — потеря ряда 0, базы 0,5 + ln 2 − 1 на каждой дате
    one = np.ones(n)
    c = CH.contrast(one, one, 2 * one, act)
    assert c["kappa"] == pytest.approx(1.0) and c["delta"] == pytest.approx(-100.0)
    assert CH.formulate(c) == "прогнозы меняются однонаправленно (лучше)"
    assert CH.formulate(CH.contrast(one, 4 * one, 2 * one, act)).endswith("(хуже)")      # ℓ(0,25) > ℓ(0,5)
    with pytest.raises(ValueError):
        CH.contrast(one, 2 * one, one, act)           # QLIKE базы = 0: контраст не определён


# ---------- коды RR-DEC на подставленных таблицах ----------
IDS = ("S-RRK", "S-RRKl", "S-RRKp", "S-RRD", "S-RCK", "S-RCD", "X1", "W5-G")


def _tables(q=None, p_holm=0.001, p_spa=0.001, g_fail=(), delta=-10.0):
    base = dict(zip(IDS, (0.9, 1.0, 1.0, 0.9, 1.0, 1.0, 1.0, 1.0)))
    base.update(q or {})
    tbl = pd.DataFrame(dict(series=list(base), qlike=list(base.values())))
    st = pd.DataFrame([dict(kind="main", hypothesis="%s|%s" % ab, n_holm=885, p_spa_block="x", delta_pct=delta, p_holm_N=p_holm, p_spa_c=p_spa) for ab in T.HYP.values()])
    rows = []
    for s in ("к W5-G", "к S-RCK"):
        rows.append(dict(set=s, id="У1-S", value=0.7 if (s, "У1-S") in g_fail else -1.0, passed=(s, "У1-S") not in g_fail))
        rows.append(dict(set=s, id="набор", value="x", passed=not any(f[0] == s for f in g_fail)))
    return tbl, pd.DataFrame(rows), st


def _dec(p1=True, **kw):
    tbl, g, st = _tables(**kw)
    chg = {"S-RRK|S-RRKl": "т", "S-RRD|S-RCD": "т2"}
    d = D.dec_rows(tbl, g, st, chg, p1).set_index("id")
    return d.loc["RR-DEC", "value"], d.loc["ответ Ж-273", "value"], d.loc["RR-DEC", "text"], d, tbl, g, st, chg


@pytest.mark.parametrize("kw,code,ans", [
    (dict(), "1", "да"),
    (dict(p1=False), "0", "нет"),
    (dict(q=dict(**{"S-RRK": 1.0})), "5", "нет"),                    # равенство QLIKE — не «лучше» (строго <)
    (dict(q={"S-RRKp": 0.85}), "4", "нет"),
    (dict(q={"S-RCK": 0.85}), "3", "нет"),
    (dict(g_fail=(("к W5-G", "У1-S"),)), "3з", "численно да, не подтверждено"),
    (dict(g_fail=(("к S-RCK", "У1-S"),)), "3з", "численно да, не подтверждено"),
    (dict(p_holm=0.2), "2", "численно да, не подтверждено"),
    (dict(p_spa=0.06), "2", "численно да, не подтверждено"),
    (dict(delta=1.0), "2", "численно да, не подтверждено"),
])
def test_rr_dec_seven_codes_on_substituted_tables(kw, code, ans):
    v, a, text, *_ = _dec(**kw)
    assert v == "RR-DEC-" + code and a == ans


def test_rr_dec_precedence_0_5_4_3_3z_2_1():
    assert _dec(p1=False, q={"S-RRK": 1.2, "S-RCK": 0.5}, g_fail=(("к W5-G", "У1-S"),), p_holm=0.9)[0] == "RR-DEC-0"
    assert _dec(q={"S-RRK": 1.2, "S-RRKp": 0.5})[0] == "RR-DEC-5"
    assert _dec(q={"S-RRKp": 0.5, "S-RCK": 0.5}, g_fail=(("к W5-G", "У1-S"),))[0] == "RR-DEC-4"
    assert _dec(q={"S-RCK": 0.5}, g_fail=(("к W5-G", "У1-S"),), p_holm=0.9)[0] == "RR-DEC-3"
    assert _dec(g_fail=(("к W5-G", "У1-S"),), p_holm=0.9)[0] == "RR-DEC-3з"


def test_h_rr4_is_separate_row_and_does_not_drive_code():
    v, a, _, d, *_ = _dec(q={"S-RRD": 1.1})
    assert (v, a) == ("RR-DEC-1", "да")
    assert bool(d.loc["H-RR4 (S-RRD к S-RCD)", "passed"]) is False and bool(d.loc["H-RR4", "passed"]) is False
    v2 = _dec(q={"S-RRD": 0.1}, p_holm=0.9)
    assert v2[0] == "RR-DEC-2" and bool(v2[3].loc["H-RR4 (S-RRD к S-RCD)", "passed"]) is True


def test_dec_texts_come_from_tables():
    _, _, t5, _, tbl, *_ = _dec(q={"S-RRK": 1.0})
    q = tbl.set_index("series")["qlike"]
    assert C.num(100 * (q["S-RRK"] - q["S-RRKl"]) / q["S-RRKl"]) in t5 and "т" in t5
    _, _, t3z, *_ = _dec(g_fail=(("к S-RCK", "У1-S"),))
    assert "У1-S к S-RCK: 0.7" in t3z
    assert "S-RCK не заменяется без решения владельца" in t3z


def test_decision_is_consistent_between_table_and_key_in_world(world):
    d = world["t"]["dec"].set_index("id")
    k = _key(world)
    assert (k["decision"], k["answer"], k["p1"]) == (d.loc["RR-DEC", "value"], d.loc["ответ Ж-273", "value"], True)
    tt = D.decide(world["t"]["dec"], world["t"]["table"], world["t"]["stats"], CH.texts(world["t"]["change"]), world["t"]["guard"])
    assert "RR-DEC-" + tt[0] == k["decision"]
    assert E.compute(world["inp"], p1=False)["dec"].set_index("id").loc["RR-DEC", "value"] == "RR-DEC-0"
