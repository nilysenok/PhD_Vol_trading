"""S-AC-RUN (S_AC_SPEC разд. 8.2; гейты R.G1, R.G2), тестировщик: `ac_run.gate` отказывает без регистрации / при ветках syn и or / при красном `ac_reg.check` / при id вне реестра / при чужом sha rck, rcd, w5g — ДО чтения RV
(`am_walk.ctx` и `al_rule.walk2` не вызваны; № 30, AC-M13, AC-M20); `run`: первым S-ACT (вложение в S-RCK ДО записи), остальные — только при записанном `act.parquet`, перезапись отказана, rck/rcd/w5g не меняются;
S-ACOT не строится (выходы ровно {ac, act, acp, aco}); каждый ряд получает свои признаки (№ 184). Всё через tmp: `walk2`, `ctx` подменены (RV t⁺ не читается), боевые файлы и каталог AC не пишутся. Мутанты — копии `ac_run.py` (`H.mutant`)."""
import pandas as pd
import pytest

import test_s18_ac_reg_h as H
from test_s18_ac_reg_h import G, untouched  # noqa: F401
from test_s18_am_reg_h import make_rck
from models_v2.s18 import al_rule as RU
from models_v2.s18 import am_walk as W
from models_v2.s18 import ac_run as RUN

REAL = {p: H.sha(p) for p in RUN.FROZEN}


@pytest.fixture(autouse=True)
def frozen_untouched():
    yield
    assert {p: H.sha(p) for p in REAL} == REAL, "боевой rck / rcd / w5g изменён тестом (AC-M13)"


def frames(rck) -> dict:
    out = {}
    for k, f in (("AMT", 1.0), ("AM", 1.01), ("AMP", 1.03)):
        old, new = rck.copy(), rck.copy()
        old.loc[old["active"], "F"] *= f
        new.loc[new["active"], "F"] *= f * 1.002
        new["tie"] = old["active"].to_numpy()
        out[k] = dict(old=old, new=new)
    return out


def rig(tp, mp, mod=RUN, registered=True, **kw):
    """Стенд прогона: реестр, CHECKPOINT, rck, rcd, w5g и каталог выходов — копии в tp; walk2 и ctx подменены."""
    t, c, s, d = H.setup(tp, **kw)
    if registered:
        H.call(G, "register", t, c, d, s, now=H.NOW)
    rck, p = make_rck(), tp / "R" / "rck.parquet"
    p.parent.mkdir()
    rck.to_parquet(p, index=False)
    p2, p3 = tp / "R" / "rcd.parquet", tp / "R" / "w5g.parquet"
    p2.write_bytes(b"rcd"), p3.write_bytes(b"w5g")
    mp.setattr(G, "CKPT", c)
    mp.setattr(G, "AC_DIR", d)
    mp.setattr(G, "check", lambda: H.ORIG_CHECK(t, d, c, s))
    mp.setattr(G, "require", lambda i: H.ORIG_REQUIRE(i, t))
    for k, v in dict(RCK=p, OUT=d, FROZEN={p: H.sha(p)[:16], p2: H.sha(p2)[:16], p3: H.sha(p3)[:16]}).items():
        mp.setattr(mod, k, v)
    r = dict(t=t, c=c, s=s, d=d, p=p, p2=p2, p3=p3, rck=pd.read_parquet(p), calls=[], ctx=[], pos=[])
    fr = frames(r["rck"])
    mp.setattr(W, "ctx", lambda kind: r["ctx"].append(kind) or kind)
    mp.setattr(RU, "walk2", lambda ctx, positions=None: r["calls"].append(ctx) or r["pos"].append(positions) or {k: v.copy() for k, v in fr[ctx].items()})
    r["frames"] = fr
    return r


H.ORIG_CHECK, H.ORIG_REQUIRE = G.check, G.require


def refuse(match, which="AMT", rigkw=None, prep=None):
    """Детектор: run(which) обязан отказать (SystemExit с match) ДО чтения RV и без новых файлов в каталоге выходов."""
    def det(mod, tp, mp):
        r = rig(tp, mp, mod, **(rigkw or {}))
        if prep:
            prep(r, mp)
        before = H.snap(r["d"])
        try:
            mod.run(which)
        except SystemExit as e:
            bad = [] if match in str(e) else ["отказ не тот: %s" % e]
        except Exception as e:
            return ["не SystemExit: %r" % e]
        else:
            return ["отказа нет"]
        return bad + ["RV прочитана: %s %s" % (r["calls"], r["ctx"])] * bool(r["calls"] or r["ctx"]) + ["каталог выходов изменён"] * (H.snap(r["d"]) != before)
    return det


def _drop_row(r, mp):
    r["t"].write_text("\n".join(ln for ln in r["t"].read_text(encoding="utf-8").splitlines() if not ln.startswith("S-ACP")) + "\n", encoding="utf-8")


def _drop_row_check_green(r, mp):
    _drop_row(r, mp)
    mp.setattr(G, "check", lambda: [])


def _other(key):
    return lambda r, mp: r[key].write_bytes(r[key].read_bytes() + b"x")


OR_KW = dict(orr=H.OR_NO, tune=None, freeze=None, syn=None)
GATE = {
    "no_admission": refuse("допуск", rigkw=dict(syn=H.SYN_NO)),
    "or_branch": refuse("допуск", rigkw=OR_KW),
    "no_registration": refuse("нет ключа " + G.KEY, rigkw=dict(registered=False)),
    "check_red": refuse("ac_reg --check", prep=_drop_row),
    "id_missing_in_registry": refuse("нет в реестре", prep=_drop_row_check_green),
    "rck_sha_differs": refuse("AC-M13", prep=_other("p")),
    "rcd_sha_differs": refuse("AC-M13", prep=_other("p2")),
    "w5g_sha_differs": refuse("AC-M13", prep=_other("p3")),
    "ac_without_act": refuse("S-ACT не записан", which="AM"),
    "acp_without_act": refuse("S-ACT не записан", which="AMP"),
}


@pytest.mark.parametrize("name", sorted(GATE))
def test_refusals_on_honest_run(tmp_path, monkeypatch, name):
    assert GATE[name](RUN, tmp_path, monkeypatch) == []


def test_gate_passes_for_honest_registry_and_checks_every_id(tmp_path, monkeypatch):
    rig(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(G, "require", lambda i: seen.append(i))
    RUN.gate()
    assert seen == list(H.IDS)


def test_overwrite_of_existing_output_is_refused_and_file_unchanged(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    r["d"].mkdir()
    (r["d"] / "act.parquet").write_bytes(b"x")
    monkeypatch.setattr(G, "check", lambda: [])
    with pytest.raises(SystemExit, match="перезапись отказана"):
        RUN.run("AMT")
    assert (r["d"] / "act.parquet").read_bytes() == b"x" and sorted(p.name for p in r["d"].iterdir()) == ["act.parquet"]


def test_run_all_act_first_four_files_no_acot_frozen_untouched(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    before = [H.sha(r[k]) for k in ("p", "p2", "p3")]
    info = RUN.run("all")
    assert r["calls"] == ["AMT", "AM", "AMP"] == r["ctx"] and list(info) == ["AMT", "AM", "AMP"] and list(RUN.FEATURES) == ["AMT", "AM", "AMP"]       # ряд получает свои признаки (№ 184)
    assert sorted(p.name for p in r["d"].iterdir()) == ["ac.parquet", "aco.parquet", "acp.parquet", "act.parquet"] and [H.sha(r[k]) for k in ("p", "p2", "p3")] == before
    rd = lambda n: pd.read_parquet(r["d"] / ("%s.parquet" % n))
    assert rd("act").equals(r["frames"]["AMT"]["new"]) and rd("ac").equals(r["frames"]["AM"]["new"]) and rd("aco").equals(r["frames"]["AM"]["old"]) and rd("acp").equals(r["frames"]["AMP"]["new"])


def test_run_single_non_amt_after_valid_act_is_allowed(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    RUN.run("AMT")
    RUN.run("AMP")
    assert r["calls"] == ["AMT", "AMP"] and (r["d"] / "acp.parquet").exists() and not (r["d"] / "aco.parquet").exists() and not (r["d"] / "ac.parquet").exists()


def _stop(r, monkeypatch, mutate, match):
    old, new = r["frames"]["AMT"]["old"].copy(), r["frames"]["AMT"]["new"].copy()
    mutate(old, new)
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=old, new=new))
    with pytest.raises(SystemExit, match=match):
        RUN.run("AMT")
    assert sorted(p.name for p in r["d"].glob("*")) == []


def _lam_old(old, new):
    old.loc[old["lam"] > 0, "lam"] *= 1 + 1e-12


def _lam_new_without_tie(old, new):
    new["tie"] = False
    new.loc[new["lam"] > 0, "lam"] *= 1.5


def _rv_new(old, new):
    new.loc[3, "rv"] += 1e-9


def _dates_old(old, new):
    old["t_plus"] = old["t_plus"] + pd.Timedelta(days=1)


@pytest.mark.parametrize("name,fn,match", [("old_lam", _lam_old, "не вложен в S-RCK"), ("new_lam_no_tie", _lam_new_without_tie, "без ничьей"), ("rv_new", _rv_new, "rv ≠ rck"), ("dates_old", _dates_old, "t_plus ≠ rck")])
def test_act_not_nested_writes_nothing_and_stops(tmp_path, monkeypatch, name, fn, match):    # R.G2: провал — стоп, файл не записан
    _stop(rig(tmp_path, monkeypatch), monkeypatch, fn, match)


def test_act_new_may_differ_from_rck_where_tie_is_present(tmp_path, monkeypatch):            # ничья даёт право на иной λ* — ложного стопа нет
    r = rig(tmp_path, monkeypatch)
    new = r["frames"]["AMT"]["new"].copy()
    new["tie"] = True
    new.loc[new["lam"] > 0, "lam"] *= 1.5
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=r["frames"]["AMT"]["old"], new=new))
    RUN.run("AMT")
    assert (r["d"] / "act.parquet").exists()


def test_non_amt_kind_only_dates_checked_not_lam(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    RUN.run("AMT")
    new = r["frames"]["AM"]["new"].copy()
    new.loc[new["lam"] > 0, "lam"] *= 3
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=r["frames"]["AM"]["old"], new=new))
    RUN.run("AM")
    assert (r["d"] / "ac.parquet").exists()
    new["rv"] = new["rv"] + 1
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=r["frames"]["AMP"]["old"], new=new))
    with pytest.raises(SystemExit, match="rv ≠ rck"):
        RUN.run("AMP")
    assert not (r["d"] / "acp.parquet").exists()


@pytest.mark.parametrize("key", ["p", "p2", "p3"])
def test_frozen_file_changed_during_run_is_stopped(tmp_path, monkeypatch, key):               # AC-M13
    r = rig(tmp_path, monkeypatch)
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: (_other(key)(r, monkeypatch), {k: v.copy() for k, v in r["frames"]["AMT"].items()})[1])
    with pytest.raises(SystemExit, match="изменил|AC-M13"):
        RUN.run("AMT")
    assert sorted(p.name for p in r["d"].glob("*")) == []


# ---- check(): боевой путь walk2 (№ 182 в), порча, только чтение ----
def test_check_uses_battle_compute_on_one_active_month_and_honest_is_green(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    assert RUN.check() == []
    assert r["calls"] == ["AMT"] and r["ctx"] == ["AMT"] and len(r["pos"]) == 1 and r["pos"][0] == {23}          # один месяц, боевой compute
    assert H.snap(r["d"]) == {}


def test_check_catches_nonnested_old_and_inputs_only_skips_compute(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    old = r["frames"]["AMT"]["old"].copy()
    old.loc[23, "lam"] += 1e-9
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=old, new=r["frames"]["AMT"]["new"]))
    assert any("lam ≠ rck строго" in b for b in RUN.check())
    r["calls"].clear()
    assert RUN.check(True) == [] and r["calls"] == []


def test_check_inputs_catches_outputs_with_changed_pre_inclusion_F(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    r["d"].mkdir()
    bad = r["rck"].copy()
    bad.loc[0, "F"] += 1e-9                                                          # до включения F обязан совпасть с rck.F побитно
    bad.to_parquet(r["d"] / "act.parquet", index=False)
    assert any("до включения F" in b for b in RUN.check(True))
    r["rck"].to_parquet(r["d"] / "act.parquet", index=False)
    assert RUN.check(True) == []


def test_check_features_declaration_is_verified(tmp_path, monkeypatch):
    rig(tmp_path, monkeypatch)
    monkeypatch.setitem(RUN.FEATURES, "AMT", ("acot", "act"))                        # S-ACOT не строится
    assert any("FEATURES" in b for b in RUN.check(True))


# ---- мутации ----
def _fresh(mod, tp, mp, case):
    return GATE[case](mod, tp, mp)


MUT = {
    "admission_not_required": ("no_admission", ('    if REG.branch(cp) != "ok":\n', "    if False:\n")),
    "or_branch_not_refused": ("or_branch", ('    if REG.branch(cp) != "ok":\n', "    if False:\n")),
    "check_not_required": ("check_red", ('    if bad:\n        raise SystemExit("ac_run: ac_reg --check', '    if False:\n        raise SystemExit("ac_run: ac_reg --check')),
    "frozen_not_checked": ("rck_sha_differs", ("    bad = frozen_bad()\n    if bad:\n", "    bad = []\n    if bad:\n")),
    "ids_not_required": ("id_missing_in_registry", ("    for i in REG.IDS:\n", "    for i in []:\n")),
    "act_first_not_required": ("ac_without_act", ('        if kind != "AMT" and not (OUT / "act.parquet").exists():\n', "        if False:\n")),
    "registration_not_required": ("no_registration", ("    if REG.KEY not in cp:\n", "    if False:\n")),
}


@pytest.mark.parametrize("name", sorted(MUT))
def test_mutation_gate_condition_removed_is_caught(tmp_path, monkeypatch, name):
    case, pair = MUT[name]
    m = H.mutant(RUN, tmp_path / "m", pair)
    assert GATE[case](m, tmp_path / "w", monkeypatch) != [], name


def test_mutation_gate_after_rv_read_is_caught(tmp_path, monkeypatch):               # AC-M20/№ 30: сторож после чтения RV (compute читает контекст до gate)
    m = H.mutant(RUN, tmp_path / "m", ('    gate()\n    from models_v2.s18 import al_rule as RU\n    from models_v2.s18 import am_walk as W\n    return RU.walk2(W.ctx(kind), positions)',
                                       '    from models_v2.s18 import al_rule as RU\n    from models_v2.s18 import am_walk as W\n    c = W.ctx(kind)\n    gate()\n    return RU.walk2(c, positions)'))
    r = rig(tmp_path / "w", monkeypatch, m)
    _drop_row(r, monkeypatch)
    with pytest.raises(SystemExit):
        m.compute("AMT")
    assert r["ctx"] == ["AMT"]                                                        # мутант успел прочитать контекст — детектор «RV прочитана» его ловит
    r2 = rig(tmp_path / "w2", monkeypatch)
    _drop_row(r2, monkeypatch)
    with pytest.raises(SystemExit):
        RUN.compute("AMT")
    assert r2["ctx"] == []


def test_mutation_nest_not_checked_is_caught(tmp_path, monkeypatch):
    m = H.mutant(RUN, tmp_path / "m", ("        bad = nest_bad(kind, res, rck, positions)\n", "        bad = []\n"))
    r = rig(tmp_path / "w", monkeypatch, m)
    bad = r["frames"]["AMT"]["old"].copy()
    bad.loc[bad["lam"] > 0, "lam"] *= 1 + 1e-12
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=bad, new=r["frames"]["AMT"]["new"]))
    m.run("AMT")
    assert (r["d"] / "act.parquet").exists()                                          # мутант записал невложенный ряд; код автора — стоп (тест выше)


@pytest.mark.parametrize("pair,fn,match", [
    ("def tiefree_bad(new: pd.DataFrame, rck: pd.DataFrame, rows: np.ndarray) -> list:\n    \"\"\"S-ACT в месяцах без ничьей: λ*, w строго равны rck.\"\"\"\n", _lam_new_without_tie, "без ничьей"),
])
def test_mutation_tiefree_not_checked_is_caught(tmp_path, monkeypatch, pair, fn, match):
    m = H.mutant(RUN, tmp_path / "m", (pair, pair + "    return []\n"))
    r = rig(tmp_path / "w", monkeypatch, m)
    old, new = r["frames"]["AMT"]["old"].copy(), r["frames"]["AMT"]["new"].copy()
    fn(old, new)
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=old, new=new))
    m.run("AMT")
    assert (r["d"] / "act.parquet").exists()


def test_mutation_dates_not_checked_is_caught(tmp_path, monkeypatch):
    m = H.mutant(RUN, tmp_path / "m", ("def dates_bad(df: pd.DataFrame, rck: pd.DataFrame) -> list:\n", "def dates_bad(df: pd.DataFrame, rck: pd.DataFrame) -> list:\n    return []\n"))
    r = rig(tmp_path / "w", monkeypatch, m)
    r["calls"].clear()
    new = r["frames"]["AMT"]["new"].copy()
    new.loc[3, "rv"] += 1e-9
    monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=r["frames"]["AMT"]["old"], new=new))
    m.run("AMT")
    assert (r["d"] / "act.parquet").exists()


def test_mutation_frozen_overwritten_after_walk_is_caught(tmp_path, monkeypatch):    # AC-M13: прогон перезаписывает rck (мутант-запись после walk2)
    m = H.mutant(RUN, tmp_path / "m", ("        res = compute(kind, positions)\n", "        res = compute(kind, positions)\n        RCK.write_bytes(RCK.read_bytes() + b'x')\n"))
    r = rig(tmp_path / "w", monkeypatch, m)
    with pytest.raises(SystemExit, match="изменил|AC-M13"):
        m.run("AMT")
    assert sorted(p.name for p in r["d"].glob("*")) == []


def test_mutation_frozen_change_not_detected_after_walk_is_caught(tmp_path, monkeypatch):
    m = H.mutant(RUN, tmp_path / "m", ("        res = compute(kind, positions)\n", "        res = compute(kind, positions)\n        RCK.write_bytes(RCK.read_bytes() + b'x')\n"),
                 ("        if {p: _sha16(p) for p in FROZEN} != before or frozen_bad():\n", "        if False:\n"))
    r = rig(tmp_path / "w", monkeypatch, m)
    m.run("AMT")
    assert (r["d"] / "act.parquet").exists() and H.sha(r["p"]) != REAL.get(r["p"])         # мутант затёр rck и записал ряд


def test_mutation_overwrite_allowed_is_caught(tmp_path, monkeypatch):
    m = H.mutant(RUN, tmp_path / "m", ("    if p.exists():\n        raise SystemExit(", "    if False:\n        raise SystemExit("))
    r = rig(tmp_path / "w", monkeypatch, m)
    r["d"].mkdir()
    (r["d"] / "act.parquet").write_bytes(b"x")
    monkeypatch.setattr(G, "check", lambda: [])
    m.run("AMT")
    assert (r["d"] / "act.parquet").read_bytes() != b"x"


def test_mutation_ctx_of_wrong_kind_is_caught(tmp_path, monkeypatch):               # № 184: ряд получает признаки другого вида
    m = H.mutant(RUN, tmp_path / "m", ("    return RU.walk2(W.ctx(kind), positions)", '    return RU.walk2(W.ctx("AM"), positions)'))
    r = rig(tmp_path / "w", monkeypatch, m)
    m.compute("AMP")
    assert r["ctx"] == ["AM"] != ["AMP"]


@pytest.mark.parametrize("pair", [('"AM": ("aco", "ac")', '"AM": ("ac", "aco")'), ('"AMP": (None, "acp")', '"AMP": (None, "act")'), ('"AMT": (None, "act")', '"AMT": ("act", "ac")')])
def test_mutation_feature_outputs_swapped_is_caught(tmp_path, monkeypatch, pair):
    m = H.mutant(RUN, tmp_path / "m", pair)
    r = rig(tmp_path / "w", monkeypatch, m)
    try:
        m.run("all")
    except SystemExit:
        return                                                                           # мутант остановлен защитой (перезапись и т. п.) — тоже поймана
    rd = lambda n: pd.read_parquet(r["d"] / ("%s.parquet" % n)) if (r["d"] / ("%s.parquet" % n)).exists() else None
    ok = (rd("ac") is not None and rd("ac").equals(r["frames"]["AM"]["new"]) and rd("aco").equals(r["frames"]["AM"]["old"])
          and rd("acp").equals(r["frames"]["AMP"]["new"]) and rd("act").equals(r["frames"]["AMT"]["new"]))
    assert not ok


def test_mutation_acot_written_is_caught(tmp_path, monkeypatch):                    # AC-M22: S-ACOT построен (пятый файл)
    m = H.mutant(RUN, tmp_path / "m", ('FEATURES = {"AMT": (None, "act")', 'FEATURES = {"AMT": ("acot", "act")'),
                 ('    if p.name not in REG.OUTS or p.parent != REG.AC_DIR:\n', "    if False:\n"))
    r = rig(tmp_path / "w", monkeypatch, m)
    m.run("AMT")
    assert (r["d"] / "acot.parquet").exists()                                           # мутант записал acot — набор файлов ≠ 4 (тест выше проверяет ровно 4)
    r2 = rig(tmp_path / "w2", monkeypatch)
    RUN.run("all")
    assert not (r2["d"] / "acot.parquet").exists()


def test_mutation_write_outside_outs_is_caught(tmp_path, monkeypatch):
    m = H.mutant(RUN, tmp_path / "m", ('FEATURES = {"AMT": (None, "act")', 'FEATURES = {"AMT": ("zzz", "act")'))
    r = rig(tmp_path / "w", monkeypatch, m)
    with pytest.raises(SystemExit, match="запись только в"):
        m.run("AMT")
    assert list(r["d"].glob("*")) == []


def test_mutation_check_bypasses_compute_is_caught(tmp_path, monkeypatch):          # AC-M12/№ 182 в: проверка минует боевой путь
    m = H.mutant(RUN, tmp_path / "m", ('    res = compute("AMT", {a})\n', '    res = dict(old=rck.copy(), new=rck.copy().assign(tie=False))\n'))
    r = rig(tmp_path / "w", monkeypatch, m)
    m.check()
    assert r["calls"] == []                                                              # мутант не вызвал walk2; честный — вызывает (test_check_uses_battle_compute…)


def test_mutation_blind_check_is_caught(tmp_path, monkeypatch):                      # проверка слепая: порча λ* не ловится
    m = H.mutant(RUN, tmp_path / "m", ("    lam[a] += 1e-9\n", "    lam[a] += 0.0\n"))
    rig(tmp_path / "h", monkeypatch)
    assert not any("слепая" in b for b in RUN.check())
    rig(tmp_path / "w", monkeypatch, m)
    assert any("слепая" in b for b in m.check())


def test_mutation_check_with_nonnested_old_green_is_caught(tmp_path, monkeypatch):
    m = H.mutant(RUN, tmp_path / "m", ('    bad += nest_bad("AMT", res, rck, {a})\n', "    pass\n"))
    for mod, tp in ((RUN, "h"), (m, "w")):
        r = rig(tmp_path / tp, monkeypatch, mod)
        old = r["frames"]["AMT"]["old"].copy()
        old.loc[23, "lam"] += 1e-9
        monkeypatch.setattr(RU, "walk2", lambda ctx, positions=None: dict(old=old, new=r["frames"]["AMT"]["new"]))
        assert any("lam ≠ rck строго" in b for b in mod.check()) == (mod is RUN)


# ---- AC-M12: `--check-inputs` пишет ----
def _script(path, src, t, c, d):
    path.write_text(src, encoding="utf-8")
    env = dict(H.os.environ, AC_TRIALS=str(t), AC_CKPT=str(c), AC_DIR=str(d), PYTHONPATH=str(G.ROOT))
    return H.subprocess.run([H.sys.executable, "-W", "ignore", str(path), "--check-inputs"], cwd=str(G.ROOT), env=env, capture_output=True, text=True)


def test_check_inputs_cli_reads_only_and_mutation_that_writes_is_caught(tmp_path):
    t, c, s, d = H.reg(tmp_path / "w")
    src = H.Path(RUN.__file__).read_text(encoding="utf-8")
    marker = "        b = check(a[0] == \"--check-inputs\")\n"
    assert src.count(marker) == 1
    snap = H.snap(tmp_path / "w")
    p = _script(tmp_path / "honest.py", src, t, c, d)
    assert p.returncode in (0, 1) and "AC-M12" not in p.stdout and "--check-inputs" in p.stdout, p.stdout + p.stderr
    assert H.snap(tmp_path / "w") == snap
    q = _script(tmp_path / "mut.py", src.replace(marker, marker + '        REG.TRIALS.open("a", encoding="utf-8").write("# пишет\\n")\n'), t, c, d)
    assert q.returncode == 1 and "AC-M12" in q.stdout, q.stdout + q.stderr
    t.write_bytes(t.read_bytes().replace("# пишет\n".encode(), b""))
    assert H.snap(tmp_path / "w") == snap
