"""S-AL-RUN (S_AL_SPEC разд. 7–8; гейты R.G1, R.G2), тестировщик: `al_run.gate` отказывает без допуска / без Н.1, Н.2 / без регистрации / при красном `al_reg.check` / при чужом sha `rck.parquet` ДО чтения RV (№ 30, AL-M13, AL-M10);
`run`: первым S-ALOT (вложение в S-RCK проверяется ДО записи), остальные ряды — только при записанном `alot.parquet`, перезапись отказана, `rck.parquet` не меняется (AL-M10).
Всё через tmp: `al_rule.walk2` и `am_walk.ctx` подменены (реальная RV t⁺ не читается), боевые файлы не пишутся. Мутанты — копии `al_run.py` (`H.mutant`)."""
import pandas as pd
import pytest

import test_s18_al_reg_h as H
from test_s18_al_reg_h import G, untouched  # noqa: F401
from test_s18_am_reg_h import make_rck
from models_v2.s18 import al_rule as RU
from models_v2.s18 import am_walk as W
from models_v2.s18 import al_run as RUN

REAL_RCK = H.sha(RUN.RCK)


@pytest.fixture(autouse=True)
def rck_untouched():
    yield
    assert H.sha(RUN.RCK) == REAL_RCK, "боевой rck.parquet изменён тестом (AL-M10)"


def frames(rck) -> dict:
    out = {}
    for k, f in (("AMT", 1.0), ("AM", 1.01), ("AMP", 1.03)):
        old, new = rck.copy(), rck.copy()
        old.loc[old["active"], "F"] *= f
        new.loc[new["active"], "F"] *= f * 1.002
        new["tie"] = old["active"].to_numpy()
        out[k] = dict(old=old, new=new)
    return out


def rig(tp, mp, mod=RUN, syn=H.SYN_OK, tune=H.TUNE, registered=True):
    """Стенд прогона: реестр, CHECKPOINT, rck и каталог выходов — копии в tp; walk2 подменён."""
    t, c, s, d = H.setup(tp, syn=syn, tune=tune)
    if registered:
        H.call(G, "register", t, c, d, s, now=H.NOW)
    rck, p = make_rck(), tp / "R" / "rck.parquet"
    p.parent.mkdir()
    rck.to_parquet(p, index=False)
    mp.setattr(G, "CKPT", c)
    mp.setattr(G, "check", lambda: H.ORIG_CHECK(t, d, c, s))
    mp.setattr(G, "require", lambda i: H.ORIG_REQUIRE(i, t))
    for k, v in dict(RCK=p, RCK_SHA16=H.sha(p)[:16], OUT=d).items():
        mp.setattr(mod, k, v)
    mp.setattr(RUN.AR, "RCK", p)
    r = dict(t=t, c=c, s=s, d=d, p=p, rck=pd.read_parquet(p), calls=[])
    fr = frames(r["rck"])
    mp.setattr(W, "ctx", lambda kind: kind)
    mp.setattr(RU, "walk2", lambda ctx: r["calls"].append(ctx) or {k: v.copy() for k, v in fr[ctx].items()})
    r["frames"] = fr
    return r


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
        return bad + ["walk2 вызван: %s" % r["calls"]] * bool(r["calls"]) + ["каталог выходов изменён"] * (H.snap(r["d"]) != before)
    return det


def _drop_row(r, mp):
    r["t"].write_text("\n".join(ln for ln in r["t"].read_text(encoding="utf-8").splitlines() if not ln.startswith("S-ALP")) + "\n", encoding="utf-8")


def _drop_row_check_green(r, mp):
    _drop_row(r, mp)
    mp.setattr(G, "check", lambda: [])


def _rck_other(r, mp):
    r["p"].write_bytes(r["p"].read_bytes() + b"x")


GATE = {
    "no_admission": refuse("допуск", rigkw=dict(syn=H.SYN_NO)),
    "tune_not_passed": refuse("Н.1, Н.2", rigkw=dict(tune=dict(H.TUNE, n2=dict(passed=False)), syn=None)),
    "no_registration": refuse("нет ключа " + G.KEY, rigkw=dict(registered=False)),
    "check_red": refuse("al_reg --check", prep=_drop_row),
    "id_missing_in_registry": refuse("нет в реестре", prep=_drop_row_check_green),
    "rck_sha_differs": refuse("AL-M10", prep=_rck_other),
    "al_without_alot": refuse("S-ALOT не записан", which="AM"),
    "alp_without_alot": refuse("S-ALOT не записан", which="AMP"),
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
    (r["d"] / "alot.parquet").write_bytes(b"x")
    monkeypatch.setattr(G, "check", lambda: [])                                     # прогноз новее метки реестра — проверка реестра здесь не предмет
    with pytest.raises(SystemExit, match="перезапись отказана"):
        RUN.run("AMT")
    assert (r["d"] / "alot.parquet").read_bytes() == b"x" and sorted(p.name for p in r["d"].iterdir()) == ["alot.parquet"]


def test_run_all_alot_first_five_files_rck_untouched(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    before = H.sha(r["p"])
    info = RUN.run("all")
    assert r["calls"] == ["AMT", "AM", "AMP"] and list(info) == ["AMT", "AM", "AMP"] and list(RUN.FEATURES) == ["AMT", "AM", "AMP"]
    assert sorted(p.name for p in r["d"].iterdir()) == ["al.parquet", "alo.parquet", "alot.parquet", "alp.parquet", "alt.parquet"] and H.sha(r["p"]) == before
    assert pd.read_parquet(r["d"] / "alot.parquet").equals(r["frames"]["AMT"]["old"])                  # ALOT = старая процедура на календарных признаках
    assert pd.read_parquet(r["d"] / "al.parquet").equals(r["frames"]["AM"]["new"]) and pd.read_parquet(r["d"] / "alo.parquet").equals(r["frames"]["AM"]["old"])
    assert pd.read_parquet(r["d"] / "alp.parquet").equals(r["frames"]["AMP"]["new"]) and pd.read_parquet(r["d"] / "alt.parquet").equals(r["frames"]["AMT"]["new"])


def test_run_single_non_amt_after_valid_alot_is_allowed(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    RUN.run("AMT")
    monkeypatch.setattr(G, "check", lambda: [])                                     # прогноз новее метки реестра: проверка реестра — отдельный тест
    RUN.run("AMP")
    assert r["calls"] == ["AMT", "AMP"] and (r["d"] / "alp.parquet").exists() and not (r["d"] / "alo.parquet").exists()


def test_alot_not_nested_writes_nothing_and_stops(tmp_path, monkeypatch):           # R.G2: провал — стоп, файл не записан
    r = rig(tmp_path, monkeypatch)
    bad = r["frames"]["AMT"]["old"].copy()
    bad.loc[bad["lam"] > 0, "lam"] *= 1 + 1e-12
    monkeypatch.setattr(RU, "walk2", lambda ctx: dict(old=bad, new=r["frames"]["AMT"]["new"]))
    with pytest.raises(SystemExit, match="не вложен в S-RCK"):
        RUN.run("AMT")
    assert sorted(p.name for p in r["d"].glob("*")) == []


def test_rck_changed_during_run_is_stopped(tmp_path, monkeypatch):                  # AL-M10
    r = rig(tmp_path, monkeypatch)
    monkeypatch.setattr(RU, "walk2", lambda ctx: _rck_other(r, monkeypatch) or {k: v.copy() for k, v in r["frames"]["AMT"].items()})
    with pytest.raises(SystemExit, match="rck.parquet изменился|вложен"):
        RUN.run("AMT")
    assert sorted(p.name for p in r["d"].glob("*")) == []


# ---- мутации ----
MUT = {
    "admission_not_required": ("no_admission", ('    if REG.branch(cp) != "ok":\n', "    if False:\n")),
    "check_not_required": ("check_red", ("    if bad:\n        raise SystemExit(\"al_run: al_reg --check", "    if False:\n        raise SystemExit(\"al_run: al_reg --check")),
    "rck_sha_not_checked": ("rck_sha_differs", ("    if AR.rck_sha() != RCK_SHA16:\n", "    if False:\n")),
    "alot_first_not_required": ("al_without_alot", ('        if kind != "AMT" and not (OUT / "alot.parquet").exists():\n', "        if False:\n")),
    "registration_not_required": ("no_registration", ("    if REG.KEY not in cp:\n", "    if False:\n")),
}


@pytest.mark.parametrize("name", sorted(MUT))
def test_mutation_gate_condition_removed_is_caught(tmp_path, monkeypatch, name):
    case, pair = MUT[name]
    m = H.mutant(RUN, tmp_path / "m", pair)
    got = GATE[case](m, tmp_path / "w", monkeypatch)
    assert got != [], name


def test_mutation_nest_not_checked_is_caught(tmp_path, monkeypatch):                # AL-M10/R.G2: вложение не проверяется — файл записан
    m = H.mutant(RUN, tmp_path / "m", ("        if old_n == \"alot\":\n", "        if False:\n"))
    r = rig(tmp_path / "w", monkeypatch, m)
    bad = r["frames"]["AMT"]["old"].copy()
    bad.loc[bad["lam"] > 0, "lam"] *= 1 + 1e-12
    monkeypatch.setattr(RU, "walk2", lambda ctx: dict(old=bad, new=r["frames"]["AMT"]["new"]))
    m.run("AMT")
    assert (r["d"] / "alot.parquet").exists()                                       # мутант записал невложенный ряд
    r2 = rig(tmp_path / "w2", monkeypatch)                                          # тот же вход на коде автора — стоп, ничего не записано
    monkeypatch.setattr(RU, "walk2", lambda ctx: dict(old=bad, new=r2["frames"]["AMT"]["new"]))
    with pytest.raises(SystemExit, match="не вложен в S-RCK"):
        RUN.run("AMT")
    assert list(r2["d"].glob("*")) == []


def test_mutation_rck_overwritten_is_caught(tmp_path, monkeypatch):                 # AL-M10: прогон перезаписывает rck (мутант-запись после walk2)
    m = H.mutant(RUN, tmp_path / "m", ("        res = RU.walk2(W.ctx(kind))\n", "        res = RU.walk2(W.ctx(kind))\n        RCK.write_bytes(RCK.read_bytes() + b'x')\n"))
    r = rig(tmp_path / "w", monkeypatch, m)
    with pytest.raises(SystemExit, match="изменился"):
        m.run("AMT")
    assert sorted(p.name for p in r["d"].glob("*")) == []
