"""Р7-K9, K9-3/K9-4: регистрация 27 пар до счёта (О11), сторож и запись ряда (`run9`), `--check` только читает (О13), N по своим строкам (О10), к2, условные ступени.
Реестр и каталог рядов — в tmp_path; боевой реестр не пишется (заглушка `no_real_registry_writes`)."""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c9 import calc9 as CA, io9 as IO, ladder9 as LD, reg9 as RG, run9 as RUN
from tests.gl3v_t4c9_helpers import make_frame, no_real_registry_writes  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")
HOL = pd.bdate_range("2017-03-01", "2021-12-30")[::9]


def fresh(tmp_path):
    return tmp_path / "REESTR.csv", tmp_path / "out"


def test_ladder_counts_and_ids_per_card():
    assert {h: len(LD.registered(h)) for h in LD.HS} == {1: 7, 5: 12, 22: 8} and len(LD.all_registered()) == 27
    assert LD.IDS[22] == ("B0", "HS22", "HS22p", "HS22L", "F", "C1k", "C2k", "G")
    assert LD.IDS[5] == ("B0", "F5c", "F5cp", "F5cL", "A1", "A2", "F5cs", "F5csp", "F", "C1k", "C2k", "G")
    assert LD.pid(5, "F5cs") == "T4C9H5.F5cs" and LD.role_of(5, "A1") == "abl" and LD.is_conditional(5, "F5cs") and not LD.is_conditional(5, "F5c")
    assert "мощность: F5c — на грани; F5cs — заведомо недостаточна" in LD.note_of(5, "F5c")
    g = LD.note_of(1, "G")
    assert "посчитано до регистрации (Р7-ARH9)" in g and "d3_h1.py" in g and "d4_cal.py" in g


def test_dry_run_writes_nothing_and_write_registers_27_before_any_result(tmp_path):
    path, _ = fresh(tmp_path)
    assert len(RG.register(path, dry=True)) == 27 and not path.exists()
    RG.register(path, dry=False)
    rows = reestr.read(path)
    assert len(rows) == 27 and {r["kind"] for r in rows} == {"reg"} and {r["scope"] for r in rows} == {"dev"}
    assert RG.n_own(path) == 27 and len({r["code_sha"] for r in rows}) == 1 and len({r["params_sha"] for r in rows}) == 1
    with pytest.raises(reestr.RegistryError):
        RG.register(path, dry=False)                                          # повтор: регистрация не дублируется
    assert len(reestr.read(path)) == 27


def test_refusals_before_any_write(tmp_path):
    path, _ = fresh(tmp_path)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, pairs=[("T4C9H1.NOPE", 1)])               # не заявлено в лестнице
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, pairs=[("T4C9H1.B0", 1), ("T4C9H1.B0", 1)])
    assert not path.exists()
    RG.register(path, dry=False)
    reestr.record("T4C9H1.B0", 0.5, path, h=1)
    with pytest.raises(RG.Refusal):                                            # регистрация после счёта (О11): в реестре уже есть результат T4C9*
        RG.register(path, dry=False)
    for bad in (["--bad"], [], ["--write", "--dry-run"], ["x"]):
        with pytest.raises(SystemExit):
            RG.main(bad)


def test_n_own_counts_only_own_rows_not_registry_tail(tmp_path):
    path, _ = fresh(tmp_path)
    reestr.register("T9X.A", "T9", "C1", "dev", "c", "p", "", path, h=1)
    RG.register(path, dry=False)
    reestr.register("T9X.B", "T9", "C2", "dev", "c", "p", "", path, h=5)         # чужая регистрация после нас не меняет N цикла
    assert RG.n_own(path) == 27 and len(reestr.read(path)) == 29


def test_pin_mutation_refuses_registration(tmp_path, monkeypatch):
    path, _ = fresh(tmp_path)
    monkeypatch.setitem(RG.K.PIN, "T4C8H1.unit_h1_O.pkl", "0" * 64)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False)
    assert not path.exists()


def test_code_sha_follows_closure_not_directory_and_excludes_io_layers():
    names = {p.name for p in RG.closure() if "t4c9" in str(p)}
    assert {"kadr9.py", "stupeni.py", "procr9.py", "stat9.py", "perm9.py", "calc9.py", "ladder9.py"} <= names
    assert not names & {"reg9.py", "run9.py", "io9.py"}                          # слои ввода-вывода — вне замыкания (№ 217)


def test_guard_refuses_unregistered_changed_sha_and_done(tmp_path):
    path, out = fresh(tmp_path)
    out.mkdir()
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(22, path, out=out, pin=False)                                  # не зарегистрировано до расчёта
    RG.register(path, dry=False)
    RUN.guard(22, path, out=out, pin=False)
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(22, path, sha=("x" * 64, "y" * 64), out=out, pin=False)         # код или карточки изменены после регистрации
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(7, path, out=out, pin=False)


def run_synth(h, tmp_path, **kw):
    path, out = fresh(tmp_path)
    out.mkdir(exist_ok=True)
    if not path.exists():
        RG.register(path, dry=False)
    fr = make_frame(h, nt=17, seed=kw.pop("seed", 8), holidays=HOL, **kw)
    u = RUN.run_h(h, path, out, fr=fr, pin=False, procs=1, log=lambda *_: None)
    return u, path, out, fr


def test_h22_end_to_end_synthetic_writes_unit_registers_results_and_check_is_green(tmp_path):
    u, path, out, fr = run_synth(22, tmp_path, hh_info=0.9)
    assert u["f_name"] == "HS22" and u["c2"]["n"] == 99 and len(u["c2"]["m17_perm"]) == 99
    assert IO.unit_path(22, out).exists() and IO.check_file(22, out, path) == []
    res = {r["id"]: float(r["qlike_dev"]) for r in reestr.read(path) if r["kind"] == "res"}
    assert set(res) == {LD.pid(22, i) for i in ("B0", "HS22", "HS22p", "HS22L", "F", "C1k", "C2k")}      # G — диагностика, числа нет
    assert res[LD.pid(22, "F")] == pytest.approx(res[LD.pid(22, "HS22")])
    with pytest.raises(RUN.NotRegistered):
        RUN.run_h(22, path, out, fr=fr, pin=False, log=lambda *_: None)          # повторный счёт отказан


def test_check_is_read_only_and_catches_tampering(tmp_path):
    u, path, out, fr = run_synth(22, tmp_path, hh_info=0.9)
    p = IO.unit_path(22, out)
    h0 = (hashlib.sha256(p.read_bytes()).hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest(), sorted(x.name for x in out.iterdir()), sorted(x.name for x in path.parent.iterdir()))
    assert RUN.check((22,), path, out, log=lambda *_: None) == 0
    assert h0 == (hashlib.sha256(p.read_bytes()).hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest(), sorted(x.name for x in out.iterdir()), sorted(x.name for x in path.parent.iterdir()))
    obj = pickle.loads(p.read_bytes())
    obj["u"]["series"]["HS22"] = obj["u"]["series"]["HS22"] + 1e-6                # подмена ряда при нетронутом digest
    p.write_bytes(pickle.dumps(obj))
    assert "digest" in " ".join(IO.check_file(22, out, path))
    obj["digest"] = IO.digest(obj["u"])                                           # подмена вместе с digest — ловит пересчёт из входа
    p.write_bytes(pickle.dumps(obj))
    assert any("HS22" in s for s in IO.check_file(22, out, path))


def test_check_catches_registry_value_changed(tmp_path):
    u, path, out, fr = run_synth(22, tmp_path, hh_info=0.9)
    txt = path.read_text(encoding="utf-8").splitlines()
    i = next(k for k, s in enumerate(txt) if s.startswith("res,T4C9H22.B0,"))
    parts = txt[i].split(",")
    parts[-2] = repr(float(parts[-2]) + 1e-3)
    txt[i] = ",".join(parts)
    path.write_text("\n".join(txt) + "\n", encoding="utf-8")
    assert any("T4C9H22.B0" in s for s in IO.check_file(22, out, path))


def test_h1_no_gain_keeps_base_and_no_c2(tmp_path):
    u, path, out, fr = run_synth(1, tmp_path, edge=0.0, hh_info=0.5)
    assert u["f_name"] == "B0" and u["c2"] is None and not u["accepted"]
    assert IO.check_file(1, out, path) == [] and "T4C9H1.C2k" not in {r["id"] for r in reestr.read(path) if r["kind"] == "res"}
    assert np.array_equal(u["series"]["F"], u["series"]["B0"])


def test_h5_conditional_f5cs_only_when_f5c_accepted(tmp_path):
    fr = make_frame(5, nt=17, seed=8, holidays=HOL, hh_info=0.9)
    u = CA.compute(fr, with_c2=False, log=lambda *_: None)
    assert u["rows"]["F5c"]["pass"] and "F5cs" in u["rows"] and "F5cs" in u["series"] and "F5csp" in u["series"]
    bad_chk = IO.check_unit({**u, "h": 5}, 5)                                    # пересчёт: пулы побитно, R — с допуском; к2 здесь не считался (with_c2=False)
    assert [s for s in bad_chk if not s.startswith("к2")] == []
    bad = make_frame(5, nt=17, seed=8, holidays=HOL, hh_info=0.0)
    bad["hh"] = bad["b0"] - 0.6                                                 # вход хуже базы ⇒ F5c отвергнута
    ub = CA.compute(bad, with_c2=False, log=lambda *_: None)
    assert not ub["rows"]["F5c"]["pass"] and "F5cs" not in ub["rows"] and "F5cs" not in ub["series"] and ub["f_name"] == "B0"
    assert "F5cs" not in CA.record_values(ub) and ub["c2"] is None


def test_c2k_n_is_19_for_r_chain_and_99_otherwise_and_p_formula():
    fr = make_frame(22, nt=17, seed=3, holidays=HOL, hh_info=0.9)
    fr = CA.with_state(fr) if False else fr
    u = CA.compute(fr, with_c2=True, log=lambda *_: None)
    c2 = u["c2"]
    assert c2["n"] == 99 and c2["block"] == 22 and c2["p"] == pytest.approx((1 + c2["n_le"]) / 100) and c2["n_le"] == sum(x <= u["f_score"]["m17"] for x in c2["m17_perm"])
    from models_v2.gl3v.t4c9 import perm9 as PM
    assert PM.N_PERM["R"] == 19


def test_record_values_contains_mean_d1_of_c2k_and_f_equals_chain():
    fr = make_frame(22, nt=17, seed=3, holidays=HOL, hh_info=0.9)
    u = CA.compute(fr, with_c2=True, log=lambda *_: None)
    v = CA.record_values(u)
    assert v["F"] == v["HS22"] and v["C2k"] == pytest.approx(float(np.mean(u["c2"]["d1_perm"]))) and "G" not in v
