"""Р7-K11V, G4/G5: регистрация 14 пар до счёта, сторож, запись ряда (`run11`), `--check` только читает, N по своим строкам (В1 и В2 раздельно), правило принятия, к2. Реестр и каталог рядов — в tmp_path;
боевой реестр не пишется (заглушка `no_real_registry_writes`). Кадры синтетические (17 бумаг × сессии 2017–2021); N перестановок к2 сокращено monkeypatch'ем (в бою 99)."""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11v import calc11 as CA, io11 as IO, ladder11 as LD, perm11 as PM, reg11 as RG, run11 as RUN
from tests.gl3v_t4c9_helpers import no_real_registry_writes  # noqa: F401
from tests.gl3v_t4c11v_helpers import make_frame

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")


@pytest.fixture(autouse=True)
def small_n(monkeypatch):
    monkeypatch.setattr(PM, "N_PERM", {"ASY": 3, "DN": 2})


@pytest.fixture(scope="module")
def synth():
    return make_frame(nt=17, seed=3, w=0.0, info=0.0)


def fresh(tmp_path):
    return tmp_path / "REESTR.csv", tmp_path / "out"


def test_dry_run_writes_nothing_and_write_registers_14_before_any_result(tmp_path):
    path, _ = fresh(tmp_path)
    assert len(RG.register(path, dry=True)) == 14 and not path.exists()
    RG.register(path, dry=False)
    rows = reestr.read(path)
    assert len(rows) == 14 and {r["kind"] for r in rows} == {"reg"} and {r["scope"] for r in rows} == {"dev"}
    assert RG.n_own(path) == 12 and RG.n_own(path, "T4C11B.") == 1 and RG.n_own(path, "T4C11V2H22.") == 1
    assert RG.n_holm(path) == 10 == LD.n_comparisons()                                      # без B0 и G
    assert {r["id"] for r in rows if r["h"] == "5"} == {"T4C11B.G"} and sum(1 for r in rows if r["h"] == "22") == 13
    assert len({r["code_sha"] for r in rows}) == 1 and len({r["params_sha"] for r in rows}) == 3     # три группы входов
    g = {r["id"]: r["note"] for r in rows}
    assert "посчитано до регистрации (Р7-ARH-V1)" in g["T4C11V1H22.G"] and "v3c_asym.py" in g["T4C11V1H22.G"]
    assert "посчитано до регистрации (Р7-ARH-B)" in g["T4C11B.G"] and "b3_hyp.py" in g["T4C11B.G"]
    assert "посчитано до регистрации (Р7-ARH-V2)" in g["T4C11V2H22.G"] and "v2_d4_hyp.py" in g["T4C11V2H22.G"]
    assert any(p.name == "d4_hyp.txt" for p in RG.inputs_of("V2")) and any(p.name == "b3_hyp.py" for p in RG.inputs_of("B"))
    assert "мощность" in g["T4C11V1H22.ASY"] and "мощность" in g["T4C11V1H22.DN"] and "после просмотра" in g["T4C11V1H22.ASY"]
    with pytest.raises(reestr.RegistryError):
        RG.register(path, dry=False)


def test_refusals_before_any_write(tmp_path):
    path, _ = fresh(tmp_path)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, pairs=[("T4C11V1H22.NOPE", 22)])
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, pairs=[("T4C11V1H22.B0", 22), ("T4C11V1H22.B0", 22)])
    assert not path.exists()
    RG.register(path, dry=False)
    reestr.record("T4C11V1H22.B0", 0.5, path, h=22)
    with pytest.raises(RG.Refusal):                                                          # регистрация после счёта (№ 174)
        RG.register(path, dry=False)
    for bad in (["--bad"], [], ["--write", "--dry-run"], ["x"], ["--write", "x"]):
        with pytest.raises(SystemExit):
            RG.main(bad)


def test_n_own_counts_only_own_rows_not_registry_tail_and_holm_split(tmp_path):
    path, _ = fresh(tmp_path)
    RG.register(path, dry=False)
    reestr.register("T9X.B", "T9", "C2", "dev", "c", "p", "", path, h=5)
    assert RG.n_own(path) == 12 and len(reestr.read(path)) == 15 and RG.n_holm(path) == 10
    assert RG.n_own(path, "T4C11V2H22.") == 1 and RG.n_holm(path) != RG.n_own(path)          # N Холма В1 — по своим строкам, без B0, G (№ 178)


def test_pin_mutation_refuses_registration(tmp_path, monkeypatch):
    path, _ = fresh(tmp_path)
    monkeypatch.setitem(RG.K.PIN, "T4C9H22.unit_h22_O.pkl", "0" * 64)
    monkeypatch.setitem(RG.K.PIN9, "T4C9H22.unit_h22_O.pkl", "0" * 64)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False)
    assert not path.exists()


def test_missing_group_input_refuses_before_write(tmp_path, monkeypatch):
    path, _ = fresh(tmp_path)
    real = RG.inputs_of
    monkeypatch.setattr(RG, "inputs_of", lambda g: real(g) + ([RG.DOC / "B/diag/нет_такого.py"] if g == "B" else []))
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False)
    assert not path.exists()


def test_code_sha_follows_closure_and_excludes_io_layers():
    names = {p.name for p in RG.closure() if "t4c11v" in str(p)}
    assert {"kadr11.py", "form11.py", "ladder11.py", "perm11.py", "calc11.py"} <= names
    assert not names & {"reg11.py", "run11.py", "io11.py", "rep11.py", "full11.py", "repf11.py", "lens.py", "repg11.py"}
    assert any(p.name == "stat10.py" for p in RG.closure())                                   # замыкание идёт и по чужим расчётным модулям


def test_guard_refuses_unregistered_changed_sha_and_done(tmp_path):
    path, out = fresh(tmp_path)
    out.mkdir()
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(path, out=out, pin=False)
    RG.register(path, dry=False)
    RUN.guard(path, out=out, pin=False)
    code, params = RUN.shas()
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(path, sha=("x" * 64, params), out=out, pin=False)
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(path, sha=(code, {**params, "B": "y" * 64}), out=out, pin=False)             # sha входов Г-пары Б разошёлся — отказ
    for bad in (["--zzz"], ["--check", "--dry-run"], ["22"]):
        with pytest.raises(SystemExit):
            RUN.main(bad)


def run_synth(tmp_path, fr):
    path, out = fresh(tmp_path)
    out.mkdir(exist_ok=True)
    if not path.exists():
        RG.register(path, dry=False)
    return RUN.run(path, out, fr=fr, pin=False, log=lambda *_: None), path, out


def test_end_to_end_synthetic_no_signal_keeps_base_and_check_is_green(tmp_path, synth):
    u, path, out = run_synth(tmp_path, synth)
    assert u["f_name"] == "B0" and not u["accepted"] and u["c2_of"] == "ASY" and u["c2"]["n"] == 3        # к2 справочно для ASY
    assert np.array_equal(u["series"]["F"], u["series"]["B0"]) and IO.unit_path(out).exists()
    assert IO.check_file(out, path) == []
    res = {r["id"]: float(r["qlike_dev"]) for r in reestr.read(path) if r["kind"] == "res"}
    assert set(res) == {LD.pid(i) for i in ("B0", "ASY", "ASYL", "ASYp", "ASYs", "DN", "DN0", "DNp", "F", "C1k", "C2k")}      # G и M22 — не пары
    assert res[LD.pid("F")] == pytest.approx(res[LD.pid("B0")])
    with pytest.raises(RUN.NotRegistered):
        RUN.run(path, out, fr=synth, pin=False, log=lambda *_: None)                                 # повторный счёт отказан
    assert set(u["mech"]) == {f"{a}|{b}" for a, b in LD.MECH}


def test_end_to_end_signal_accepts_asy_first_when_it_passes_and_dn_otherwise(tmp_path):
    fr = make_frame(nt=17, seed=5, w=0.45, info=3.0, noise=0.15)
    u, path, out = run_synth(tmp_path, fr)
    passed = [s for s in LD.ORDER if u["rows"][s]["pass"]]
    assert u["f_name"] == (passed[0] if passed else "B0")                                           # S1 → S2 → B0
    assert u["accepted"] == bool(passed) and IO.check_file(out, path) == []
    if passed:
        assert u["c2_of"] == passed[0] and np.array_equal(u["series"]["F"], u["series"][passed[0]])


def test_check_is_read_only_and_catches_tampering(tmp_path, synth):
    u, path, out = run_synth(tmp_path, synth)
    p = IO.unit_path(out)
    snap = lambda: (hashlib.sha256(p.read_bytes()).hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest(), sorted(x.name for x in out.iterdir()), sorted(x.name for x in path.parent.iterdir()))  # noqa: E731
    h0 = snap()
    assert RUN.check(path, out, log=lambda *_: None) == 0 and h0 == snap()
    obj = pickle.loads(p.read_bytes())
    obj["u"]["series"]["DN"] = obj["u"]["series"]["DN"] + 1e-6                                        # подмена ряда при нетронутом digest
    p.write_bytes(pickle.dumps(obj))
    assert "digest" in " ".join(IO.check_file(out, path))
    obj["digest"] = IO.digest(obj["u"])                                                               # подмена вместе с digest — ловит пересчёт из входа
    p.write_bytes(pickle.dumps(obj))
    assert any("DN" in s for s in IO.check_file(out, path))


def test_check_catches_registry_value_changed(tmp_path, synth):
    u, path, out = run_synth(tmp_path, synth)
    txt = path.read_text(encoding="utf-8").splitlines()
    i = next(k for k, s in enumerate(txt) if s.startswith("res,T4C11V1H22.B0,"))
    parts = txt[i].split(",")
    parts[-2] = repr(float(parts[-2]) + 1e-3)
    txt[i] = ",".join(parts)
    path.write_text("\n".join(txt) + "\n", encoding="utf-8")
    assert any("T4C11V1H22.B0" in s for s in IO.check_file(out, path))


def test_write_unit_refuses_overwrite_with_other_content(tmp_path, synth):
    u, path, out = run_synth(tmp_path, synth)
    p = IO.unit_path(out)
    assert "то же" in IO.write_unit(p, u)
    u2 = {**u, "f_name": "ASY"}
    with pytest.raises(FileExistsError):
        IO.write_unit(p, u2)


def test_c2k_p_formula_and_record_values(synth):
    u = CA.compute(synth, with_c2=True, log=lambda *_: None)
    c2 = u["c2"]
    assert c2["p"] == pytest.approx((1 + c2["n_le"]) / (c2["n"] + 1)) and c2["n_le"] == sum(x <= u["f_score"]["m17"] for x in c2["m17_perm"]) and c2["seeds"] == [1, 2, 3] and c2["block"] == 22
    v = CA.record_values(u)
    assert v["F"] == v["B0"] and v["C2k"] == pytest.approx(float(np.mean(c2["d1_perm"]))) and "G" not in v and "M22" not in v


def test_mutation_registry_after_forecast_is_refused_by_guard(tmp_path, synth):
    """Мутант: ряд посчитан без регистрации — сторож отказывает до вычислений и записи, файл не создан."""
    path, out = fresh(tmp_path)
    out.mkdir()
    with pytest.raises(RUN.NotRegistered):
        RUN.run(path, out, fr=synth, pin=False, log=lambda *_: None)
    assert not IO.unit_path(out).exists() and not path.exists()


def test_mutation_holm_n_rows_or_max_over_keys_is_caught(tmp_path):
    path, _ = fresh(tmp_path)
    RG.register(path, dry=False)
    reestr.register("T4C11V1H22.EXTRA", "T4", "C11", "full", "c", "p", "", path, h=22)            # чужая «будущая» строка того же префикса (full)
    reestr.register("T7ZZ.X", "T7", "C12", "dev", "c", "p", "", path, h=22)
    assert RG.n_holm(path) == 10 and RG.n_own(path) == 13                                          # Холм: только dev без B0, G; N цикла — dev и full
    rows = reestr.read(path)
    assert RG.n_holm(path) != len(rows) and RG.n_holm(path) != len({r["id"] for r in rows})
