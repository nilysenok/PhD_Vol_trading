"""Р7-K11A, K11A-2/3: регистрация 14 пар до счёта (`reg11a`), сторож и запись ряда (`run11a`, `io11a`), `--check` только читает, N по своим строкам, замыкание кода; мутанты A-M14, A-M15, A-M17, A-M18, A-M19.
Реестр и каталог рядов — в tmp_path; боевой реестр не пишется (заглушка `no_real_registry_writes`). Кадр синтетический (17 бумаг × сессии 2017–2020, малая сетка деревьев)."""
from __future__ import annotations

import hashlib
import json
import pickle

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11a import io11a as IO, kadr11a as K, ladder11a as LD, reg11a as RG, run11a as RUN, walk11a as W11
from tests.gl3v_t4c9_helpers import no_real_registry_writes  # noqa: F401
from tests.test_gl3v_t4c11a_helpers import synth_frame

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(W11, "TREES", (10, 20))
    monkeypatch.setattr(LD, "N_PERM", 2)                                          # в бою 19; к2 на синтетике — 2 перестановки


def fresh(tmp_path):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return tmp_path / "REESTR.csv", out


def test_ladder_has_14_pairs_and_11_in_holm_family():
    assert LD.COUNT == 14 and len(LD.registered()) == 14 and LD.n_comparisons() == 11
    assert set(LD.IDS) - {i for i in LD.IDS if i not in LD.NOT_HYP} == {"B0", "G", "C2k"}


def test_dry_run_writes_nothing_and_write_registers_14_before_any_result(tmp_path):
    path, out = fresh(tmp_path)
    assert len(RG.register(path, dry=True, out=out)) == 14 and not path.exists()
    RG.register(path, dry=False, out=out)
    rows = reestr.read(path)
    assert len(rows) == 14 and {r["kind"] for r in rows} == {"reg"} and {r["scope"] for r in rows} == {"dev"} and {r["h"] for r in rows} == {"1"}
    assert RG.n_own(path) == 14 and len({r["code_sha"] for r in rows}) == 1 and len({r["params_sha"] for r in rows}) == 1
    g = next(r for r in rows if r["id"] == "T4C11AH1.G")["note"]
    assert "посчитано до регистрации (Р7-ARH-A)" in g and "a1_hyp.py" in g
    assert "Р7-VC10" in next(r for r in rows if r["id"] == "T4C11AH1.B0")["note"]
    with pytest.raises(reestr.RegistryError):
        RG.register(path, dry=False, out=out)


def test_refusals_before_any_write_am15(tmp_path):
    path, out = fresh(tmp_path)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, pairs=[("T4C11AH1.NOPE", 1)], out=out)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, pairs=[("T4C11AH1.B0", 1), ("T4C11AH1.B0", 1)], out=out)
    assert not path.exists()
    RG.register(path, dry=False, out=out)
    reestr.record("T4C11AH1.B0", 0.5, path, h=1)
    with pytest.raises(RG.Refusal):                                              # регистрация после счёта (№ 174)
        RG.register(path, dry=False, out=out)
    for bad in (["--bad"], [], ["--write", "--dry-run"], ["x"]):
        with pytest.raises(SystemExit):
            RG.main(bad)


def test_registration_refused_if_unit_file_already_exists(tmp_path):
    path, out = fresh(tmp_path)
    IO.unit_path(out).write_bytes(b"x")
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, out=out)
    assert not path.exists()


def test_n_own_and_n_cycle_count_only_own_rows_not_registry_tail_am15(tmp_path):
    from models_v2.gl3v.t4c11a import rep11a
    path, out = fresh(tmp_path)
    RG.register(path, dry=False, out=out)
    n0 = rep11a.n_cycle(path)
    reestr.register("T9X.B", "T9", "C2", "dev", "c", "p", "", path, h=5)          # чужая регистрация позже: N цикла не растёт (№ 178/215)
    n1 = rep11a.n_cycle(path)
    assert RG.n_own(path) == 14 and n0["N"] == n1["N"] == 11 and n0["всего"] == n1["всего"] == 14 and n1["программа"] == n0["программа"]


def test_pin_mutation_refuses_registration_am14(tmp_path, monkeypatch):
    path, out = fresh(tmp_path)
    monkeypatch.setitem(RG.K.PIN, "T4C10H1.unit_h1_O.pkl", "0" * 64)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, out=out)
    assert not path.exists()


def test_missing_verdict_refuses_registration(tmp_path, monkeypatch):
    path, out = fresh(tmp_path)
    monkeypatch.setattr(RG, "VERDICT_MARK", "такого-слова-нет-в-вердикте")
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, out=out)


def test_code_sha_follows_closure_and_excludes_io_layers_am18():
    names = {p.name for p in RG.closure()}
    assert {"kadr11a.py", "ladder11a.py", "snorm11a.py", "walk11a.py", "ser11a.py", "calc11a.py", "form10.py", "walk10.py", "feat10.py", "stat10.py", "perm10.py", "walk.py", "stupeni.py"} <= names
    assert not names & {"reg11a.py", "run11a.py", "io11a.py", "rep11a.py", "repf11a.py", "full11a.py"}


def test_code_sha_changes_with_closure_file_bytes_am18(monkeypatch):
    a = RG.code_sha()
    real = RG.Path.read_bytes
    target = next(p for p in RG.closure() if p.name == "form10.py")
    monkeypatch.setattr(RG.Path, "read_bytes", lambda self: real(self) + b"#" if self == target else real(self))
    assert RG.code_sha() != a


def test_calc_modules_do_not_read_live_fix_am14():
    for p in RG.closure():
        if "t4c11a" in str(p):
            s = p.read_text(encoding="utf-8")
            assert "FIX_h" not in s and "otchety/gl3v/FIX" not in s, p.name


def test_guard_refuses_unregistered_changed_sha_done_and_bad_args(tmp_path):
    path, out = fresh(tmp_path)
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(path, out=out, pin=False)
    RG.register(path, dry=False, out=out)
    RUN.guard(path, out=out, pin=False)
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(path, sha=("x" * 64, "y" * 64), out=out, pin=False)
    for bad in (["--h", "5"], ["--zzz"], [], ["--h", "1", "--check"], ["--c2"], ["--dry-run", "--check"]):
        with pytest.raises(SystemExit):
            RUN.parse(bad)
    assert RUN.parse(["--h", "1"]) == ("run", None) and RUN.parse(["--c2", "HGN"]) == ("c2", "HGN")


def test_guard_pin_mutation_refused_am14(tmp_path, monkeypatch):
    path, out = fresh(tmp_path)
    RG.register(path, dry=False, out=out)
    monkeypatch.setitem(RG.K.PIN, "T4C10H1.F.full_h1.parquet", "0" * 64)
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(path, out=out, pin=True)


def test_guard_refuses_one_missing_pair(tmp_path):
    path, out = fresh(tmp_path)
    RG.register(path, dry=False, pairs=LD.all_registered()[:-1], out=out)
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(path, out=out, pin=False)


@pytest.fixture(scope="module")
def synth():
    return synth_frame(nt=17)


def run_synth(tmp_path, synth, n_c2=2):
    path, out = fresh(tmp_path)
    RG.register(path, dry=False, out=out)
    u = RUN.run(path, out, fr=synth, pin=False, log=lambda *_: None)
    for ch in LD.CHAINS:
        RUN.run_c2(ch, path, out, fr=synth, n=n_c2, log=lambda *_: None)
    RUN.finish(path, out, log=lambda *_: None)
    return u, path, out


def test_end_to_end_synthetic_results_order_and_check(tmp_path, synth):
    u, path, out = run_synth(tmp_path, synth)
    assert IO.unit_path(out).exists() and u["f_name"] in ("B0", "HGN", "A3N") and u["series"]["F"].tolist() == u["series"][u["f_name"]].tolist()
    res = {r["id"]: float(r["qlike_dev"]) for r in reestr.read(path) if r["kind"] == "res"}
    assert set(res) == {LD.pid(i) for i in ("B0", "HGN", "HGNp", "HGt", "HGtm", "HGtS", "A3N", "A3Np", "A3", "INL", "C1k", "C2k", "F")}      # G — диагностика, числа нет
    assert res[LD.pid("F")] == pytest.approx(res[LD.pid(u["f_name"])])
    assert IO.check_file(out, path) == []
    assert RUN.check(path, out, log=lambda *_: None) == 0
    with pytest.raises(RUN.NotRegistered):
        RUN.run(path, out, fr=synth, pin=False, log=lambda *_: None)             # повторный счёт отказан
    with pytest.raises(RUN.NotRegistered):
        RUN.run_c2("HGN", path, out, fr=synth, n=2, log=lambda *_: None)         # файл к2 уже есть
    assert set(u["mech"]) == {f"{a}|{b}" for a, b in LD.MECH}
    assert u["key"]["date"].max() <= np.datetime64("2020-12-31")


def test_check_is_read_only_and_catches_tampering_am17(tmp_path, synth):
    u, path, out = run_synth(tmp_path, synth)
    p = IO.unit_path(out)
    snap = lambda: (hashlib.sha256(p.read_bytes()).hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest(), sorted(x.name for x in out.iterdir()), sorted(x.name for x in path.parent.iterdir()))  # noqa: E731
    h0 = snap()
    assert RUN.check(path, out, log=lambda *_: None) == 0 and h0 == snap()
    obj = pickle.loads(p.read_bytes())
    obj["u"]["series"]["HGN"] = obj["u"]["series"]["HGN"] + 1e-6                 # подмена ряда при нетронутом digest
    p.write_bytes(pickle.dumps(obj))
    assert "digest" in " ".join(IO.check_file(out, path))
    obj["digest"] = IO.digest(obj["u"])                                          # подмена вместе с digest — ловит пересчёт из входа
    p.write_bytes(pickle.dumps(obj))
    assert any("HGN" in s for s in IO.check_file(out, path))


def test_snapshot_detector_sees_a_check_that_writes_am17(tmp_path, synth, monkeypatch):
    u, path, out = run_synth(tmp_path, synth)
    snap = lambda: (hashlib.sha256(path.read_bytes()).hexdigest(), sorted(x.name for x in out.iterdir()), sorted(x.name for x in path.parent.iterdir()))  # noqa: E731
    h0 = snap()
    real = IO.check_file
    monkeypatch.setattr(IO, "check_file", lambda o=out, p=path: ((out / "side.txt").write_text("x"), real(o, p))[1])      # мутант: `--check` пишет файл
    RUN.check(path, out, log=lambda *_: None)
    assert snap() != h0


def test_check_catches_registry_value_changed_and_c2_tamper(tmp_path, synth):
    u, path, out = run_synth(tmp_path, synth)
    txt = path.read_text(encoding="utf-8").splitlines()
    i = next(k for k, s in enumerate(txt) if s.startswith("res,T4C11AH1.B0,"))
    parts = txt[i].split(",")
    parts[-2] = repr(float(parts[-2]) + 1e-3)
    txt[i] = ",".join(parts)
    path.write_text("\n".join(txt) + "\n", encoding="utf-8")
    assert any("T4C11AH1.B0" in s for s in IO.check_file(out, path))
    c2 = IO.read_c2("HGN", out)
    c2["p"] = 0.999
    IO.c2_path("HGN", out).write_text(json.dumps(c2), encoding="utf-8")
    assert any("к2 HGN" in s for s in IO.check_file(out, path))


def test_write_unit_refuses_overwrite_with_other_content(tmp_path, synth):
    u, path, out = run_synth(tmp_path, synth)
    assert "уже записан" in IO.write_unit(IO.unit_path(out), u)
    u2 = dict(u, series={**u["series"], "HGN": u["series"]["HGN"] + 1e-9})
    with pytest.raises(FileExistsError):
        IO.write_unit(IO.unit_path(out), u2)


def test_am19_fixture_blocks_writes_to_real_registry():
    with pytest.raises(AssertionError):
        reestr.record("T4C11AH1.B0", 0.1, reestr.REESTR, h=1)
    with pytest.raises(AssertionError):
        reestr.register("T4C11AH1.NOPE", "T4", "C11A", "dev", "c", "p", "", reestr.REESTR, h=1)


def test_kadr_pins_cover_c10_c8_and_own_inputs():
    names = set(K.all_pins())
    assert any(n.startswith("c11a/") for n in names) and any(n.startswith("c8/") for n in names) and any(n.startswith("c10/") for n in names)
