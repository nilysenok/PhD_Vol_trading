"""Р7-C12, K12-2/K12-3/K12-4: мутанты М15–М16 — регистрация до счёта, сторож `run12`, N по своим строкам и Холм, `--check` только читает и не зависит от последующих строк реестра, тест не пишет в боевой реестр.
Реестр и каталог рядов — в tmp_path; боевой реестр не пишется (заглушка `no_real_registry_writes`). Кадры синтетические (h5, h22: быстрые); реальные пины читаются только для sha."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c12 import calc12 as CA, io12 as IO, kadr12 as K, ladder12 as LD, reg12 as RG, run12 as RUN, stat12 as S
from tests.gl3v_t4c9_helpers import SHA, no_real_registry_writes  # noqa: F401
from tests.gl3v_t4c12_helpers import frame5, frame22

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")
QUIET = lambda *_: None  # noqa: E731


def fresh(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    return tmp_path / "REESTR.csv", out


def reg_all(path, h=None, sha=SHA):
    for hh in ([h] if h else LD.HS):
        for i in LD.registered(hh):
            reestr.register(i, "T4", "C12", "dev", *sha, "тест", path, h=hh)


def snap(*paths):
    out = {}
    for p in paths:
        p = Path(p)
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.is_file():
                out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


# ---------- М15: регистрация до прогноза ----------
def test_m15_register_dry_run_writes_nothing_and_write_makes_16(tmp_path):
    path = tmp_path / "REESTR.csv"
    assert len(RG.register(path, dry=True)) == 16 and not path.exists()
    RG.register(path, dry=False)
    rows = [r for r in reestr.read(path) if r["kind"] == "reg"]
    assert len(rows) == 16 and RG.n_own(path) == 13 == LD.n_comparisons()
    g = [r for r in rows if r["id"].endswith(".G")]
    assert len(g) == 3 and all(r["note"].startswith(LD.G_NOTE) for r in g)
    with pytest.raises(reestr.RegistryError):
        RG.register(path, dry=False)                                                                  # повтор регистрации отказан


def test_m15_register_refused_after_results_and_for_unknown_pair(tmp_path):
    path = tmp_path / "REESTR.csv"
    reestr.register("T4C12H5.B0", "T4", "C12", "dev", *SHA, "x", path, h=5)
    reestr.record("T4C12H5.B0", 0.1, path, h=5)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=True)                                                                   # результаты уже есть: регистрация после счёта
    with pytest.raises(RG.Refusal):
        RG.register(tmp_path / "R2.csv", dry=True, pairs=[("T4C12H5.NOPE", 5)])


def test_m15_n_is_own_rows_not_max_over_keys_or_rows(tmp_path):
    path = tmp_path / "REESTR.csv"
    RG.register(path, dry=False)
    for j in range(40):                                                                               # чужие строки (другие циклы) N цикла не меняют
        reestr.register(f"T4C13H1.X{j}", "T4", "C13", "dev", *SHA, "чужая", path, h=1)
    assert RG.n_own(path) == 13
    from models_v2.gl3v.t4c10 import stat10 as S10
    h = S10.holm({"a": 0.01, "b": 0.02}, RG.n_own(path))
    assert h == {"a": pytest.approx(0.13), "b": pytest.approx(0.24)}                                # Холм m = 13, не число строк (2) и не максимум по ключам
    assert S.holm({"a": 0.01, "b": 0.02}, 2) != h


def test_m15_run_guard_refuses_before_any_compute(tmp_path, monkeypatch):
    path, out = fresh(tmp_path)
    called = []
    monkeypatch.setattr(K, "frame", lambda *a, **k: called.append(a) or pytest.fail("кадр прочитан до сторожа"))
    monkeypatch.setattr(CA, "compute", lambda *a, **k: called.append("compute"))
    with pytest.raises(RUN.NotRegistered):                                                            # не зарегистрировано
        RUN.run_h(5, path, out, sha=SHA, pin=False)
    reg_all(path, 5)
    with pytest.raises(RUN.NotRegistered):                                                            # sha кода не совпал с регистрацией
        RUN.run_h(5, path, out, sha=("z" * 64, SHA[1]), pin=False)
    with pytest.raises(RUN.NotRegistered):                                                            # sha параметров не совпал
        RUN.run_h(5, path, out, sha=(SHA[0], "z" * 64), pin=False)
    reestr.record("T4C12H5.B0", 0.1, path, h=5)
    with pytest.raises(RUN.NotRegistered):                                                            # результаты уже записаны
        RUN.run_h(5, path, out, sha=SHA, pin=False)
    assert called == [] and list(out.iterdir()) == []


def test_m15_run_h5_then_h22_order_and_overwrite_refused(tmp_path):
    path, out = fresh(tmp_path)
    reg_all(path)
    with pytest.raises(RUN.NotRegistered):
        RUN.run_h(22, path, out, fr=frame22(), sha=SHA, pin=False, log=QUIET)                          # h22 до h5: условие правила 8 неизвестно
    u5 = RUN.run_h(5, path, out, fr=frame5(), sha=SHA, pin=False, log=QUIET)
    u22 = RUN.run_h(22, path, out, fr=frame22(), sha=SHA, pin=False, log=QUIET)
    assert u22["flags"]["f5s_pass"] is u5["flags"]["f5s_pass"] or u22["flags"]["f5s_pass"] == u5["flags"]["f5s_pass"]
    with pytest.raises(RUN.NotRegistered):
        RUN.run_h(5, path, out, fr=frame5(), sha=SHA, pin=False, log=QUIET)                            # повторный счёт отказан
    res = {r["id"] for r in reestr.read(path) if r["kind"] == "res"}
    assert res == {LD.pid(5, "B0"), LD.pid(5, "F5s"), LD.pid(22, "B0"), LD.pid(22, "HS22s"), LD.pid(22, "HS22ss")} and not any(i.endswith(".G") for i in res)


# ---------- М16: проверки только читают ----------
@pytest.fixture
def done(tmp_path):
    path, out = fresh(tmp_path)
    reg_all(path)
    RUN.run_h(5, path, out, fr=frame5(), sha=SHA, pin=False, log=QUIET)
    return path, out


def test_m16_check_reads_only_and_is_green(done):
    path, out = done
    before = snap(path, out)
    assert RUN.check((5,), path, out, QUIET) == 0
    assert snap(path, out) == before                                                                  # --check ничего не изменил
    mut = {**before}
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")                        # мутант «проверка пишет» — сравнение это ловит
    assert snap(path, out) != mut


def test_m16_check_catches_tampered_series_registry_and_digest(done, tmp_path):
    path, out = done
    u = IO.load(5, out)
    p = IO.unit_path(5, out)
    assert IO.check_unit(u, 5) == []
    bad = dict(u, series={**u["series"], "F5s": u["series"]["F5s"] + 1e-6})
    assert any("F5s" in b for b in IO.check_unit(bad, 5))                                             # подмена ряда: пересчёт из входа расходится
    flipped = dict(u["simp"]["F5s"], **{"pass": not u["simp"]["F5s"]["pass"]})
    assert any("решение" in b for b in IO.check_unit(dict(u, simp={"F5s": flipped}), 5))               # (42) подменён — решение не сходится с рядами
    rows = path.read_text(encoding="utf-8").replace(repr(float(u["scores"]["F5s"]["d1"])), "0.5")
    path.write_text(rows, encoding="utf-8")
    assert any("F5s" in b for b in IO.check_registry(u, 5, path))                                     # подмена результата в реестре
    raw = p.read_bytes()
    p.write_bytes(raw[:-20] + bytes(20))
    with pytest.raises(Exception):
        IO.load(5, out)


def test_m16_closed_check_independent_of_later_registry_rows(done):
    path, out = done
    assert RUN.check((5,), path, out, QUIET) == 0
    reestr.register("T4C12H5.LATER", "T4", "C12", "full", *SHA, "позднее", path, h=5)               # строки следующих листов (full, другие циклы)
    reestr.register("T4C13H5.X", "T4", "C13", "dev", *SHA, "чужая", path, h=5)
    reestr.record("T4C13H5.X", 0.2, path, h=5)
    assert RUN.check((5,), path, out, QUIET) == 0


def test_m16_tests_cannot_write_real_registry():
    with pytest.raises(AssertionError):
        reestr.register("T4C12H5.X", "T4", "C12", "dev", *SHA, "x", h=5)                              # путь по умолчанию = боевой: заглушка отказывает
