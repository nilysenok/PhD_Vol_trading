"""Р7-K11V, G6/G7: отчёт dev `rep11` (генератор, `--check` только читает, N Холма по своим строкам), full `full11` (только принятое, регистрация до счёта, побитная dev-часть), Г-отчёты `repg11`
(подмена числа в выходе диагностики или правка скрипта после регистрации не проходит). Реестр, ряды и каталоги отчётов — в tmp_path; боевой реестр не пишется (заглушка). Кадры синтетические."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11v import full11 as F11, io11 as IO, ladder11 as LD, perm11 as PM, reg11 as RG, rep11 as RP, repg11 as RPG, run11 as RUN
from models_v2.gl3v.t4c9 import rep9 as R9
from tests.gl3v_t4c9_helpers import no_real_registry_writes  # noqa: F401
from tests.gl3v_t4c11v_helpers import make_frame

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")


@pytest.fixture(autouse=True)
def small_n(monkeypatch):
    monkeypatch.setattr(PM, "N_PERM", {"ASY": 3, "DN": 2})


@pytest.fixture(scope="module")
def synth():
    return make_frame(nt=17, seed=3, w=0.0, info=0.0)


def run_synth(tmp_path, fr, name="a"):
    path, out = tmp_path / f"REESTR_{name}.csv", tmp_path / f"out_{name}"
    out.mkdir()
    RG.register(path, dry=False)
    RUN.run(path, out, fr=fr, pin=False, log=lambda *_: None)
    return path, out


def test_dev_report_is_generated_checked_read_only_and_n_is_own(tmp_path, synth):
    path, out = run_synth(tmp_path, synth)
    reestr.register("T9X.B", "T9", "C2", "dev", "c", "p", "", path, h=5)                            # хвост реестра — чужие строки
    o = RP.outputs(out, path)
    assert set(o) == {"C11V1_DEV.md", "C11V1_R1.csv", "C11V1_MECH.csv", "C11V1_YEARS.csv", "C11V1_TICK.csv", "C11V1_SNAPS.csv"}
    md = o["C11V1_DEV.md"]
    assert "N Холма В1 = 10" in md and "F ≡ B0" in md and "ожидаемом отказе" in md and "↺ отступления" in md and "к2" in md
    assert RP.n_cycle(path)["N"] == 10 == LD.n_comparisons()                                          # без B0 и G, чужие строки не считаются
    assert o["C11V1_R1.csv"].splitlines()[0].startswith("h,slot,name,base") and len(o["C11V1_R1.csv"].splitlines()) == 3
    doc = tmp_path / "doc"
    doc.mkdir()
    assert R9.sync(o, False, doc) == [] and R9.sync(o, True, doc) == []
    snap = sorted((p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in doc.iterdir())
    assert R9.sync(o, True, doc) == [] and snap == sorted((p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in doc.iterdir())      # --check не пишет
    (doc / "C11V1_DEV.md").write_text(md.replace("N Холма В1 = 10", "N Холма В1 = 12"), encoding="utf-8")
    assert R9.sync(o, True, doc) == ["C11V1_DEV.md"] and R9.sync(o, False, doc) == ["C11V1_DEV.md"]       # подмена числа ловится, перезаписи нет
    for bad in (["--zzz"], [], ["--write", "--check"], ["--check", "x"]):
        with pytest.raises(SystemExit):
            RP.main(bad)


def test_report_independent_of_registry_tail_and_later_writes(tmp_path, synth):
    """Закрытый отчёт (№ 178/215): строки реестра после регистрации цикла не меняют текст (N программы — по положению последней регистрации цикла)."""
    path, out = run_synth(tmp_path, synth)
    a = RP.outputs(out, path)
    for i in range(3):
        reestr.register(f"T9X.P{i}", "T9", "C2", "dev", "c", "p", "", path, h=5)
    assert RP.outputs(out, path) == a


def test_mutation_substituted_unit_number_is_caught(tmp_path, synth):
    path, out = run_synth(tmp_path, synth)
    p = IO.unit_path(out)
    obj = pickle.loads(p.read_bytes())
    obj["u"]["rows"]["ASY"]["m17_alt"] = obj["u"]["rows"]["ASY"]["m17_alt"] - 0.01              # подмена числа вместе с пересчитанным digest
    obj["digest"] = IO.digest(obj["u"])
    p.write_bytes(pickle.dumps(obj))
    with pytest.raises(RuntimeError):
        RP.outputs(out, path)
    obj["u"]["rows"]["ASY"]["m17_alt"] += 0.01
    obj["u"]["series"]["DN"] = obj["u"]["series"]["DN"] + 1e-6                                       # ряд подменён без пересчёта digest
    p.write_bytes(pickle.dumps(obj))
    with pytest.raises(ValueError):
        RP.outputs(out, path)


def test_mutation_decision_flipped_is_caught(tmp_path, synth):
    path, out = run_synth(tmp_path, synth)
    p = IO.unit_path(out)
    obj = pickle.loads(p.read_bytes())
    obj["u"]["f_name"] = "ASY"
    obj["digest"] = IO.digest(obj["u"])
    p.write_bytes(pickle.dumps(obj))
    with pytest.raises(RuntimeError):
        RP.outputs(out, path)                                                                        # итог бегуна ≠ решению по R1


def crafted(tmp_path, fr, f="ASY"):
    """Единица dev с принятой ступенью f (F := ряд ступени) — для проверки full на синтетике."""
    path, out = run_synth(tmp_path, fr, "c")
    u = RP.load_unit(out)
    u2 = {**u, "f_name": f, "accepted": True, "series": {**u["series"], "F": np.asarray(u["series"][f], float)}}
    out2 = tmp_path / "out2"
    out2.mkdir()
    IO.write_unit(IO.unit_path(out2), u2)
    return path, out2


def test_full_refuses_when_nothing_accepted_and_writes_nothing(tmp_path, synth):
    path, out = run_synth(tmp_path, synth)
    with pytest.raises(F11.NotAccepted):
        F11.accepted(out)
    n0 = len(reestr.read(path))
    with pytest.raises(F11.NotAccepted):
        F11.register(path, out)
    with pytest.raises(F11.NotAccepted):
        F11.calc(path, out, fr=synth, log=lambda *_: None)
    assert len(reestr.read(path)) == n0 and not F11.full_path(out).exists() and not F11.c2_path(out).exists()
    for bad in (["--zzz"], [], ["reg", "x"]):
        with pytest.raises(SystemExit):
            F11.main(bad)


def test_full_registered_before_calc_dev_part_bitwise_and_no_overwrite(tmp_path, synth, monkeypatch):
    path, out2 = crafted(tmp_path, synth)
    monkeypatch.setattr(F11.tabs, "tables", lambda key, ser, scope: {"m17": {k: 0.5 for k in ser}, "d1": {k: 0.4 for k in ser}})
    with pytest.raises(F11.NotRegistered):                                                           # без регистрации — отказ до расчёта
        F11.calc(path, out2, fr=synth, log=lambda *_: None)
    assert not F11.full_path(out2).exists()
    assert F11.register(path, out2, dry=True) == list(F11.pair_ids()) and not any(r["id"] in F11.pair_ids() for r in reestr.read(path))
    F11.register(path, out2)
    with pytest.raises(reestr.RegistryError):
        F11.register(path, out2)
    df = F11.calc(path, out2, fr=synth, log=lambda *_: None)
    d, meta = F11.read_series(out2)
    assert len(d) == len(df) == len(synth["y"]) and meta["id"] == F11.pair_ids()[0] and meta["chain"] == "ASY"
    assert np.array_equal(d["lnf"].to_numpy(float).view(np.int64), np.asarray(RP.load_unit(out2)["series"]["F"], float).view(np.int64))
    assert {r["id"] for r in reestr.read(path) if r["kind"] == "res"} >= set(F11.pair_ids())
    with pytest.raises(F11.NotRegistered):                                                           # результат уже записан — повторный счёт отказан
        F11.calc(path, out2, fr=synth, log=lambda *_: None)
    with pytest.raises(FileExistsError):
        F11.write_series(F11.full_path(out2), df.assign(lnf=df["lnf"] + 1e-9), F11.meta_now("ASY"))
    assert "то же" in F11.write_series(F11.full_path(out2), df, F11.meta_now("ASY"))


def test_mutation_full_dev_part_differs_is_refused(tmp_path, synth, monkeypatch):
    path, out2 = crafted(tmp_path, synth)
    monkeypatch.setattr(F11, "chain_lnf", lambda fr, f, l5=None: F11.FO.chain(fr, f, fr["l5"] if l5 is None else l5) + 1e-12)
    with pytest.raises(F11.K.SpecMismatch):
        F11.dry_run(out2, synth)


def test_mutation_full_code_changed_after_registration_is_refused(tmp_path, synth, monkeypatch):
    path, out2 = crafted(tmp_path, synth)
    F11.register(path, out2)
    monkeypatch.setattr(RG, "code_sha", lambda: "z" * 64)
    with pytest.raises(F11.NotRegistered):
        F11.guard(path, out2)


def g_registry(tmp_path):
    path = tmp_path / "REESTR_g.csv"
    RG.register(path, dry=False)
    return path


def test_repg_b_report_from_record_and_lens_and_n_program(tmp_path):
    path = g_registry(tmp_path)
    o = RPG.outputs("B", path)
    md = o["C11B_G.md"]
    r = RPG.record("B", path)
    assert r["code_sha"][:12] in md and r["params_sha"][:12] in md and "T4C11B.G" in md and "ступеней нет" in md.lower() and "линза" in md.lower()
    assert f"на момент регистрации = {RPG.n_program(path)}" in md and "не в N Холма" in md
    reestr.register("T9X.B", "T9", "C2", "dev", "c", "p", "", path, h=5)                              # хвост реестра отчёт не меняет
    assert RPG.outputs("B", path) == o


def test_repg_mutation_script_changed_after_registration_is_refused(tmp_path, monkeypatch):
    path = g_registry(tmp_path)
    real = RG.params_sha
    monkeypatch.setattr(RG, "params_sha", lambda g: "0" * 64 if g == "B" else real(g))              # скрипт Б изменён после регистрации
    with pytest.raises(RPG.Drift):
        RPG.outputs("B", path)
    assert RPG.outputs("V2", path)                                                                    # другая группа не затронута


def test_repg_v2_number_substituted_in_output_is_caught_by_params_sha(tmp_path, monkeypatch):
    path = g_registry(tmp_path)
    d4 = RG.DOC / "V2/diag/out/d4_hyp.txt"
    real_read = Path.read_bytes
    bad = real_read(d4).replace(b"0.", b"0,", 1)                                                      # подмена одного символа в выходе диагностики
    monkeypatch.setattr(Path, "read_bytes", lambda self: bad if self == d4 else real_read(self))
    with pytest.raises(RPG.Drift):
        RPG.outputs("V2", path)


def test_repg_parse_d4_known_answer(tmp_path):
    f = tmp_path / "d4.txt"
    f.write_text("шапка\nряд | база | М17 | М17 базы | Δ % | лет лучше | худший год % | бумаг | SE % | MDE % | p | по годам %\nA | B0 | 0.5 | 0.6 | 1.5 | 3 | -2 | 11 | 0.4 | 0.8 | 0.07 | x\n\nвторая\n", encoding="utf-8")
    d = RPG.parse_d4(f)
    assert list(d["ряд"]) == ["A"] and list(d["p"]) == ["0.07"] and len(d) == 1


def test_repg_cli_refusals():
    for bad in (["--zzz"], [], ["--write", "--check"], ["--check", "X"]):
        with pytest.raises(SystemExit):
            RPG.main(bad)
