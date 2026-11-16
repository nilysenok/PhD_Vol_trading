"""W8-T, мутанты тестировщика скрипта допуска `wt_chk` и документов: копия `models_v2/s18/wt_chk.py` с точечной заменой в tmp_path; проверки `a_*` из `test_s18_wt_chk.py` обязаны падать.
Seeds 67401…67405 (допуск на tmp_path, `_pre` подменён). Реальные ADMIT.json / ADMIT.lock и дерево не правятся; реальный `--admit` не вызывается."""
from __future__ import annotations

import copy
import json

import pytest

import test_s18_wt_chk as V
from wt_tlib import load_mutant, mp

THR = "B8_MAX, NZ_MIN, CROSS_MIN, COS_MIN, SIGN_MIN = 0.50, 0.40, 0.20, 0.80, 0.90"
EXIST = "if out.exists() or lock.exists():"
SEEDS = 'tuple(range(54000, 54050)), r1='
SNAP = 'fs += [p for p in sorted(OUTD.glob("*")) if p.is_file() and p.name not in (ADMIT.name, LOCK.name)]'

ADMIT_MUT = {
    "C01_povtor_ne_otkazyvaetsya": [(EXIST, "if out.exists():")],
    "C02_rezultat_perepisyvaetsya": [(EXIST, "if lock.exists():")],
    "C03_zamok_ne_pishetsya": [("lock.write_text(", "(lambda *a, **k: None)(")],
    "C04_zamok_bez_sha_zamykaniya": [('"sha256": _shas()},', '"sha256": {"files": {}, "closure": {}}},')],
    "C05_zamok_drugogo_formata": [('"wt-lock-1"', '"wt-lock-0"')],
}
MODES_MUT = {
    "C06_snimok_bez_vyhodov_T": [('T.OUT, WKD.ROOT / "docs/otchety/harj_struct/W6/Q"', 'WKD.ROOT / "docs/otchety/harj_struct/W6/Q"')],
    "C07_snimok_bez_dokumentov_T": [(SNAP, "fs += []")],
    "C08_tolko_chtenie_vsegda_True": [("ro = snapshot() == before", "ro = True")],
    "C09_smoke_na_seeds_dopuska": [('bad["syn"] = syn(CFG[mode])[0]', 'bad["syn"] = syn(CFG["admit"])[0]')],
}
SEED_MUT = {
    "C10_smoke_na_diapazone_dopuska": [("null=tuple(range(64700, 64750))", "null=tuple(range(54000, 54050))")],
    "C11_PRE_na_diapazone_dopuska": [("PRE_NULL, PRE_R1, PRE_PIT = 64900, 64901, 64902", "PRE_NULL, PRE_R1, PRE_PIT = 54000, 64901, 64902")],
    "C12_dopusk_nul_53000": [(SEEDS, 'tuple(range(53000, 53050)), r1=')],
    "C13_dopusk_19_realizatsij": [("range(54100, 54120)", "range(54100, 54119)")],
    "C14_N_B8_tri": [("N_B8 = 5\n", "N_B8 = 3\n")],
    "C15_B8_060": [(THR, THR.replace("0.50,", "0.60,", 1))],
    "C16_NZ_020": [(THR, THR.replace("0.40,", "0.20,", 1))],
    "C17_CROSS_010": [(THR, THR.replace("0.20,", "0.10,", 1))],
    "C18_COS_050": [(THR, THR.replace("0.80,", "0.50,", 1))],
    "C19_SIGN_050": [(THR, THR.replace("0.90", "0.50", 1))],
    "C20_literal_54500_vne_CFG": [("N_B8 = 5\n", "N_B8 = 5\nSEED_EXTRA = 54500\n")],
}
FILES_MUT = {
    "C21_FILES_bez_wt_walk": [('"models_v2/s18/wt_model.py", "models_v2/s18/wt_walk.py", ', '"models_v2/s18/wt_model.py", ')],
    "C22_FILES_bez_DIFF": [('"docs/otchety/harj_struct/W8/T/GATES.md",\n             "docs/otchety/harj_struct/W8/T/DIFF.md"]', '"docs/otchety/harj_struct/W8/T/GATES.md"]')],
    "C23_zamykanie_ne_vidit_modulej": [(".startswith(str(base))", '.startswith(str(base) + "/zzz")')],
}


@pytest.mark.parametrize("k", list(ADMIT_MUT), ids=list(ADMIT_MUT))
def test_admit_mutants(k, tmp_path, monkeypatch):
    CH = load_mutant("wt_chk", ADMIT_MUT[k], tmp_path)
    (tmp_path / "t").mkdir()
    mp(V.a_admit, CH, CH.admit, tmp_path / "t", monkeypatch)


def _after(CH):
    def fn(cfg, out, lock):
        if out.exists() or lock.exists():
            raise SystemExit("отказ")
        CH._pre()
        lock.write_text("x", encoding="utf-8")
    return fn


def _unlock(CH):
    def fn(cfg, out, lock):
        try:
            CH.admit(cfg, out, lock)
        finally:
            lock.unlink(missing_ok=True)
    return fn


@pytest.mark.parametrize("mk", [_after, _unlock], ids=["C24_zamok_posle_rascheta", "C25_zamok_snimaetsya"])
def test_admit_function_mutants(mk, tmp_path, monkeypatch):
    (tmp_path / "t").mkdir()
    mp(V.a_admit, V.CH0, mk(V.CH0), tmp_path / "t", monkeypatch)


@pytest.mark.parametrize("k", list(MODES_MUT), ids=list(MODES_MUT))
def test_modes_mutants(k, tmp_path, monkeypatch):
    CH = load_mutant("wt_chk", MODES_MUT[k], tmp_path)
    (tmp_path / "w").mkdir()
    mp(V.a_modes, CH, tmp_path / "w", monkeypatch)


@pytest.mark.parametrize("k", list(SEED_MUT), ids=list(SEED_MUT))
def test_seed_mutants(k, tmp_path):
    CH = load_mutant("wt_chk", SEED_MUT[k], tmp_path)
    mp(V.a_seeds, CH, CH.MUT_SRC)


@pytest.mark.parametrize("k", list(FILES_MUT), ids=list(FILES_MUT))
def test_files_mutants(k, tmp_path):
    mp(V.a_files, load_mutant("wt_chk", FILES_MUT[k], tmp_path))


def _rec(f):
    r = json.loads((V.TD / "ADMIT.json").read_text(encoding="utf-8"))
    f(r)
    return r


REC_MUT = {
    "F01_sha_fajla": lambda r: r["sha256"]["files"].__setitem__("models_v2/s18/wt_walk.py", "0" * 64),
    "F02_sha_zamykaniya": lambda r: r["sha256"]["closure"].__setitem__(next(iter(r["sha256"]["closure"])), "1" * 64),
    "F03_ne_dopushen": lambda r: r.__setitem__("admitted", False),
    "F04_ne_tolko_chtenie": lambda r: r.__setitem__("read_only", False),
    "F05_otkazy_v_dopuske": lambda r: r.__setitem__("fail", {"syn": ["x"]}),
    "F06_seeds_drugie": lambda r: r["seeds"].__setitem__("null", [53000, 53049]),
    "F07_B8_vyshe_poroga": lambda r: r["result"]["null_T1"].__setitem__("b8", 0.7),
    "F08_NZ_nizhe_poroga": lambda r: r["result"]["r1"].__setitem__("nz_share", 0.3),
}


@pytest.mark.parametrize("k", list(REC_MUT), ids=list(REC_MUT))
def test_frozen_mutants(k):
    mp(V.a_frozen, _rec(REC_MUT[k]))


def test_reg_mutants():
    card = (V.TD / "CARD.md").read_bytes()
    reg = json.loads((V.TD / "REG.json").read_text(encoding="utf-8"))
    mp(V.a_reg, card + b" ", reg)
    five = copy.deepcopy(reg)
    five["rows"] += [dict(five["rows"][0], id="W8-T9")] * 2
    mp(V.a_reg, card, five)
    mp(V.a_reg, card, dict(reg, note="Регистрация."))
    sw = copy.deepcopy(reg)
    sw["rows"][1]["id"] = "W6-Q2"
    mp(V.a_reg, card, sw)
    sw2 = copy.deepcopy(reg)
    sw2["rows"][1]["role"] = "ctrl"
    mp(V.a_reg, card, sw2)
