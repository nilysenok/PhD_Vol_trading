"""sravn: версия XGBoost берётся из VYBOR.csv (картина А), а не зашита; реестры ступеней и форм знают каждую пару POPYTKI.csv (баг 05.12.2026: `sravn_data.load_xgb` регистрировал
только круг 5 — версия круга 6 T12_18gp12 · T2c30 роняла `sravn_run` `KeyError: 'T12_18gp12'`).

Чтение реальных ячеек — в СВЕЖЕМ процессе (реестры процесса pytest не трогаем): `register_all` знает все ступени и формы POPYTKI.csv; `load_xgb` версии картины А читает ряд
(красный до правки: KeyError). Мутант (копия пакета): регистрация круга 5 вместо единой — версия круга 6 не регистрируется.
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
import test_gl3v_xgbtik_helpers as HH

from models_v2.gl3v.xgbtik import consts, sravn_data as D

pytestmark = pytest.mark.skipif(not (D.VYBOR.exists() and D.POPYTKI.exists() and consts.CELLS.exists()), reason="нет VYBOR.csv, POPYTKI.csv или ячеек")
ENV = {"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}

MISSING = """
import json
from models_v2.gl3v.xgbtik import consts, ocenka, sravn_data as D
D.register_all()
pairs = {(r["stupen"], r["forma"]) for r in D._table(D.POPYTKI)} | {D.version(h) for h in (1, 5, 22)}
print(json.dumps(sorted(f"{s} · {f}" for s, f in pairs if s not in consts.STAGES or f not in ocenka.FORMS)))
"""
LOAD = """
from models_v2.gl3v.xgbtik import sravn_data as D
df = D.load_xgb(1)
print(len(df), int(df["loss"].notna().sum()))
"""


def fresh(code: str):
    return subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=consts.ROOT, env={**ENV, "PYTHONPATH": str(consts.ROOT)}, capture_output=True, text=True)


def test_register_all_knows_every_pair_of_popytki_and_vybor():
    r = fresh(MISSING)
    assert r.returncode == 0, r.stderr[-1500:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == []


def test_load_xgb_reads_the_version_of_vybor_in_a_fresh_process():
    r = fresh(LOAD)  # до правки здесь был KeyError: версия круга 6 не зарегистрирована
    assert r.returncode == 0, r.stderr[-1500:]
    n, ok = (int(x) for x in r.stdout.strip().splitlines()[-1].split())
    assert n > 0 and 0 < ok <= n


def test_mutant_registration_of_round_5_only_is_caught(tmp_path):
    pkg = HH.mutant(tmp_path, "sravn_data.py", "from . import st22_otchet\n    st22_otchet.st22_register_all()", "from . import st12_otchet\n    st12_otchet.st12_register_all()")
    mod, cons = HH.mod(pkg, "sravn_data"), HH.mod(pkg, "consts")
    mod.register_all()
    stupen = D.version(1)[0]  # версия картины А — из настоящего VYBOR.csv (в копии пакета пути относительны каталога копии)
    assert stupen not in cons.STAGES and "T12_17o" in cons.STAGES  # мутант не знает версии картины А (круг 6) — тест на настоящем пакете этого не допускает
