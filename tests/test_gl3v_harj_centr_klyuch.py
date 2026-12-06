"""HARJ-CENTR, T3: каждое поле клетки (степень, лаги, окно, k_up) входит в ключ ряда (память `engine`) и в sha параметров регистрации: подмена поля при том же id и h — другой ключ, другой sha, другой ряд (промах кэша, Д5).
Мутанты: ключ без полей клетки (стухший ряд подменяет новый); sha параметров без окна; id клетки не равен id из полей — отказ при чтении."""
from __future__ import annotations

import dataclasses

import pytest

from models_v2.gl3v.harj_centr import ct_shagi as SH, ct_spec as S
from tests.test_gl3v_harj_centr_kit import cell, killed_assert, load_mutant, synth

SH_MOD, SP_MOD = "models_v2.gl3v.harj_centr.ct_shagi", "models_v2.gl3v.harj_centr.ct_spec"
BASE = cell(0.5, (1, 2), 66, 1.0)
CHANGED = [dataclasses.replace(BASE, forma=0.55), dataclasses.replace(BASE, lagi=(1, 3)), dataclasses.replace(BASE, okno_mes=63), dataclasses.replace(BASE, k_up=0.8)]  # тот же id


def test_each_field_changes_fields_and_params_sha():
    for c in CHANGED:
        assert c.id == BASE.id and c.fields != BASE.fields
        for h in S.HORIZONS:
            assert S.params_sha(c, h) != S.params_sha(BASE, h) and S.params_sha(c, h, True) != S.params_sha(BASE, h, True)
    assert S.params_sha(BASE, 1) != S.params_sha(BASE, 5) and S.params_sha(BASE, 1) != S.params_sha(BASE, 1, True)


def check_cache(SHm, p) -> None:
    """Подмена поля при том же id: ряд другой (k_up = 0,8 режет сверху иначе), старый не подставляется."""
    SHm.reset()
    SHm.LOAD = lambda scope: p
    a = SHm.engine(BASE, 5, "dev")["fr"]
    b = SHm.engine(dataclasses.replace(BASE, k_up=0.8), 5, "dev")["fr"]
    assert int(a["repl"].sum()) != int(b["repl"].sum()), "подмена k_up при том же id вернула прежний ряд (стухший кэш)"
    c = SHm.engine(dataclasses.replace(BASE, lagi=(1, 3)), 5, "dev")["fr"]
    assert not (a["f"].to_numpy() == c["f"].to_numpy()).all(), "подмена набора лагов при том же id вернула прежний ряд (стухший кэш)"


def test_engine_memo_key_contains_all_fields():
    p = synth(0.5, (1, 2), spike=("AFLT", "2018-03-12"))
    check_cache(SH, p)
    SH.reset()
    SH.LOAD = None


def test_engine_memo_reuse_same_cell():
    p = synth(0.5, (1, 2), end="2018-12-31")
    SH.reset()
    SH.LOAD = lambda scope: p
    try:
        assert SH.engine(BASE, 5, "dev") is SH.engine(BASE, 5, "dev")
    finally:
        SH.reset()
        SH.LOAD = None


def test_mutant_memo_key_without_fields_is_caught():
    m = load_mutant(SH_MOD, "k = (c.id, c.fields, h, scope, S.P.N_MIN)", "k = (c.id, h, scope, S.P.N_MIN)", "key")
    p = synth(0.5, (1, 2), spike=("AFLT", "2018-03-12"))
    assert killed_assert(check_cache, m, p)


@pytest.mark.parametrize("old,new,tag", [('"fields": [c.forma, list(c.lagi), c.okno_mes, c.k_up]', '"fields": [c.forma, list(c.lagi), c.k_up]', "nowin"),
                                         ('"fields": [c.forma, list(c.lagi), c.okno_mes, c.k_up]', '"fields": [c.forma, c.okno_mes, c.k_up]', "nolag"),
                                         ('"fields": [c.forma, list(c.lagi), c.okno_mes, c.k_up]', '"fields": [c.forma, list(c.lagi), c.okno_mes]', "nok")])
def test_mutant_params_sha_without_field_is_caught(old, new, tag):
    m = load_mutant(SP_MOD, old, new, tag)

    def check():
        for c in CHANGED:
            assert m.params_sha(c, 1) != m.params_sha(BASE, 1), "поле не входит в sha параметров"

    assert killed_assert(check)


def test_id_must_equal_fields(tmp_path):
    row = {"id": "K12.L5000.J1-2.W66.U100", "forma": "0.5", "lagi": "1-2", "okno_mes": "66", "k_up": "1.0"}
    assert S.parse_cell(row, 12).fields == BASE.fields
    for k, v in (("forma", "0.55"), ("lagi", "1-3"), ("okno_mes", "63"), ("k_up", "0.8")):
        with pytest.raises(SystemExit):
            S.parse_cell({**row, k: v}, 12)
