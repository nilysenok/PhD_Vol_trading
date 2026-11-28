"""Р4-T4C4a: регистрация цикла 4 до счёта — перечень id, 52 + 4 пары, повтор отказан, ворота старта (`run.gate`) отказывают при изменении карточки, каналов, FIX, кода и при нехватке пар.

Реестр — только временный файл (боевой `REESTR.csv` в тестах не пишется). Мутации: ворота без сверки sha; `params_sha` без карточки; `code_sha` без файла пакета или без `rule.py`.
"""
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan as C2
from tests.gl3v_t4c4_helpers import PKG, caught, mutant, real

REG, RUN = real("reg"), real("run")
OLD = ("T4C2.", "T4C2H1.", "T4C2H22.", "T4C3H5.", "T4C3H22.", "T4C3H1.")


def test_ids_counts_unique_and_no_prefix_collision():
    n = {h: len(REG.ids(h)) for h in REG.HS}
    assert n == {1: 18, 5: 17, 22: 17} and sum(n.values()) == 52
    allids = [i for h in REG.HS for i in REG.ids(h)]
    assert len(set(allids)) == len(allids) and not [i for i in allids + REG.k_ids() if i.startswith(OLD)]
    assert "T4C4H1.BD" in REG.ids(1) and not any(i.endswith(".BD") for i in REG.ids(5) + REG.ids(22))
    assert REG.k_ids() == [f"T4C4K.{s}.full" for s in ("F", "D1r", "C1k", "C2k")]
    assert REG.full_ids(5, []) == [] and len(REG.full_ids(5, ["E3", "E5"])) == 5 and len(REG.full_ids(5, ["E1", "E3", "E4", "E5"])) == 6


def test_dry_run_writes_nothing_and_write_registers_52_once(tmp_path):
    p = tmp_path / "R.csv"
    assert len(REG.register(path=p, dry=True)) == 52 and not p.exists()
    REG.register(path=p, dry=False)
    rows = [r for r in reestr.read(p) if r["kind"] == "reg"]
    assert len(rows) == 52 and {r["scope"] for r in rows} == {"dev"} and {r["cycle"] for r in rows} == {"C4"}
    with pytest.raises(reestr.RegistryError):
        REG.register(path=p, dry=False)
    assert len([r for r in reestr.read(p) if r["kind"] == "reg"]) == 52, "повторная регистрация дописала строки"


def test_k_registration_four_pairs_full_scope_and_repeat_refused(tmp_path):
    p = tmp_path / "R.csv"
    REG.register_k(path=p, dry=False)
    rows = reestr.read(p)
    assert [r["id"] for r in rows] == REG.k_ids() and {r["scope"] for r in rows} == {"full"} and {r["h"] for r in rows} == {"1"}
    with pytest.raises(reestr.RegistryError):
        REG.register_k(path=p, dry=False)


def test_gate_passes_after_registration_and_refuses_on_any_change(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    for h in REG.HS:
        with pytest.raises(C2.NotFrozen):
            RUN.gate(h, p)
    REG.register(path=p, dry=False)
    for h in REG.HS:
        RUN.gate(h, p)
    monkeypatch.setattr(REG, "params_sha", lambda hs=REG.HS: "0" * 64)
    with pytest.raises(C2.NotFrozen):
        RUN.gate(5, p)
    monkeypatch.undo()
    monkeypatch.setattr(REG, "code_sha", lambda: "0" * 64)
    with pytest.raises(C2.NotFrozen):
        RUN.gate(22, p)


def test_gate_refuses_when_one_pair_is_missing(tmp_path):
    p, q = tmp_path / "R.csv", tmp_path / "Q.csv"
    REG.register(path=p, dry=False)
    lines = p.read_text(encoding="utf-8").splitlines()
    drop = next(i for i, ln in enumerate(lines) if ",T4C4H5.E4p," in ln)
    q.write_text("\n".join(lines[:drop] + lines[drop + 1:]) + "\n", encoding="utf-8")
    RUN.gate(1, q)
    with pytest.raises(C2.NotFrozen, match="не зарегистрировано"):
        RUN.gate(5, q)


def test_gate_mutant_without_sha_check_is_caught(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    REG.register(path=p, dry=False)
    old = '    if any(done[(i, str(h))]["params_sha"] != sp or done[(i, str(h))]["code_sha"] != sc for i in reg.ids(h)):\n        raise C2.NotFrozen("карточка, каналы, FIX или код изменены после регистрации")\n'
    mut = mutant("run", (old, "    pass\n"), tag="gate_no_sha")
    monkeypatch.setattr(REG, "code_sha", lambda: "1" * 64)

    def refuses_changed(mod):
        try:
            mod.gate(5, p)
        except C2.NotFrozen:
            return
        raise AssertionError("ворота пропустили изменённый код после регистрации")
    refuses_changed(RUN)
    assert caught(refuses_changed, mut), "ворота без сверки sha не пойманы"


def _copy_pkg(tmp_path):
    d = tmp_path / "pkg"
    d.mkdir()
    for n in REG.CODE_FILES:
        shutil.copy(PKG / n, d / n)
    return d


def test_code_sha_covers_every_file_and_rule(tmp_path, monkeypatch):
    base = REG.code_sha()
    d = _copy_pkg(tmp_path)
    monkeypatch.setattr(REG, "PKG", d)
    assert REG.code_sha() == base, "копия пакета даёт другой sha"
    for n in REG.CODE_FILES:
        f = d / n
        old = f.read_bytes()
        f.write_bytes(old + b"\n# x\n")
        assert REG.code_sha() != base, f"sha кода не видит правку {n}"
        f.write_bytes(old)
    rule = tmp_path / "rule.py"
    shutil.copy(REG.EXTRA[0], rule)
    rule.write_bytes(rule.read_bytes() + b"\n# x\n")
    monkeypatch.setattr(REG, "EXTRA", (rule,) + REG.EXTRA[1:])
    assert REG.code_sha() != base, "sha кода не видит правку rule.py"


def test_params_sha_covers_card_fix_and_channel_files(tmp_path, monkeypatch):
    base = REG.params_sha()
    card = tmp_path / "C4_CARD.md"
    shutil.copy(REG.CARD, card)
    monkeypatch.setattr(REG, "CARD", card)
    assert REG.params_sha() == base
    card.write_bytes(card.read_bytes() + b"x")
    assert REG.params_sha() != base, "params_sha не видит правку карточки"
    assert REG.CARD.name == "C4_CARD.md" and {p.name for p in REG.inputs_of()} >= {"FIX_h1.json", "FIX_h5.json", "FIX_h22.json", "T4c4.US.L4k.KL1.h5.parquet"}


def test_params_sha_mutant_without_card_is_caught(tmp_path, monkeypatch):
    mut = mutant("reg", ("    files = [CARD] + [CH.fix_path(h) for h in hs]", "    files = [CH.fix_path(h) for h in hs]"), tag="no_card")
    orig, card = REG.CARD, tmp_path / "C4_CARD.md"

    def sees_card(mod):
        shutil.copy(orig, card)
        monkeypatch.setattr(mod, "CARD", card)
        a = mod.params_sha()
        card.write_bytes(card.read_bytes() + b"x")
        assert mod.params_sha() != a, "params_sha не зависит от карточки"
    sees_card(REG)
    assert caught(sees_card, mut), "params_sha без карточки не пойман"
