"""S-AM-EVAL, тестировщик: AM-DEC-0 (допуск AM-SYN не пройден; формат от 13.11 20:03): две строки DEC («AM-DEC» с числами допуска из ключа `S.AM.SYN` и «ответ Ж-268» = «нет: AM-DEC-0…»).
Фикстура — копия CHECKPOINT мира в tmp с подставным ключом `S.AM.SYN` (admitted = False, a, v, a_vals, v_vals, k, written_at, csv_sha256 — поля боевого ключа). Мутанты: ответ «да» при DEC-0; числа текста не из ключа."""
import json

import pandas as pd
import pytest

import am_eval_world as W
from models_v2.s18 import am_eval as E
from models_v2.s18 import am_eval_cfg as C

SYN = dict(admitted=False, a=False, v=True, a_vals=dict(share=0.03, d_amt=-0.02, d_amp=-0.05), v_vals=dict(d_am=-0.01, d_amp=0.02, d_amx=0.03), k=0.5, k_real=0.5, written_at="13.11.2026 19:00:00", csv_sha256="ab" * 32)
NUMS = ("share_s 0.03 при пороге 0,15", "Δ(S-AM − S-AMT) -0.02 %", "Δ(S-AM − S-AMP) -0.05 %", "k = 0.5", "S-AM -0.01, S-AMP +0.02, S-AMX +0.03 %")      # свой формат разд. 5: числа ключа


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = W.build(tmp_path_factory.mktemp("am_dec0"), mp)
    mp.undo()
    return w


def _setup(world, mp, tmp_path, syn=SYN):
    W.activate(world, mp)
    cp, rep = tmp_path / "CHECKPOINT.json", tmp_path / "rep"
    rep.mkdir(parents=True)
    d = json.loads(world["cp"].read_text(encoding="utf-8"))
    d[C.REG] = dict(n=873, n_base=873, n_wide=3451, n_wide_base=3451, registered_at="01.01.2026 00:00:00", rows=4)
    d["S.AM.SYN"] = syn
    cp.write_text(json.dumps(d, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return cp, rep


def chk_dec0(world, mp, tmp_path, syn=SYN):
    cp, rep = _setup(world, mp, tmp_path, syn)
    E.write_dec0(rep, cp)
    assert sorted(p.name for p in rep.iterdir()) == ["S_AM_DEC.csv"]
    dec = pd.read_csv(rep / "S_AM_DEC.csv", comment="#").set_index("id")
    assert list(dec.index) == ["AM-DEC", "ответ Ж-268"]
    t = dec.at["AM-DEC", "text"]
    assert dec.at["AM-DEC", "value"] == "AM-DEC-0" and t.startswith("К2 не запускался: синтетический допуск (а) не пройден:") and t.endswith("решение — владелец")
    assert all(n in t for n in NUMS), ("числа текста не из ключа S.AM.SYN", t)
    assert dec.at["ответ Ж-268", "value"] == "нет" and dec.at["ответ Ж-268", "text"].startswith("нет: AM-DEC-0")
    k = json.loads(cp.read_text(encoding="utf-8"))[C.KEY]
    assert (k["decision"], k["answer"], k["syn_written_at"], k["syn_csv_sha256"]) == ("AM-DEC-0", "нет", SYN["written_at"], SYN["csv_sha256"])
    return cp, rep


def test_dec0_two_rows_numbers_from_key_and_check_ok(world, monkeypatch, tmp_path):
    cp, rep = chk_dec0(world, monkeypatch, tmp_path)
    args = (rep, cp, world["amdir"], world["rck"], world["rcd"], world["feat"])
    assert E.check(*args) == []
    f = rep / "S_AM_DEC.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("AM-DEC-0", "AM-DEC-1"), encoding="utf-8")
    assert E.check(*args) != []                                             # подмена кода ловится


def test_dec0_other_numbers_other_text(world, monkeypatch, tmp_path):        # числа берутся из ключа, а не зашиты: другой ключ — другой текст
    syn = {**SYN, "a_vals": dict(share=0.07, d_amt=-0.03, d_amp=-0.06), "k": 1.0}
    cp, rep = _setup(world, monkeypatch, tmp_path, syn)
    E.write_dec0(rep, cp)
    t = pd.read_csv(rep / "S_AM_DEC.csv", comment="#").at[0, "text"]
    assert "share_s 0.07" in t and "k = 1" in t and "share_s 0.03" not in t


def test_dec0_refused_without_syn_or_when_admitted(world, monkeypatch, tmp_path):
    cp, rep = _setup(world, monkeypatch, tmp_path, {**SYN, "admitted": True})
    with pytest.raises(SystemExit):
        E.write_dec0(rep, cp)
    with pytest.raises(SystemExit):
        E.load_inputs(**{**W.kw(world), "ckpt": cp})                        # N не вырос — оценка рядов отказана


def test_answer_yes_at_dec0_mutation_caught(world, monkeypatch, tmp_path):
    W.mutate(monkeypatch, "am_eval_gd", [('value="нет", threshold="—", passed=False,\n', 'value="да", threshold="—", passed=False,\n')], tmp_path)
    with pytest.raises(AssertionError):
        chk_dec0(world, monkeypatch, tmp_path / "m")


def test_numbers_not_from_key_mutation_caught(world, monkeypatch, tmp_path):
    W.mutate(monkeypatch, "am_eval_gd", [('"/".join(bad) or "—", a["share"], a["d_amt"]', '"/".join(bad) or "—", 0.15, a["d_amt"]')], tmp_path)
    with pytest.raises(AssertionError, match="не из ключа"):
        chk_dec0(world, monkeypatch, tmp_path / "m")


@pytest.mark.parametrize("nm,pairs", [("answer_yes", [('value="нет", threshold="—", passed=False,\n', 'value="да", threshold="—", passed=False,\n')]),
                                      ("numbers_not_from_key", [('"/".join(bad) or "—", a["share"], a["d_amt"]', '"/".join(bad) or "—", 0.15, a["d_amt"]')])])
def test_check_catches_dec0_mutant_after_honest_write(world, monkeypatch, tmp_path, nm, pairs):     # честная запись, затем `--check` на мутанте: таблица ≠ dec0 по ключу
    cp, rep = chk_dec0(world, monkeypatch, tmp_path)
    W.mutate(monkeypatch, "am_eval_gd", pairs, tmp_path / "m")
    assert any("DEC-0" in b for b in E.check(rep, cp, world["amdir"], world["rck"], world["rcd"], world["feat"]))
