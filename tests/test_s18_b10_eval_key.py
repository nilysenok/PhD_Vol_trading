"""S-B10-EVAL-1 (Ж-260, E1.G2), тестировщик: ключ `S.B10.eval` раньше таблиц с p (№ 147), `b10_eval.write/check/amend` (только tmp), `--check` не пишет (№ 123), формат слияния CHECKPOINT.
Боевые выходы, реестр и CHECKPOINT в tests не пишутся: `write` идёт в tmp-копию, `load_inputs` подменён на синтетику; боевые файлы только читаются (sha входов)."""
import hashlib
import json
import os
import shutil
import time

import pytest

import test_s18_b10_eval_fx as FX
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import b10_eval as E
from models_v2.s18 import b10_eval_chk as K
from models_v2.s18 import b10_eval_cfg as C

GAIN = {FX.B: 0.5, FX.RK: 0.1, FX.BP: 0.1, FX.BC: 0.1, FX.BS: 0.1, FX.BF: 0.1, "S-RCD": 0.1}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def key_setup(tmp_path, written="12.11.2026 01:47:00", registered="12.11.2026 01:28:31", mtime="12.11.2026 01:48:00"):
    rep, ckpt = tmp_path / "rep", tmp_path / "CHECKPOINT.json"
    rep.mkdir(parents=True)
    tx = {n: "# " + E.MARK + "\nx\n1\n" for n in E.OUTS}
    ts = time.mktime(time.strptime(mtime, "%d.%m.%Y %H:%M:%S"))
    for n, v in tx.items():
        (rep / n).write_text(v, encoding="utf-8")
        os.utime(rep / n, (ts, ts))
    (rep / "S_B10_NULL.csv").write_bytes(E.NULL.read_bytes())
    os.utime(rep / "S_B10_NULL.csv", (ts - 3600, ts - 3600))
    cp = {"S.B10.registered": dict(registered_at=registered), C.KEY: dict(written_at=written, outputs={n: sha(v.encode("utf-8")) for n, v in tx.items()}, inputs={"docs/otchety/harj_struct/S_B10_NULL.csv": sha(E.NULL.read_bytes())})}
    ckpt.write_text(json.dumps(cp), encoding="utf-8")
    return rep, ckpt, tx, cp


def test_p_key_order_known_answers_and_mutations(tmp_path):
    rep, ckpt, tx, cp = key_setup(tmp_path)
    assert K.p_key({}, rep, ckpt, tx) == []
    r2, c2, tx2, _ = key_setup(tmp_path / "late", written="12.11.2026 01:49:00")          # ключ записан после таблиц с p (№ 147)
    assert any("позже самой ранней таблицы" in b for b in K.p_key({}, r2, c2, tx2))
    r3, c3, tx3, _ = key_setup(tmp_path / "pre", registered="12.11.2026 01:50:00")      # ключ раньше регистрации
    assert any("регистрации" in b for b in K.p_key({}, r3, c3, tx3))
    r4, c4, tx4, _ = key_setup(tmp_path / "hash")
    tx4["S_B10_TABLE.csv"] += "2\n"                                                     # число в таблице подменено, хэш ключа прежний
    assert any("хэш таблицы" in b for b in K.p_key({}, r4, c4, tx4))
    r5, c5, tx5, _ = key_setup(tmp_path / "mark")
    tx5["S_B10_DEC.csv"] = "без пометки\n"
    assert any("пометка" in b for b in K.p_key({}, r5, c5, tx5))
    r7, c7, tx7, cp7 = key_setup(tmp_path / "nullsha")
    cp7[C.KEY]["inputs"]["docs/otchety/harj_struct/S_B10_NULL.csv"] = "0" * 64
    c7.write_text(json.dumps(cp7), encoding="utf-8")
    assert any("S_B10_NULL.csv" in b for b in K.p_key({}, r7, c7, tx7))
    r8, c8, tx8, _ = key_setup(tmp_path / "nonull")
    (r8 / "S_B10_NULL.csv").unlink()
    assert any("S_B10_NULL.csv" in b for b in K.p_key({}, r8, c8, tx8))
    r9, c9, tx9, _ = key_setup(tmp_path / "nullafter", written="12.11.2026 01:00:00", mtime="12.11.2026 01:48:00")   # ключ раньше нулевой синтетики
    os.utime(r9 / "S_B10_NULL.csv", (time.mktime(time.strptime("12.11.2026 01:30:00", "%d.%m.%Y %H:%M:%S")),) * 2)
    cp9 = json.loads(c9.read_text(encoding="utf-8"))
    cp9["S.B10.registered"]["registered_at"] = "12.11.2026 00:30:00"
    c9.write_text(json.dumps(cp9), encoding="utf-8")
    assert any("раньше S_B10_NULL.csv" in b for b in K.p_key({}, r9, c9, tx9))
    c6 = tmp_path / "nokey.json"
    c6.write_text(json.dumps({"S.B10.registered": {}}), encoding="utf-8")
    assert K.p_key({}, rep, c6, tx) == ["ключа S.B10.eval нет"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    FX.patch_boot(monkeypatch)
    inp = FX.inputs(GAIN)
    FX.patch_eval(monkeypatch, inp)
    rep, ckpt = tmp_path / "rep", tmp_path / "CHECKPOINT.json"
    rep.mkdir()
    shutil.copyfile(E.NULL, rep / "S_B10_NULL.csv")
    ckpt.write_text(json.dumps({"S.B10.registered": dict(registered_at="01.01.2026 00:00:00", n=863, n_wide=3431), "S.RCD.registered": dict(n=858, n_wide=3421)}, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(E, "load_inputs", lambda c=None: inp)
    monkeypatch.setattr(K, "p_saved", lambda t, rep_: [])                               # сверка с таблицами прежних этапов читает боевые файлы
    yield inp, rep, ckpt, monkeypatch
    monkeypatch.undo()
    S.idx_for.cache_clear()


def test_write_puts_key_before_tables_and_check_is_read_only_n123(world, tmp_path):
    inp, rep, ckpt, mp = world
    log, orig = [], type(rep).write_text
    mp.setattr(type(rep), "write_text", lambda self, *a, **k: (log.append(self.name), orig(self, *a, **k))[1])
    E.write(rep, ckpt)
    assert log[0] == "CHECKPOINT.json" and sorted(log[1:]) == sorted(E.OUTS) and E.KEY in json.loads(ckpt.read_text(encoding="utf-8"))
    mp.setattr(type(rep), "write_text", orig)
    k = json.loads(ckpt.read_text(encoding="utf-8"))[E.KEY]
    assert (k["n_holm"], k["n_holm_wide"], k["m_family"], k["boot"], k["boot_block"], k["lag_main"], k["ktrim"], k["n"]) == (863, 3431, 10, 10000, 20, 8, 22, 2198)
    assert set(k["outputs"]) == set(E.OUTS) and k["decision"] in "12345" and isinstance(k["h_b10"], bool) and k["a_b10"] in ("1", "2", "3", "4-5", "4", "5")
    assert E.check(rep, ckpt) == []
    h0 = E.tree_hash(rep, ckpt)
    E.check(rep, ckpt)
    assert E.tree_hash(rep, ckpt) == h0
    assert "S.RCD.registered" in json.loads(ckpt.read_text(encoding="utf-8"))               # чужие ключи при слиянии не потеряны
    # мутант 1: ключ слит ПОСЛЕ таблиц (№ 147)
    r2, c2 = tmp_path / "rep2", tmp_path / "C2.json"
    r2.mkdir()
    shutil.copyfile(E.NULL, r2 / "S_B10_NULL.csv")
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    cp.pop(E.KEY)
    c2.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    real_merge = E.merge_checkpoint
    mp.setattr(E, "merge_checkpoint", lambda *a, **k2: None)
    t = E.write(r2, c2)
    time.sleep(2.5)                                                                     # допуск проверки — 1 с
    real_merge(c2, t, E.texts(t, inp["tp"]), inp)
    assert any("позже самой ранней таблицы" in b for b in E.check(r2, c2))
    mp.setattr(E, "merge_checkpoint", real_merge)
    # мутант 2: `--check` пишет таблицу (№ 123)
    real_compute = E.compute

    def writing_compute(i, comp=None):
        (rep / "S_B10_DEC.csv").write_text((rep / "S_B10_DEC.csv").read_text(encoding="utf-8") + "x\n", encoding="utf-8")
        return real_compute(i, comp)
    mp.setattr(E, "compute", writing_compute)
    assert any("изменил" in b or "≠" in b for b in E.check(rep, ckpt))


def test_write_refused_without_null_and_merge_refuses_unsorted_checkpoint(world, tmp_path):
    inp, rep, ckpt, mp = world
    real_null = E.NULL
    mp.setattr(E, "NULL", tmp_path / "нет_такого.csv")
    with pytest.raises(SystemExit):                                                      # без S_B10_NULL.csv ключ не пишется
        E.write(rep, ckpt)
    assert E.KEY not in json.loads(ckpt.read_text(encoding="utf-8")) and not any((rep / n).exists() for n in E.OUTS)
    mp.setattr(E, "NULL", real_null)
    bad = tmp_path / "C.json"
    bad.write_text(json.dumps({"b": 1, "a": 2}), encoding="utf-8")                       # не indent 1 / sorted: слияние сломало бы чужие ключи
    t = E.compute(inp, None)
    with pytest.raises(SystemExit):
        E.merge_checkpoint(bad, t, E.texts(t, inp["tp"]), inp)


def test_check_detects_table_changed_after_key_and_stale_hash(world):
    inp, rep, ckpt, mp = world
    E.write(rep, ckpt)
    assert E.check(rep, ckpt) == []
    f = rep / "S_B10_STATS.csv"
    txt = f.read_text(encoding="utf-8")
    f.write_text(txt + "extra\n", encoding="utf-8")                                      # строка в таблице добавлена после записи ключа
    assert "таблицы ≠ пересчёту" in E.check(rep, ckpt)
    f.write_text(txt, encoding="utf-8")
    assert E.check(rep, ckpt) == []
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    cp[E.KEY]["outputs"]["S_B10_DEC.csv"] = "0" * 64                                      # хэш в ключе подменён
    ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    assert any("хэш таблицы" in b for b in E.check(rep, ckpt))


def test_amend_changes_only_dec_and_keeps_other_tables(world, tmp_path):
    inp, rep, ckpt, mp = world
    E.write(rep, ckpt)
    before = {n: (rep / n).read_bytes() for n in E.OUTS}
    (rep / "S_B10_COMP.csv").write_text("# x\nkind,item,text\nverdict,COMP,\"%s\"\n" % "π и C компенсируют друг друга", encoding="utf-8")
    mp.setattr(E, "COMP", rep / "S_B10_COMP.csv")
    assert E.amend("тест", rep=rep, ckpt=ckpt) == ["S_B10_DEC.csv"]
    after = {n: (rep / n).read_bytes() for n in E.OUTS}
    assert [n for n in E.OUTS if before[n] != after[n]] == ["S_B10_DEC.csv"]
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    assert cp[E.KEY]["amended"]["tables"] == ["S_B10_DEC.csv"] and cp[E.KEY]["outputs"]["S_B10_DEC.csv"] == sha(after["S_B10_DEC.csv"])
    assert E.check(rep, ckpt) == []
