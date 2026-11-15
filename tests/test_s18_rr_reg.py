"""RR-REG-T, тестировщик: регистратор `models_v2/s18/rr_reg.py` (S_RR_SPEC разд. 7; GATES_RR RT.G1).
Только копии CHECKPOINT / ALL_TRIALS / склада / спецификации во временном каталоге (боевые читаются как источник копий и не меняются: sha до и после — фикстура модуля).
Ожидания выписаны независимо от кода автора (hashlib, чтение файлов). Модуль под тестом — боевой, при `RR_MUT_DIR` — копия `rr_reg.py` оттуда (`test_s18_rr_reg_mut.py`)."""
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOW = "15.11.2026 23:00:00"
EXPECT_IDS = ("S-RRK", "S-RRKl", "S-RRKp", "S-RRD")
RULE = "726aed54a0bbe8fdd5d1fdebed26968105f450acf5cd0a35710bdf75474fcb7b"
NOTE = "предложено после AC (Ж-273); роль испытана вне гибрида (Д17 F)"


def _module():
    d = os.environ.get("RR_MUT_DIR")
    if not d:
        from models_v2.s18 import rr_reg
        return rr_reg
    spec = importlib.util.spec_from_file_location("rr_reg_under_test", Path(d) / "rr_reg.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RG = _module()
BATTLE = (RG.CKPT, RG.TRIALS)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def battle_files_untouched():
    before = {str(p): _sha(p) for p in BATTLE}
    ls = sorted(p.name for p in RG.RR_DIR.iterdir())
    yield
    assert {str(p): _sha(p) for p in BATTLE} == before, "боевые CHECKPOINT/ALL_TRIALS изменены тестами"
    assert sorted(p.name for p in RG.RR_DIR.iterdir()) == ls, "боевой каталог RR изменён тестами"


@pytest.fixture
def w(tmp_path):
    d = tmp_path / "w"
    (d / "RR").mkdir(parents=True)
    # реестр и CHECKPOINT без возможных боевых строк/ключа S-RR (тест не зависит от того, зарегистрирован ли S-RR боевым путём)
    lines = RG.TRIALS.read_bytes().decode("utf-8").split("\n")
    keep = [ln for ln in lines if not any(ln.startswith(i + ",") for i in EXPECT_IDS)]
    (d / "ALL_TRIALS.csv").write_bytes("\n".join(keep).encode("utf-8"))
    cp = json.loads(RG.CKPT.read_text(encoding="utf-8"))
    cp = {a: b for a, b in cp.items() if not a.startswith("S.RR.")}      # ключ регистрации и ключи следующих шагов S-RR (eval и т. д.)
    (d / "CHECKPOINT.json").write_text(RG._dump(cp), encoding="utf-8")
    for src, n in ((RG.SPEC, "spec.md"), (RG.AUDIT, "audit.md"), (RG.RD.PATH, "rr_days.parquet")):
        shutil.copy(src, d / n)
    os.utime(d / "rr_days.parquet", (1.7e9, 1.7e9))      # 2023-11: заведомо раньше NOW
    return dict(trials=d / "ALL_TRIALS.csv", ckpt=d / "CHECKPOINT.json", rr_dir=d / "RR", spec=d / "spec.md", audit=d / "audit.md", days=d / "rr_days.parquet")


def _reg(w, now=NOW):
    return RG.register(now, **w)


def _ck(w) -> dict:
    return json.loads(w["ckpt"].read_text(encoding="utf-8"))


def _put_ck(w, cp) -> None:
    w["ckpt"].write_text(RG._dump(cp), encoding="utf-8")


def _snap(w) -> dict:
    out = {k: (_sha(p) if k != "rr_dir" else sorted(q.name for q in Path(p).iterdir())) for k, p in w.items() if Path(p).exists()}
    return {**out, "days_mtime": w["days"].stat().st_mtime if w["days"].exists() else None}


def _check(w) -> list:
    return RG.check(**w)


def _tail(w, before: bytes) -> bytes:
    return w["trials"].read_bytes()[len(before):]


def test_contract_constants():
    assert RG.IDS == EXPECT_IDS and RG.ADD == 4 and RG.ADD_WIDE == 8 and RG.KEY == "S.RR.registered"
    assert RG.NOTE == NOTE and RG.RD.RULE_SHA == RULE
    assert RG.OUTS == ("rrk.parquet", "rrkl.parquet", "rrkp.parquet", "rrd.parquet")
    assert [r[0] for r in RG.ROWS] == list(EXPECT_IDS) and all(len(r) == 5 for r in RG.ROWS)
    st = {r[0]: r[4] for r in RG.ROWS}
    assert st["S-RRK"] == "кандидат на проверку; " + NOTE and st["S-RRD"] == "сравнительный вариант (Ж-273)"
    assert st["S-RRKl"] == st["S-RRKp"] == "контроль (не кандидат)"


def test_base_n_known_answer_and_own_key_ignored():
    cp = {"S.A.registered": {"n": 100, "n_wide": 200}, "S.B.registered": {"n": 110, "n_wide": 150},
          "S.C.registered": {"n": 7}, "X.registered": {"n": 5000, "n_wide": 9000}, "S.D.eval": {"n": 6000, "n_wide": 6000},
          "S.E.registered": "text", RG.KEY: {"n": 99999, "n_wide": 99999}}
    assert RG.base_n(cp) == (110, 200)          # максимум по полям, чужой/неполный/свой ключ не входят
    with pytest.raises(SystemExit):
        RG.base_n({"S.RR.registered": {"n": 1, "n_wide": 1}})


def _synth_cp(w) -> dict:
    cp = {"Z.other": {"keep": [1, 2]}, "S.A.registered": {"n": 100, "n_wide": 200}, "S.B.registered": {"n": 110, "n_wide": 150}}
    _put_ck(w, cp)
    return cp


def test_register_known_answer_synthetic_checkpoint(w):
    cp0 = _synth_cp(w)
    old = w["trials"].read_bytes()
    assert len(w["trials"].read_text(encoding="utf-8").splitlines()) != 110         # N ≠ число строк реестра (№ 103)
    assert _reg(w) == 4
    k = _ck(w)[RG.KEY]
    assert (k["n_base"], k["n_wide_base"], k["n"], k["n_wide"], k["rows"]) == (110, 200, 114, 208, 4)
    assert k["note"] == NOTE and k["registered_at"] == NOW and k["rule_sha256"] == RULE
    assert (k["spec_sha256"], k["audit_sha256"], k["days_sha256"]) == (_sha(w["spec"]), _sha(w["audit"]), _sha(w["days"]))
    assert k["prior_bytes"] == len(old) and k["prior_sha256"] == hashlib.sha256(old).hexdigest()
    assert isinstance(k["archive_sha256"], dict) and k["archive_sha256"] == RG.archive_sha()
    cp = _ck(w)
    assert {a: b for a, b in cp.items() if a != RG.KEY} == cp0, "прежние ключи CHECKPOINT потеряны или изменены"
    assert w["ckpt"].read_text(encoding="utf-8") == json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)
    assert not list(w["ckpt"].parent.glob("*.tmp"))
    new = w["trials"].read_bytes()
    assert new.startswith(old), "реестр не только дописывается"
    add = new[len(old):].decode("utf-8").split("\n")
    assert add[-1] == "" and len(add) == 5
    import csv
    rows = list(csv.reader(add[:-1]))
    assert [r[0] for r in rows] == list(EXPECT_IDS) and {r[5] for r in rows} == {NOW} and all(len(r) == 6 for r in rows)
    assert [r[4] for r in rows] == [r[4] for r in RG.ROWS]
    assert _check(w) == []


def test_register_real_copy_n_is_base_plus_four(w):
    cp = _ck(w)
    ns = [v["n"] for a, v in cp.items() if a.startswith("S.") and a.endswith(".registered") and "n" in v and "n_wide" in v]
    ws = [v["n_wide"] for a, v in cp.items() if a.startswith("S.") and a.endswith(".registered") and "n" in v and "n_wide" in v]
    _reg(w)
    k = _ck(w)[RG.KEY]
    assert (k["n_base"], k["n_wide_base"], k["n"], k["n_wide"]) == (max(ns), max(ws), max(ns) + 4, max(ws) + 8)
    assert _check(w) == []


def test_register_appends_missing_final_newline(w):
    old = w["trials"].read_bytes().rstrip(b"\n")
    w["trials"].write_bytes(old)
    _reg(w)
    new = w["trials"].read_bytes()
    assert new.startswith(old + b"\n" + b"S-RRK,") and new.endswith(b"\n") and _check(w) == []


def _outs(w):
    (w["rr_dir"] / "rrkl.parquet").write_bytes(b"x")


def _id(w):
    with w["trials"].open("a", encoding="utf-8", newline="") as f:
        f.write('S-RRKp,x,x,x,x,01.01.2026 00:00:00\n')


def _key(w):
    cp = _ck(w)
    cp[RG.KEY] = {"n": 1}
    _put_ck(w, cp)


def _fmt(w):
    w["ckpt"].write_text(json.dumps(_ck(w), indent=2), encoding="utf-8")


def _nodays(w):
    w["days"] = w["days"].parent / "нет.parquet"


def _oldver(w):
    t = pq.read_table(w["days"])
    p = w["days"].parent / "old.parquet"
    pq.write_table(t.replace_schema_metadata({**(t.schema.metadata or {}), b"v": b"rr-0"}), p)
    w["days"] = p


@pytest.mark.parametrize("name,mut,msg", [
    ("outs", _outs, "реестр позже прогона"), ("id", _id, "уже зарегистрированы"), ("key", _key, "уже есть в CHECKPOINT"),
    ("fmt", _fmt, "формат"), ("nodays", _nodays, "нет "), ("version", _oldver, "версия")])
def test_refusals_before_any_write(w, name, mut, msg):
    mut(w)
    before = _snap(w)
    with pytest.raises(SystemExit, match=msg):
        _reg(w)
    assert _snap(w) == before, "отказ ПОСЛЕ записи (М8, № 174): %s" % name


def test_repeat_registration_refused_and_nothing_changes(w):
    _reg(w)
    before = _snap(w)
    with pytest.raises(SystemExit, match="уже зарегистрированы"):
        _reg(w)
    assert _snap(w) == before


def test_check_before_registration_reports_missing(w):
    bad = " | ".join(_check(w))
    assert "строк S-RR* в реестре 0 из 4" in bad and "n_base" in bad


def test_check_is_read_only(w):
    _reg(w)
    (w["rr_dir"] / "rrk.parquet").write_bytes(b"x")
    os.utime(w["rr_dir"] / "rrk.parquet", (1.8e9, 1.8e9))
    before = _snap(w)
    _check(w)
    assert _snap(w) == before


def _tail_edit(w, fn):
    k = _ck(w)[RG.KEY]
    raw = w["trials"].read_bytes()
    head, tail = raw[: k["prior_bytes"]], raw[k["prior_bytes"]:]
    w["trials"].write_bytes(head + fn(tail.decode("utf-8")).encode("utf-8"))


def _t_prior(w):
    t = w["trials"].read_bytes().decode("utf-8").split("\n")
    t[2] += "x"
    w["trials"].write_bytes("\n".join(t).encode("utf-8"))


def _t_status(w):
    _tail_edit(w, lambda s: s.replace("контроль (не кандидат)", "кандидат", 1))


def _t_n(w):
    cp = _ck(w)
    cp[RG.KEY]["n"] += 1
    _put_ck(w, cp)


def _t_nwide(w):
    cp = _ck(w)
    cp[RG.KEY]["n_wide"] = cp[RG.KEY]["n_wide_base"] + 4
    _put_ck(w, cp)


def _t_two_stamps(w):
    _tail_edit(w, lambda s: s.replace(NOW, "15.11.2026 23:00:01", 1))


def _t_missing_row(w):
    _tail_edit(w, lambda s: "".join(s.splitlines(True)[:-1]))


def _t_dup_row(w):
    _tail_edit(w, lambda s: s + s.splitlines(True)[0])


def _t_spec(w):
    w["spec"].write_text(w["spec"].read_text(encoding="utf-8") + "\n.", encoding="utf-8")


def _t_audit_sha(w):
    cp = _ck(w)
    cp[RG.KEY]["audit_sha256"] = "0" * 64
    _put_ck(w, cp)


def _t_archive(w):
    cp = _ck(w)
    cp[RG.KEY]["archive_sha256"] = {"R/rck.parquet": "0" * 64}
    _put_ck(w, cp)


def _t_days(w):
    w["days"].write_bytes(w["days"].read_bytes() + b"x")
    os.utime(w["days"], (1.7e9, 1.7e9))


def _t_rows(w):
    cp = _ck(w)
    cp[RG.KEY]["rows"] = 3
    _put_ck(w, cp)


def _t_note(w):
    cp = _ck(w)
    cp[RG.KEY]["note"] = "x"
    _put_ck(w, cp)


@pytest.mark.parametrize("name,mut,msg", [
    ("prior", _t_prior, "прежняя часть реестра изменена"), ("status", _t_status, "статус строк"), ("n", _t_n, "n = n_base + 4"),
    ("n_wide", _t_nwide, "n_wide = n_wide_base + 8"), ("stamps", _t_two_stamps, "registered_at не одна"), ("missing", _t_missing_row, "строк S-RR* в реестре 3 из 4"),
    ("dup", _t_dup_row, "строк S-RR* в реестре 5 из 4"), ("spec", _t_spec, "spec_sha256"), ("audit", _t_audit_sha, "audit_sha256"),
    ("archive", _t_archive, "archive_sha256"), ("days", _t_days, "days_sha256"), ("rows", _t_rows, "rows = 4"), ("note", _t_note, "note")])
def test_check_catches_tampering(w, name, mut, msg):
    _reg(w)
    assert _check(w) == []
    mut(w)
    bad = " | ".join(_check(w))
    assert msg in bad, "%s: %s" % (name, bad)


def test_check_is_by_id_not_by_position_extra_row_after(w):
    _reg(w)
    with w["trials"].open("a", encoding="utf-8", newline="") as f:
        f.write('S-ZZ,x,x,x,"контроль (не кандидат)",16.11.2026 00:00:00\n')
    assert _check(w) == []                      # №164: позиция не важна, чужие строки после — не мешают


def test_check_is_by_id_not_by_position_reordered(w):
    _reg(w)
    k = _ck(w)[RG.KEY]
    raw = w["trials"].read_bytes()
    tail = raw[k["prior_bytes"]:].decode("utf-8").splitlines(True)
    w["trials"].write_bytes(raw[: k["prior_bytes"]] + "".join(reversed(tail)).encode("utf-8"))
    assert _check(w) == []


def test_check_ignores_later_stage_key(w):
    _reg(w)
    cp = _ck(w)
    cp["S.ZZ.registered"] = {"n": 99999, "n_wide": 99999, "rows": 1}
    _put_ck(w, cp)
    assert _check(w) == []


def test_check_time_order_outputs_days_eval(w):
    _reg(w)
    p = w["rr_dir"] / "rrk.parquet"
    p.write_bytes(b"x")
    os.utime(p, (1.8e9, 1.8e9))                  # 2027: позже NOW — честный порядок
    assert _check(w) == []
    os.utime(p, (1.78e9, 1.78e9))                # 2026-06: раньше registered_at
    assert any("не раньше mtime самого раннего" in b for b in _check(w))
    os.utime(p, (1.8e9, 1.8e9))
    os.utime(w["days"], (1.8e9, 1.8e9))
    assert any("раньше mtime склада" in b for b in _check(w))
    os.utime(w["days"], (1.7e9, 1.7e9))
    cp = _ck(w)
    cp["S.RR.eval"] = {"written_at": "01.01.2026 00:00:00"}
    _put_ck(w, cp)
    assert any("S.RR.eval" in b for b in _check(w))
    cp["S.RR.eval"] = {"written_at": "16.11.2026 00:00:00"}
    _put_ck(w, cp)
    assert _check(w) == []


def test_require(w):
    _reg(w)
    RG.require("S-RRK", w["trials"])
    with pytest.raises(SystemExit, match="нет в реестре"):
        RG.require("S-RR-нет", w["trials"])


@pytest.mark.skipif(bool(os.environ.get("RR_MUT_DIR")), reason="сухой прогон автора работает на боевом модуле")
def test_dry_run_passes_and_battle_untouched(capsys, monkeypatch, tmp_path, w):
    # сухой прогон берёт «боевые» пути из rr_reg.TRIALS/CKPT: подменяем их копиями без строк S-RR и ключа (не зависит от боевой регистрации, № 178)
    from models_v2.s18 import rr_reg_dry
    monkeypatch.setattr(RG, "TRIALS", w["trials"])
    monkeypatch.setattr(RG, "CKPT", w["ckpt"])
    h0 = {str(p): _sha(p) for p in (*BATTLE, w["trials"], w["ckpt"])}
    assert rr_reg_dry.main() == 0
    assert "FAIL" not in capsys.readouterr().out
    assert {str(p): _sha(p) for p in (*BATTLE, w["trials"], w["ckpt"])} == h0
