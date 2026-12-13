"""Р3-M7T: заморозка закрытых моделей (`m7z.frz`) и манифесты GJR / NN R3 — тесты не-автора.

Синтетика на tmp-дереве (`frz.ROOT` подменён), мутанты — копии `frz.py` (`gl3v_m7t_helpers.mutant`). Красное — только ряды; код, входы — предупреждение (толкование (14)).
Манифесты на реальных файлах: замыкание отчёта целиком в манифесте, sha файлов совпадают с текущими, ряды совпадают.
"""
from __future__ import annotations

import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)

import json
from pathlib import Path

import pytest

import gl3v_m7t_helpers as H
from models_v2.gl3v.m7z import frz, gjr3_report, gjr_close_run as R, nn3_report

DOC = H.ROOT / "docs/otchety/gl3v/M7"


def _world(tmp_path, mod):
    """tmp-корень с файлом кода и рядом; документ заморозки собран вручную (git не нужен: блобы коммита подменены)."""
    code, ser = tmp_path / "code.py", tmp_path / "s.bin"
    code.write_text("x = 1\n")
    ser.write_bytes(b"abc")
    mod.ROOT = tmp_path
    mod.blob_sha = lambda commit, rel: committed[rel]
    committed = {"code.py": mod.sha_of(code)}                                   # блоб коммита не меняется от правок рабочей копии
    fz = {"commit": "c" * 40, "code": {"code.py": mod.sha_of(code)}, "code_in_commit": {"code.py": mod.sha_of(code)},
          "series": {"s.bin": mod.sha_of(ser)}, "inputs": {"in.bin": "aa"}}
    return fz, code, ser


def _all_cases(mod, tmp_path):
    fz, code, ser = _world(tmp_path, mod)
    now = {"s.bin": mod.sha_of(ser)}
    assert mod.verify(fz, now, {"in.bin": "aa"}) == ([], [])
    ser.write_bytes(b"abd")                                                    # подмена ряда
    red, _ = mod.verify(fz, {"s.bin": mod.sha_of(ser)}, {"in.bin": "aa"})
    assert len(red) == 1 and "s.bin" in red[0], "подмена ряда — красное"
    red, _ = mod.verify(fz, {}, {"in.bin": "aa"})
    assert len(red) == 1, "ряд исчез — красное"
    ser.write_bytes(b"abc")
    red, _ = mod.verify(fz, {"s.bin": mod.sha_of(ser), "new.bin": "zz"}, {"in.bin": "aa"})
    assert len(red) == 1 and "new.bin" in red[0], "новый ряд вне заморозки — красное"
    code.write_text("x = 2\n")                                                 # правка файла замыкания
    red, warn = mod.verify(fz, {"s.bin": mod.sha_of(ser)}, {"in.bin": "aa"})
    assert red == [] and any("code.py" in w for w in warn), "правка кода — предупреждение, не красное"
    code.write_text("x = 1\n")
    red, warn = mod.verify(fz, {"s.bin": mod.sha_of(ser)}, {"in.bin": "changed"})
    assert red == [] and any("in.bin" in w for w in warn), "вход изменён — предупреждение"
    code.unlink()
    red, warn = mod.verify(fz, {"s.bin": mod.sha_of(ser)}, {"in.bin": "aa"})
    assert red == [] and warn, "файл кода удалён — предупреждение"
    assert mod.report([], ["w"], "ok") == 0 and mod.report(["r"], [], "ok") == 1


def test_verify_known_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(frz, "ROOT", frz.ROOT)
    saved = (frz.ROOT, frz.blob_sha)
    try:
        _all_cases(frz, tmp_path)
    finally:
        frz.ROOT, frz.blob_sha = saved


@pytest.mark.parametrize("old,new", [
    ("red += [f\"ряд {k}: sha не совпал или файла нет\" for k, v in fz[\"series\"].items() if series_now.get(k) != v]",
     "red += [f\"ряд {k}: sha не совпал или файла нет\" for k, v in fz[\"series\"].items() if series_now.get(k, v) != v]"),
    ("red += [f\"новый ряд {k} вне заморозки\" for k in series_now if k not in fz[\"series\"]]", "pass"),
    ("        warn.append(\"код изменён после заморозки: файлы \" + \", \".join(changed))", "        red.append(\"код изменён после заморозки: файлы \" + \", \".join(changed))"),
    ("        if diff:\n            warn.append(\"входные ряды", "        if False:\n            warn.append(\"входные ряды"),
    ("    return 1 if red else 0", "    return 1 if (red or warn) else 0"),
])
def test_verify_mutants_caught(tmp_path, old, new):
    mod = H.mutant("frz", old, new)
    with pytest.raises(AssertionError):
        _all_cases(mod, tmp_path)


def _write_case(mod, tmp_path):
    p = tmp_path / "F.json"
    mod.write(p, {"a": 1})
    with pytest.raises(SystemExit):
        mod.write(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 1}, "заморозка не перезаписывается"


def test_write_refuses_overwrite(tmp_path):
    _write_case(frz, tmp_path)


def test_write_overwrite_mutant_caught(tmp_path):
    with pytest.raises(BaseException):
        _write_case(H.mutant("frz", "    if Path(path).exists():\n        raise SystemExit", "    if False:\n        raise SystemExit"), tmp_path)


# ---------- реальные манифесты ----------
MANIFESTS = {"GJR_FREEZE_R3.json": (gjr3_report, "series_now"), "NN_FREEZE_R3.json": (nn3_report, "series_now")}


@pytest.mark.parametrize("name", sorted(MANIFESTS))
def test_real_manifest_series_and_code(name):
    mod = MANIFESTS[name][0]
    fz = json.loads((DOC / name).read_text(encoding="utf-8"))
    red, warn = frz.verify(fz, mod.series_now(), mod.inputs_now())
    assert red == [], red
    # предупреждения (код/входы изменены после заморозки) допустимы по (14): красное — только подмена ряда


@pytest.mark.parametrize("name", sorted(MANIFESTS))
def test_real_manifest_substituted_series_is_red(name):
    mod = MANIFESTS[name][0]
    fz = json.loads((DOC / name).read_text(encoding="utf-8"))
    now = dict(mod.series_now())
    k = sorted(now)[0]
    now[k] = "0" * 64                                  # подменённый ряд
    red, _ = frz.verify(fz, now, mod.inputs_now())
    assert len(red) == 1 and k in red[0]
    del now[k]                                         # ряд исчез
    red, _ = frz.verify(fz, now, mod.inputs_now())
    assert red


def test_real_manifest_closure_complete_gjr3():
    fz = json.loads((DOC / "GJR_FREEZE_R3.json").read_text(encoding="utf-8"))
    want = {frz.rel(f) for f in R.closure([Path(gjr3_report.__file__)])}
    assert want <= set(fz["code"]), sorted(want - set(fz["code"]))


def test_real_manifest_closure_complete_nn3():
    from models_v2.gl3v.m7z import nn3_train as TR
    fz = json.loads((DOC / "NN_FREEZE_R3.json").read_text(encoding="utf-8"))
    want = {frz.rel(f) for f in R.closure([TR.HERE.parent / "nn3_report.py", TR.HERE.parent / "nn3_repro.py"])}
    assert want <= set(fz["code"]), sorted(want - set(fz["code"]))
