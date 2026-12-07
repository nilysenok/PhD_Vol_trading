"""st30 (К9-Л3): любой отказ — ДО записи попыток и просмотров (уроки X-020 и X-023): неготовая ячейка, неопределённая форма, неконечный прогноз, нет файла целей, цели не равны TSELI.csv,
неизвестная ступень, ряд K14 не тот, нет строки решения, таблица шире 60 знаков. Мутанты «запись попыток до проверки» и «пробная сборка отключена» пойманы."""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_st30_helpers as H

from models_v2.gl3v.xgbtik import st30_kandidaty as K, st30_reestr as RE, st30_report as O, st30_run as RUN

DA = "да, 07.12.2026, тест"
ERR = (K.Refusal, RE.Unknown, ValueError, KeyError, FileNotFoundError)


def world(tmp_path, monkeypatch, pkg=None):
    ctx, p = H.write_world(tmp_path, pkg=pkg)
    monkeypatch.setattr(RE, "PACKAGES", {p.name: p})
    return ctx


def refused_before_write(ctx, da=DA):
    before = H.snapshot(ctx)
    with pytest.raises(ERR):
        RUN.otkryt(ctx, 8, da, log=lambda *_: None)
    assert H.snapshot(ctx) == before, "попытки или просмотры записаны до отказа"
    assert not (ctx.krug_dir(8) / "OTCHET_KRUG_8.md").exists()


def test_unready_cell(tmp_path, monkeypatch):
    refused_before_write(world(tmp_path, monkeypatch, H.make_package(unready={("T12_25kv100", 22)})))


def test_form_not_defined(tmp_path, monkeypatch):
    refused_before_write(world(tmp_path, monkeypatch, H.make_package(frames_fn=lambda s, r: {"exp": H.frames(s, r)["exp"]})))


def test_nonfinite_forecast(tmp_path, monkeypatch):
    def bad(stage, rows):
        fr = H.frames(stage, rows)
        fr["T2c30"]["f"] = np.nan
        return fr
    refused_before_write(world(tmp_path, monkeypatch, H.make_package(frames_fn=bad)))


def test_rows_not_read(tmp_path, monkeypatch):
    pkg = H.make_package()
    pkg.rows = lambda s, h, w: None
    refused_before_write(world(tmp_path, monkeypatch, pkg))


def test_missing_goals_file_and_tseli_mismatch(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    celi = ctx.krug_dir(8) / "CELI_K8.csv"
    text = celi.read_text(encoding="utf-8")
    celi.unlink()
    refused_before_write(ctx)
    celi.write_text(text.replace("full,5,0.93", "full,5,0.94"), encoding="utf-8")  # шесть целей файла ≠ TSELI.csv
    refused_before_write(ctx)


def test_unknown_stage_and_wrong_k14(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    kand = ctx.krug_dir(8) / "KANDIDATY.csv"
    text = kand.read_text(encoding="utf-8")
    kand.write_text(text.replace("T25ku25", "T25xx99"), encoding="utf-8")
    refused_before_write(ctx)
    kand.write_text(text, encoding="utf-8")
    celi = ctx.krug_dir(8) / "CELI_K8.csv"
    c = celi.read_text(encoding="utf-8").splitlines()
    celi.write_text("\n".join(x.replace("harj_k14_full,5,", "harj_k14_full,5,9") if x.startswith("harj_k14_full,5,") else x for x in c) + "\n", encoding="utf-8")
    refused_before_write(ctx)


def test_no_decision_line_and_table_too_wide(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    refused_before_write(ctx, da="да")
    monkeypatch.setattr(O, "WIDTH", 20)
    refused_before_write(ctx)


def test_mutant_attempts_written_before_checks(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch, H.make_package(unready={("T12_25kv100", 22)}))
    orig = RUN.preflight

    def late_check(ctx_, krug, with_full):
        RUN.register_attempts(ctx_, [("T12_25k12", "exp")], krug, DA)  # мутант: запись раньше проверки
        return orig(ctx_, krug, with_full)
    monkeypatch.setattr(RUN, "preflight", late_check)
    with pytest.raises(AssertionError, match="записаны до отказа"):
        refused_before_write(ctx)


def test_mutant_dry_build_disabled(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    monkeypatch.setattr(O, "WIDTH", 20)
    monkeypatch.setattr(RUN, "dry_files", lambda *a, **k: None)  # мутант: пробной сборки нет — отказ наступает после записи попыток
    with pytest.raises(AssertionError, match="записаны до отказа"):
        refused_before_write(ctx)


def test_suho_refuses_without_writes(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch, H.make_package(unready={("T25k_0", 1)}))
    before, out = H.snapshot(ctx), []
    assert RUN.suho(ctx, 8, log=out.append) == 2 and "T25k_0 h1" in out[0]
    assert H.snapshot(ctx) == before
