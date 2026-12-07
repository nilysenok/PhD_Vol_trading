"""st30 (К9-Л3): точка расширения — пакет ступеней по реестру (формы, готовность, горизонты), а не `ocenka.FORMS` напрямую. Синтетический пакет круга 9 с формой `G0` проходит `--suho` и `--otkryt`;
пакет `st29_stages.API30` подключается `load_all`, когда модуль есть; ступень вне пакетов — `Unknown`; файл кандидатов круга 9 без правила круга — отказ."""
from __future__ import annotations

import sys
import types
from importlib.machinery import ModuleSpec

import pytest
import test_gl3v_xgbtik_st30_helpers as H

from models_v2.gl3v.xgbtik import st30_kandidaty as K, st30_pravilo as R, st30_reestr as RE, st30_run as RUN

DA = "да, 07.12.2026, тест"


def cands9() -> list:
    out = []
    for h in (1, 5, 22):
        out += [(h, "T12_26kqv100", "vybor", "k·q", "v100"), (h, "T26k_0", "spravka", "k·q", "0")]
        if h == 1:
            out.append((h, "T12_26kq12", "vybor", "k·q", "12"))
    return [dict(zip(K.HEAD, [str(v) for v in r])) for r in out]


def g0_frames(stage, rows):
    return {"G0": H.frames(stage, rows)["exp"]}  # форма q — «как есть»


def pkg9(**kw):
    return H.make_package(cands=cands9(), forms=("G0",), frames_fn=g0_frames, name="st29", **kw)


def test_package_registry_gives_forms_hs_and_unknown(monkeypatch):
    p = pkg9()
    monkeypatch.setattr(RE, "PACKAGES", {"st29": p})
    assert RE.package_of("T12_26kqv100").forms("T12_26kqv100", 5) == ("G0",) and RE.hs_of("T12_26kq12") == (1,)
    with pytest.raises(RE.Unknown):
        RE.package_of("T12_25k12")


def test_load_all_connects_st29_api30(monkeypatch):
    p = pkg9()
    api = {k: getattr(p, k) for k in ("stages", "ready", "forms", "frames", "rows", "harj")}
    mod = types.ModuleType(f"{RE.__package__}.st29_stages")
    mod.API30, mod.__spec__ = api, ModuleSpec(mod.__name__, None)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(RE, "PACKAGES", {"st27": H.make_package()})  # круг 8 уже подключён: тяжёлый пакет st27 не строится
    RE.load_all()
    assert set(RE.PACKAGES) == {"st27", "st29"} and RE.package_of("T26k_0").forms("T26k_0", 1) == ("G0",)


def test_round9_suho_and_open_with_g0_form(tmp_path, monkeypatch):
    ctx, p = H.write_world(tmp_path, pkg=pkg9(), krug=9, cands=cands9())
    monkeypatch.setattr(RE, "PACKAGES", {"st29": p})
    out = []
    assert RUN.suho(ctx, 9, log=out.append) == 0 and "ошибок нет" in out[-1]
    before = H.snapshot(ctx)
    assert RUN.suho(ctx, 9, log=out.append) == 0 and H.snapshot(ctx) == before  # --suho ничего не пишет
    assert RUN.otkryt(ctx, 9, DA, log=lambda *_: None) == 0
    pairs = [l.split(";")[2:4] for l in ctx.popytki.read_text(encoding="utf-8").splitlines()[3:]]
    assert sorted(pairs) == sorted([["T12_26kq12", "G0"], ["T12_26kqv100", "G0"], ["T26k_0", "G0"]])  # только форма G0, по одной попытке на ступень
    assert {r["stupen"] for r in K.read_candidates(ctx.krug_dir(9) / "KANDIDATY.csv")} == {"T12_26kqv100", "T26k_0", "T12_26kq12"}
    assert (ctx.krug_dir(9) / "OTCHET_KRUG_9.md").exists() and (ctx.krug_dir(9) / "VYBOR_K9.csv").exists()


def test_circle_without_rule_refused_before_write(tmp_path, monkeypatch):
    ctx, p = H.write_world(tmp_path, pkg=pkg9(), krug=7, cands=cands9())
    monkeypatch.setattr(RE, "PACKAGES", {"st29": p})
    before = H.snapshot(ctx)
    with pytest.raises(K.Refusal, match="нет правила"):
        RUN.otkryt(ctx, 7, DA, log=lambda *_: None)
    assert H.snapshot(ctx) == before and 7 not in R.RULES
