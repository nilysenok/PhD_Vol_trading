"""HARJ H5, оркестрация на поддельной лестнице с заданными М17 (реальных данных и боевого реестра нет): порядок карточки (регистрация → dev и допуск → обход снизу вверх → запись ВЫБОРА → full остальных справочно),
выбор = первая снизу прошедшая ворота (не минимум full, не ворота по dev), числа выходов равны пересчёту из рядов, `--check` ничего не пишет; мутанты (Т2, Т3, Т10) — тесты падают на подложенной ошибке."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import s_harj_h5_helpers as H
from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_h5 import crit, ladder as LD, metrics, out as O, reg, run as RUN, spec as S

# (dev, full) по ступеням; цель 0,740: проходят 2, 3, 4, 5, 6; первая снизу — «2»; минимум full — «5»; по dev проходят все (1а — лучшая по dev)
Q = {"1a": (0.30, 0.90), "1b": (0.35, 0.80), "1v": (0.40, 0.76), "2": (0.38, 0.70), "3": (0.37, 0.68), "4": (0.36, 0.66), "5": (0.33, 0.60), "6": (0.34, 0.63)}
PIT_OK = {1: [], 2: []}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "data")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(S, "sha_all", lambda: {"code": S.code_sha(), "card": S.card_sha(), "inputs": "0" * 64})
    monkeypatch.setattr(RUN, "pit_all", lambda lad: PIT_OK)
    monkeypatch.setattr(LD, "exact_frame", lambda w: H.const_frame(Q["6"][w == "full"], w))
    monkeypatch.setattr(O, "ref_frames", lambda: {k: H.const_frame(q, "full") for k, q in (("FINAL", 0.762), ("Cjfe", 0.759), ("E1raw", 0.758), ("S1", 0.632))})
    S.DOCS.mkdir(parents=True), S.OUT.mkdir(parents=True)
    return tmp_path


def pre(lad):
    return {"К1 синтетика": "ok: подложено тестом"}


def post():
    return {"К6 синтетика": "ok: подложено тестом"}


def go(q=Q):
    reg.register()
    lad = H.FakeLadder(q, S.DOCS / "VYBOR.md")
    return RUN.run_with(lad, pre, post), lad


def snapshot(*roots):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for r in roots for p in sorted(Path(r).rglob("*")) if p.is_file()}


def test_honest_run_selects_first_from_below_and_full_above_is_after_vybor(env):
    sel, lad = go()
    assert sel == "2"
    flags = dict(lad.opened)
    assert [n for n, _ in lad.opened] == ["1a", "1b", "1v", "2", "3", "4", "5", "6"]
    assert [n for n in flags if not flags[n]] == ["1a", "1b", "1v", "2"]  # full до записи VYBOR — только ступени 1а…выбранная
    assert all(flags[n] for n in ("3", "4", "5", "6"))
    v = RUN.read_vybor()
    assert v["n"] == "2" and abs(float(v["q"]) - 0.70) < 1e-9
    assert RUN.check() == []


def test_run_numbers_equal_recompute_from_series_and_registry_has_results(env):
    go()
    st = O.read_csv_text((S.DOCS / "STUPENI.csv").read_text(encoding="utf-8"))
    for _, r in st.iterrows():
        dev, full = Q[r["№"]]
        assert abs(r["М17_dev"] - dev) < 1e-6 and abs(r["М17_full"] - full) < 1e-6
        assert abs(r["запас_к_цели_%"] - 100 * (0.74 - full) / 0.74) < 1e-4
    assert list(st["выбрана"]) == ["нет", "нет", "нет", "да", "нет", "нет", "нет", "нет"]
    assert st.loc[st["№"] == "2", "роль_full"].iloc[0] == "ворота: прошла (ВЫБОР)" and st.loc[st["№"] == "4", "роль_full"].iloc[0].startswith("справочно")
    rows = reestr.read(S.REGISTRY)
    assert sum(r["kind"] == "reg" for r in rows) == 7 and sum(r["kind"] == "res" for r in rows) == 7
    first_reg, first_res = min(r["time"] for r in rows if r["kind"] == "reg"), min(r["time"] for r in rows if r["kind"] == "res")
    assert first_reg <= first_res
    res = {r["id"]: float(r["qlike_dev"]) for r in rows if r["kind"] == "res"}
    assert all(abs(res[f"LS.H5.{n}"] - Q[n][0]) < 1e-9 for n in ("1a", "1b", "1v", "2", "3", "4", "5"))


def test_outputs_first_line_corridor_and_decomposition_known_answers(env):
    go()
    txt = (S.DOCS / "REZULTAT.md").read_text(encoding="utf-8")
    assert txt.splitlines()[0].startswith("Выбрана ступень H5-2 + σ̂²/2 (LS.H5.2): М17 full = 0.700000") and "НЕ в коридоре" in txt.splitlines()[0]
    rz = O.read_csv_text((S.DOCS / "RAZLOZHENIE.csv").read_text(encoding="utf-8"))
    a = rz[(rz["блок"] == "лестница") & rz["окно"].str.startswith("full")].set_index("переход")
    assert abs(a.loc["2 → 3", "Δ"] - (0.68 - 0.70)) < 1e-6 and a.loc["2 → 3", "изменение"] == "свободный член"
    assert abs(a.loc["1v → 2", "Δ_%до"] - 100 * (0.70 - 0.76) / 0.76) < 1e-4 and a.loc["1v → 2", "изменение"] == "калибровка"
    path = rz[(rz["блок"] == "путь") & (rz["переход"] != "итого: FINAL → S1")]
    assert abs(path["Δ"].sum() - (0.632 - 0.762)) < 1e-5 and abs(path["доля_пути_%"].sum() - 100.0) < 1e-3
    g = O.read_csv_text((S.DOCS / "GODA.csv").read_text(encoding="utf-8"))
    sel_rows = g[(g["версия"] == "LS.H5.2") & g["год"].astype(str).str.fullmatch(r"\d{4}")]
    assert len(sel_rows) == 9 and np.allclose(sel_rows["по_годам_табл32"], 0.70) and np.allclose(sel_rows["по_бумагам"], 0.70)
    assert "ближайшая сверху" in txt.lower() and "ближайшая снизу" in txt.lower() and "H5-1в ln" in txt


def test_selection_in_corridor_is_said_so(env):
    q = {**Q, "2": (0.38, 0.72)}
    go(q)
    first = (S.DOCS / "REZULTAT.md").read_text(encoding="utf-8").splitlines()[0]
    assert "М17 full = 0.720000" in first and "НЕ в коридоре" not in first and "в коридоре 0.703–0.740" in first


def test_check_writes_nothing_and_unknown_flag_refuses(env, capsys):
    go()
    before = snapshot(env)
    assert RUN.check() == []
    assert RUN.main(["--chek"]) == 2 and RUN.main([]) == 2
    assert snapshot(env) == before


def test_second_run_refuses_to_overwrite(env):
    go()
    before = snapshot(env)
    with pytest.raises(SystemExit, match="уже записаны"):
        RUN.run_with(H.FakeLadder(Q), pre, post)
    assert snapshot(env) == before
    with pytest.raises(SystemExit, match="уже записан"):
        RUN.write_series(S.BY_N["1a"], "dev", H.const_frame(0.3, "dev"))
    with pytest.raises(SystemExit, match="уже записан"):
        RUN.write_vybor(S.BY_N["2"], 0.7)


def test_run_before_registration_refuses_and_writes_no_series(env):
    with pytest.raises(SystemExit, match="не все пары|нет REGISTRATION"):
        RUN.run_with(H.FakeLadder(Q), pre, post)
    assert not list(S.OUT.glob("*.parquet")) and not (S.DOCS / "VYBOR.md").exists()


def test_run_refuses_if_code_or_card_changed_after_registration(env, monkeypatch):
    reg.register()
    monkeypatch.setattr(S, "code_sha", lambda: "f" * 64)
    with pytest.raises(SystemExit, match="sha кода изменился"):
        RUN.run_with(H.FakeLadder(Q), pre, post)


def test_registration_twice_refused_and_pairs_are_seven(env):
    ids = reg.register()
    assert len(ids) == 7 and reg.pairs() == 7
    with pytest.raises(reestr.RegistryError):
        reg.register()


def test_failed_control_stops_before_any_series(env):
    reg.register()
    with pytest.raises(SystemExit, match="контроль воспроизведения не пройден"):
        RUN.run_with(H.FakeLadder(Q), lambda lad: {"К1": "РАСХОЖДЕНИЕ: подложено"}, post)
    assert not list(S.OUT.glob("*.parquet"))


def test_not_admitted_step_is_skipped_by_the_walk_and_check_reproduces(env, monkeypatch):
    """Ступень 2 без прогноза (нет допуска): обход её пропускает, выбор — следующая прошедшая «3»; её full не считается воротами."""
    class NoTwo(H.FakeLadder):
        def final(self, st, window):
            if st.n == "2" and window == "dev":
                raise __import__("models_v2.gl3v.harj_h5.engine", fromlist=["x"]).NotPositive("подложено")
            return super().final(st, window)
    reg.register()
    lad = NoTwo(Q, S.DOCS / "VYBOR.md")
    assert RUN.run_with(lad, pre, post) == "3"
    assert ("2", False) not in lad.opened and RUN.check() == []
    st = O.read_csv_text((S.DOCS / "STUPENI.csv").read_text(encoding="utf-8"))
    assert st.loc[st["№"] == "2", "допущена"].iloc[0] == "нет" and st.loc[st["№"] == "2", "М17_full"].isna().iloc[0]


# ---- мутанты -----------------------------------------------------------------------------------------------------------------------------------------------------
def mutant_walk_all_full_first(steps, admitted, full_of, on_select):
    """Мутант (Т3): full ВСЕХ допущенных ступеней считается до записи выбора, затем выбор по первой прошедшей."""
    full = {st.n: full_of(st) for st in steps if admitted[st.n]}
    st = next((s for s in steps if admitted[s.n] and crit.passes(full[s.n])), None)
    if st:
        on_select(st, full[st.n])
    return st, full


def mutant_walk_argmin(steps, admitted, full_of, on_select):
    """Мутант (Т2): выбор по минимуму full среди прошедших."""
    full = {st.n: full_of(st) for st in steps if admitted[st.n]}
    best = min((s for s in steps if admitted[s.n] and crit.passes(full[s.n])), key=lambda s: full[s.n])
    on_select(best, full[best.n])
    return best, full


def mutant_walk_by_dev(steps, admitted, full_of, on_select):
    """Мутант (Т2): ворота по dev вместо full (1а проходит по dev)."""
    st = next(s for s in steps if admitted[s.n] and Q[s.n][0] <= S.TARGET)
    q = full_of(st)
    on_select(st, q)
    return st, {st.n: q}


def mutant_walk_no_stop(steps, admitted, full_of, on_select):
    """Мутант (Т2): обход не останавливается — выбирает ПОСЛЕДНЮЮ прошедшую."""
    full, sel = {}, None
    for st in steps:
        if admitted[st.n]:
            full[st.n] = full_of(st)
            sel = st if crit.passes(full[st.n]) else sel
    on_select(sel, full[sel.n])
    return sel, full


@pytest.mark.parametrize("mut", [mutant_walk_all_full_first, mutant_walk_argmin, mutant_walk_by_dev, mutant_walk_no_stop])
def test_mutants_of_selection_are_caught_by_check(env, monkeypatch, mut):
    monkeypatch.setattr(crit, "walk", mut)
    sel, lad = go()
    assert sel != "2" or mut is mutant_walk_all_full_first
    bad = RUN.check()
    assert bad, f"{mut.__name__} не пойман"
    if mut is mutant_walk_all_full_first:
        assert any("записан раньше VYBOR.md" in b for b in bad) and any(flag is False for n, flag in lad.opened if n in ("3", "4", "5", "6"))
    else:
        assert any("≠ первой снизу прошедшей" in b for b in bad)


def test_mutant_series_written_before_registration_is_caught_by_check(env):
    go()
    reg_time = min(r["time"] for r in reestr.read(S.REGISTRY) if r["kind"] == "reg")
    t0 = datetime.fromisoformat(reg_time).timestamp() - 3600  # местное время Мака, как пишет реестр и читает `check`
    os.utime(S.series_path(S.BY_N["1a"], "dev"), (t0, t0))
    assert any("ряд записан раньше регистрации" in b for b in RUN.check())


def test_mutant_substituted_number_or_word_in_output_makes_check_red(env):
    go()
    p = S.DOCS / "STUPENI.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("0.7", "0.9", 1), encoding="utf-8")
    assert any("STUPENI.csv" in b for b in RUN.check())
    p = S.DOCS / "REZULTAT.md"
    p.write_text(p.read_text(encoding="utf-8").replace("НЕ в коридоре", "в коридоре", 1), encoding="utf-8")
    assert any("REZULTAT.md" in b for b in RUN.check())


def test_mutant_vybor_number_or_step_substituted_is_caught(env):
    go()
    p = S.DOCS / "VYBOR.md"
    t = p.read_text(encoding="utf-8")
    p.write_text(t.replace("М17 full: 0.7", "М17 full: 0.6"), encoding="utf-8")
    assert any("число в VYBOR.md" in b for b in RUN.check())
    p.write_text(t.replace("ступень: 2", "ступень: 5"), encoding="utf-8")
    assert any("≠ первой снизу прошедшей" in b for b in RUN.check())


def test_dates_beyond_2025_in_a_series_are_refused(env):
    go()
    fr = LD.read_series(S.series_path(S.BY_N["1a"], "full"))
    bad = pd.concat([fr, fr.iloc[[0]].assign(date=pd.Timestamp("2026-01-05"))], ignore_index=True)
    bad.to_parquet(S.series_path(S.BY_N["1a"], "full"), index=False)
    with pytest.raises(Exception, match="позже 2025-12-31"):
        RUN.check()


def test_metrics_known_answers():
    fr = H.const_frame(0.5, "full")
    assert abs(metrics.m17_of(fr, "full") - 0.5) < 1e-12 and metrics.in_corridor(0.72) and not metrics.in_corridor(0.70) and abs(metrics.reserve_pct(0.74)) < 1e-12
    y = metrics.yearly(fr)
    assert len(y) == 9 and np.allclose(y["pooled"], 0.5) and np.allclose(y["m17y"], 0.5)
