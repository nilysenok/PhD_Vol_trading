"""T3C15, разбор dev (`razbor`): известные ответы на синтетике и мутанты; реальные ряды только читаются, отчёты пишутся во временный каталог.
Мутации (`mutations.md`): № 221 (а) прогноз зёрен — геометрическое среднее всех трёх, а не первого; граница строгого dev; уровень — арифметическое среднее RV/f, а не геометрическое;
вычитание общей части — по дате, а не по бумаге; разбор не читает full-ряды."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3c15 import razbor as Z
from tests.gl3v_t3c15_helpers import caught, frame17, mutant


def test_qlike_known_answer():
    assert Z.qlike(1.0, 1.0) == pytest.approx(0.0, abs=1e-15)
    assert Z.qlike(2.0, 1.0) == pytest.approx(2.0 - math.log(2.0) - 1.0)
    assert Z.qlike(1.0, 2.0) == pytest.approx(0.5 + math.log(2.0) - 1.0)


def _level_world():
    f = 1e-4
    return pd.DataFrame({"date": pd.bdate_range("2017-01-03", periods=4), "ticker": "A", "year": 2017, "rv": [f, 3 * f, f, 3 * f], "lf_M": math.log(f)})


def test_oracle_level_uses_arithmetic_mean_of_ratio_known_answer():
    # r ∈ {1, 3}: арифметический множитель 2 → r' ∈ {0,5; 1,5}; геометрический √3 дал бы 0,1547
    want = 0.5 * ((0.5 - math.log(0.5) - 1) + (1.5 - math.log(1.5) - 1))
    o = Z.oracle(_level_world(), "M")
    assert o["lvl_year"].mean() == pytest.approx(want, abs=1e-9) and o["lvl_ty"].mean() == pytest.approx(want, abs=1e-9)
    assert o["lvl_slope_ty"].mean() <= want + 1e-9, "оракул с двумя параметрами не может быть хуже множителя"
    mut = mutant("razbor", ('cy = ratio.groupby(D["year"]).transform("mean")', 'cy = ratio.groupby(D["year"]).transform(lambda s: float(np.exp(np.log(s).mean())))'), tag="geo_level")

    def chk(mod):
        assert mod.oracle(_level_world(), "M")["lvl_year"].mean() == pytest.approx(want, abs=1e-9)

    assert not caught(chk, Z) and caught(chk, mut)


def test_fit_ab_recovers_exact_relation_and_sign_mutation_is_caught():
    lf = np.linspace(-9.0, -7.0, 200)
    lrv = 1.0 + 0.5 * lf

    def chk(mod):
        a, b = mod._fit_ab(lrv, lf)
        assert abs(a - 1.0) < 1e-3 and abs(b - 0.5) < 1e-3

    mut = mutant("razbor", ("+ p[0] + p[1] * lf - lrv - 1.0", "- p[0] - p[1] * lf - lrv - 1.0"), tag="sign_ab")
    assert not caught(chk, Z) and caught(chk, mut)


def _seeds_world(tmp_path, monkeypatch, d: float = 0.4, c: float = 1e-4):
    """Три зерна: f_s = c·exp(ε_s), ε = (d, 0, −d); факт rv = c. Геом. среднее прогнозов = c (потеря 0)."""
    paths = []
    base = frame17(n_dates=4)
    for s, eps in enumerate((d, 0.0, -d)):
        p = tmp_path / f"s{s}.parquet"
        base.assign(rv=c, f=c * math.exp(eps)).to_parquet(p)
        paths.append(p)
    monkeypatch.setattr(Z, "seed_files", lambda h: paths)
    monkeypatch.setattr(Z.m17_extra, "strict", lambda x, h: x)
    return d


def test_seed_ceiling_known_answer_and_first_seed_mutation_is_caught(tmp_path, monkeypatch):
    d = _seeds_world(tmp_path, monkeypatch)
    lb = (math.exp(-d) + math.exp(d) - 2.0) / 3.0

    def chk(mod):
        a, g, more = mod.seed_ceiling(1)
        assert a == pytest.approx(lb, rel=1e-9) and abs(g) < 1e-12 and more == pytest.approx(lb / 2.0, rel=1e-9)

    mut = mutant("razbor", ('lf = np.mean([np.log(x["f"].to_numpy(float)) for x in fr], axis=0)', 'lf = np.log(fr[0]["f"].to_numpy(float))'), tag="first_seed")
    monkeypatch.setattr(mut, "seed_files", Z.seed_files)
    assert not caught(chk, Z) and caught(chk, mut), "№ 221 (а): прогноз по первому зерну вместо геометрического среднего трёх"


def test_err_stats_common_part_is_by_date_known_answer():
    e = [0.1, -0.2, 0.3]
    D = pd.DataFrame({"date": list(pd.bdate_range("2017-01-03", periods=3)) * 2, "ticker": ["A"] * 3 + ["B"] * 3, "rv": 1.0, "lf_M": [-x for x in e] * 2})

    def chk(mod):
        t = mod.err_stats(D, "M")
        assert t["common_pct"] == pytest.approx(100.0) and t["idio_var"] == pytest.approx(0.0, abs=1e-15)

    mut = mutant("razbor", ('common = s.groupby(D["date"]).transform("mean")', 'common = s.groupby(D["ticker"]).transform("mean")'), tag="by_ticker")
    assert not caught(chk, Z) and caught(chk, mut)


def test_no_path_reads_full_series_and_full_mutation_is_caught():
    def chk(mod):
        paths = [p for h in (1, 22) for ps in list(mod._files(h).values()) + [mod.seed_files(h)] for p in ps] + [mod.R / t.format(s=42) for t in mod.PATH_TARGETS.values()]
        assert paths and not [p for p in paths if "full" in p.name or "/full" in str(p)]

    mut = mutant("razbor", ("T3/T3c3.NOES.h22.s{s}.parquet", "T3/T3c3.NOES.full.h22.s{s}.parquet"), tag="full_path")
    assert not caught(chk, Z) and caught(chk, mut)


def test_prepare_applies_strict_dev_window_and_mutation_without_it_is_caught(monkeypatch):
    base = frame17(n_dates=5)
    late = base["date"].max()
    ms = {"LightGBM": [base], "HAR-J": [base.assign(f=base["f"] * 1.1)]}

    def run(mod):
        monkeypatch.setattr(mod, "models", lambda h: ms)
        monkeypatch.setattr(mod.m17_extra, "strict", lambda x, h: x[x["date"] < late])  # строгое окно отбрасывает последнюю дату (t⁺ позже границы)
        return mod.prepare(1)

    def chk(mod):
        assert run(mod)["date"].max() < late

    mut = mutant("razbor", ('x = m17_extra.strict(x, h).sort_values(["ticker", "date"]).reset_index(drop=True)', 'x = x.sort_values(["ticker", "date"]).reset_index(drop=True)'), tag="no_strict")
    assert not caught(chk, Z) and caught(chk, mut)


def test_real_prepare_dev_windows_known_sizes_and_17_tickers():
    for h, n in ((1, 21454), (22, 21097)):
        D = Z.prepare(h)
        assert len(D) == n and D["ticker"].nunique() == 17 and D["date"].max() <= pd.Timestamp("2021-12-31") and set(D["year"]) == set(Z.YEARS)


def test_unknown_flag_and_missing_file_write_nothing_and_check_does_not_write(tmp_path, monkeypatch):
    out = tmp_path / "RAZBOR.md"
    monkeypatch.setattr(Z, "OUT", out)
    monkeypatch.setattr(Z, "build", lambda: "текст\n")
    assert Z.main(["--chek"]) == 2 and Z.main(["--help"]) == 2 and Z.main([]) == 2 and not out.exists()
    assert Z.main(["--check"]) == 1 and not out.exists(), "нет файла — не совпадение, и check не пишет"
    assert Z.main(["--write"]) == 0 and Z.main(["--check"]) == 0
    mt = out.stat().st_mtime_ns
    assert Z.main(["--check"]) == 0 and out.stat().st_mtime_ns == mt
    out.write_text(out.read_text() + "подмена\n")
    assert Z.main(["--check"]) == 1, "подмена числа в отчёте ловится пересборкой"


def test_committed_razbor_matches_rebuild():
    assert Z.main(["--check"]) == 0
