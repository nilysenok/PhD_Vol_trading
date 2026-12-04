"""Лист H22, круг 2, П8: счёт дат, накрывающих заданную дату, даты с t⁺ в окне, сверка цели с панелью (`xgbfix/h22_cover`) на синтетике с известным ответом; мутанты — копии модуля.

Мутанты: интервал (d, t⁺] без правой границы; левая граница включена (дата сама накрывает); цель сверена со средним вместо дня. Замена обязана найтись (`mutant` падает, если фрагмента нет).
"""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import h22_cover as CV
from tests.test_gl3v_xgbfix_h22_mut import mutant

TICK = [f"T{k:02d}" for k in range(17)]
DAYS = pd.to_datetime(["2022-02-21", "2022-02-22", "2022-02-23", "2022-02-24", "2022-02-25", "2022-02-28"])
H = 2


def panel() -> pd.DataFrame:
    """Панель (date, ticker, rv): RV строго растёт по датам и различается у бумаг, чтобы цель дня t+h и среднее за h дней не совпадали."""
    return pd.DataFrame([(d, t, 1.0 + 0.5 * i + 0.01 * k) for i, d in enumerate(DAYS) for k, t in enumerate(TICK)], columns=["date", "ticker", "rv"])


def frame(p: pd.DataFrame) -> pd.DataFrame:
    """Кадр ряда: rv — цель RV дня t+h, у последних h дат цели нет в панели (произвольное число, в сверку не входит)."""
    f = p.sort_values(["ticker", "date"]).copy()
    f["rv"] = f.groupby("ticker")["rv"].shift(-H).fillna(99.0)
    return f.reset_index(drop=True)


def losses() -> pd.DataFrame:
    """Потери строк: разные у дат, чтобы доли М17 различались; год 2022 входит в годы окна по умолчанию."""
    rows = [(d, t, 1.0 + i + 0.1 * k) for i, d in enumerate(DAYS) for k, t in enumerate(TICK)]
    L = pd.DataFrame(rows, columns=["date", "ticker", "a"])
    return L.assign(rv=1.0, year=2022)


def dates_of(mod, mask_fn, r) -> list:
    return sorted(d.date().isoformat() for d in r.loc[mask_fn(r), "date"].unique())


def assert_cover_known(mod) -> None:
    """Накрывающие 24.02.2022 даты при h = 2: d1 (t⁺ = 24.02, правая граница включена) и d2 (t⁺ = 25.02); сама дата 24.02 и дата d0 (t⁺ = 23.02) не накрывают."""
    r = mod.row_targets(losses(), frame(panel()), H)
    assert dates_of(mod, lambda x: mod.covers(x, mod.DAY), r) == ["2022-02-22", "2022-02-23"]
    assert dates_of(mod, lambda x: mod.target_in(x, *mod.WINDOW), r) == ["2022-02-22", "2022-02-23", "2022-02-24"]  # t⁺ ∈ [24.02; 05.03]: 24.02, 25.02, 28.02
    assert r["tplus"].isna().sum() == 2 * 17  # у последних h дат цели нет


def test_cover_known_answer() -> None:
    assert_cover_known(CV)


def test_part_share_is_share_of_m17() -> None:
    r = CV.row_targets(losses(), frame(panel()), H)
    got = CV.part(r, CV.covers(r, CV.DAY))
    want = float(r.loc[r["date"].isin(DAYS[1:3]), "c"].sum() / r["c"].sum())
    assert got["n_dates"] == 2 and got["n_rows"] == 34 and got["share"] == pytest.approx(want)
    assert CV.part(r, pd.Series(False, index=r.index)) == {"n_dates": 0, "n_rows": 0, "share": 0.0}


def test_target_check_known_answer() -> None:
    chk = CV.target_check(frame(panel()), panel(), H)
    assert chk == {"n_compared": 4 * 17, "n_equal_y": 4 * 17, "n_equal_yc": 0}
    wrong = frame(panel()).assign(rv=lambda f: f["rv"] + 1e-9)  # цель, отличающаяся в девятом знаке, — не «совпала побитно»
    assert CV.target_check(wrong, panel(), H)["n_equal_y"] == 0


def test_build_known_answer_and_status() -> None:
    p, f, L = panel(), frame(panel()), losses()
    b = CV.build(L, f, p, H).set_index("item")
    assert b.loc["covers_dates", "value"] == 2 and b.loc["covers_rows", "value"] == 34
    assert b.loc["target_in_window_dates", "value"] == 3 and b.loc["target_check_equal_yc", "value"] == 0
    assert (b["status"] == CV.STATUS).all()
    assert b.loc["covers_top_date", "value"] == "2022-02-28"  # потери растут по датам: наибольший вклад у последней даты, она не накрывает 24.02
    assert b.loc["covers_top_share", "value"] == 0.0 and b.loc["covers_rest_dates", "value"] == 2
    assert b.loc["covers_rest_share", "value"] == pytest.approx(b.loc["covers_share", "value"])


def test_target_line_points_to_real_code_and_description() -> None:
    path, n, text, doc = CV.target_line()
    lines = CV.DATA_PY.read_text(encoding="utf-8").splitlines()
    assert path.endswith("common/data.py") and lines[n - 1].strip() == text and doc < n and 'shift(-h)' in text


MUT = [
    ("bez_pravoj_granicy", "(r[\"tplus\"] >= day)", "(r[\"tplus\"] > day)"),
    ("levaya_granica_vklyuchena", "(r[\"date\"] < day)", "(r[\"date\"] <= day)"),
]


@pytest.mark.parametrize(("name", "old", "new"), MUT, ids=[m[0] for m in MUT])
def test_cover_mutants_are_caught(tmp_path, name, old, new) -> None:
    assert_cover_known(CV)
    with pytest.raises(AssertionError):
        assert_cover_known(mutant(tmp_path, CV, old, new))


def test_target_check_mutant_mean_instead_of_day_is_caught(tmp_path) -> None:
    m = mutant(tmp_path, CV, 'P["y"], P["yc"] = by.shift(-h), by.transform(lambda s: s.rolling(h).mean().shift(-h))', 'P["yc"], P["y"] = by.shift(-h), by.transform(lambda s: s.rolling(h).mean().shift(-h))')
    assert CV.target_check(frame(panel()), panel(), H)["n_equal_y"] == 4 * 17
    assert m.target_check(frame(panel()), panel(), H)["n_equal_y"] == 0


def test_mutant_fragment_missing_fails_loudly(tmp_path) -> None:
    with pytest.raises(AssertionError, match="замена не найдена"):
        mutant(tmp_path, CV, "этого фрагмента нет в модуле", "x")


def test_target_line_refuses_when_definition_changed(monkeypatch, tmp_path) -> None:
    p = tmp_path / "data.py"
    p.write_text("def f():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr(CV, "DATA_PY", p)
    with pytest.raises(ValueError, match="не найдено"):
        CV.target_line()
