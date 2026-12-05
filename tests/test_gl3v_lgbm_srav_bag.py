"""В21-ITOG, сравнение с HAR-J: справочные строки H22-60.BAG и H22-60.BAGK1 против K11.Jl15 (h22), окна full / 2022–2025 / 2017–2021 и прочие.

Известные ответы — результаты ворот № 9 и № 10 (М17 full 0,889434 и 0,867029), README HAR-J (0,882000); DM — независимый счёт циклами (`naive_dm`). Мутанты:
чужой sha ряда HAR-J (отказ до чтения), строка отложенной выборки, перепутанные ряды (знак разницы), подмена известного ответа.
"""
from __future__ import annotations

import csv
import hashlib

import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_srav import naive_dm  # noqa: E402  (тесты лежат в одном каталоге; независимый DM циклами)

from models_v2.gl3v.lgbm_srav import bag, calc, readers, spec
from models_v2.gl3v.lgbm_srav.spec import SravError

KNOWN = {"H22-60.BAG": 0.889434, "H22-60.BAGK1": 0.867029}
FORBID = pd.Timestamp("2026-03-02")


def _csv(p) -> list:
    if not p.exists():
        pytest.skip(f"{p.name} ещё не собран")
    return list(csv.DictReader(open(p, encoding="utf-8", newline="")))


def _independent_L(cand: str) -> pd.DataFrame:
    """Таблица потерь пары (BAG, HAR-J) своим кодом: пересечение ключей, QLIKE r − ln r − 1, годы по дате."""
    a = pd.read_parquet(spec.REPO / bag.SERIES_REL.format(cand), columns=readers.COLS, filters=[("date", "<", FORBID)])
    h = pd.read_parquet(spec.HARJ_ROOT / spec.harj_src()[22]["file"], columns=readers.COLS, filters=[("date", "<", FORBID)])
    m = a.merge(h, on=["date", "ticker"], suffixes=("_a", "_b"))
    m = m[(m["date"] >= "2017-01-01") & (m["date"] <= "2025-12-31") & (m["rv_a"] > 0) & (m["rv_b"] > 0)]
    assert np.allclose(m["rv_a"], m["rv_b"], rtol=1e-9, atol=1e-9)
    ra, rb = m["rv_a"] / m["f_a"], m["rv_b"] / m["f_b"]
    return pd.DataFrame({"date": m["date"], "ticker": m["ticker"], "year": m["date"].dt.year, "a": ra - np.log(ra) - 1, "b": rb - np.log(rb) - 1}).reset_index(drop=True)


@pytest.mark.parametrize("cand", list(KNOWN))
def test_known_m17_full_of_both_series_and_harj_readme(cand):
    rows = {r["window"]: r for r in _csv(bag.OUT_CSV) if r["id"] == cand}
    assert list(rows) == list(spec.ALL_WINDOWS) and all(r["h"] == "22" for r in rows.values())
    full = rows["full"]
    v = bag.vorota_row(cand)
    assert float(full["m17_lgbm"]) == pytest.approx(float(v["m17_full"]), abs=1e-9) and float(full["m17_lgbm"]) == pytest.approx(KNOWN[cand], abs=5e-7)
    assert float(full["m17_harj"]) == pytest.approx(0.882, abs=5e-7)  # README ветки HAR-J
    for r in rows.values():
        assert float(r["diff_pct"]) == pytest.approx(100 * (float(r["m17_lgbm"]) / float(r["m17_harj"]) - 1), abs=1e-6)  # минус — LightGBM точнее
    assert int(full["n_rows"]) == 39488


@pytest.fixture(scope="module")
def built() -> dict:
    return bag.build()


@pytest.mark.parametrize("cand", list(KNOWN))
@pytest.mark.parametrize("window", ["full", "2022–2025", "2017–2021"])
def test_dm_and_m17_equal_independent_calc(built, cand, window):
    """Пересчитанные `bag.build` строки (не записанный CSV) = независимый счёт: DM с лагом h = 22 (мутант h = 1 краснит), М17 обоих рядов."""
    L = _independent_L(cand)
    Lw = L[L["year"].isin(list(spec.ALL_WINDOWS[window]))].reset_index(drop=True)
    dm, p1, p2 = naive_dm(Lw, 22)
    r = {x["window"]: x for x in built["rows"] if x["id"] == cand}[window]
    assert r["dm_hln"] == pytest.approx(dm, rel=1e-9) and r["p1"] == pytest.approx(p1, rel=1e-9) and r["p2"] == pytest.approx(p2, rel=1e-9)
    own = lambda c: float(np.mean([Lw.loc[Lw["ticker"] == t, c].mean() for t in sorted(Lw["ticker"].unique())]))
    assert r["m17_lgbm"] == pytest.approx(own("a"), abs=1e-9) and r["m17_harj"] == pytest.approx(own("b"), abs=1e-9)
    assert r["T"] == Lw["date"].nunique() and r["lag"] == 22 - 1 + int(np.ceil(4 * (r["T"] / 100) ** (2 / 9)))


def test_swapped_roles_flip_sign_of_diff_and_are_caught():
    """Мутант: LightGBM и HAR-J поменяли местами — знак разницы обратный; тест на известный знак (full BAG хуже HAR-J, 2017–2021 лучше) его ловит."""
    L = _independent_L("H22-60.BAG")
    full = L.groupby("ticker")[["a", "b"]].mean().mean()
    assert 100 * (full["a"] / full["b"] - 1) > 0 > 100 * (full["b"] / full["a"] - 1)
    rows = {r["window"]: r for r in _csv(bag.OUT_CSV) if r["id"] == "H22-60.BAG"}
    assert float(rows["full"]["diff_pct"]) > 0 and float(rows["2017–2021"]["diff_pct"]) < 0 and float(rows["2022–2025"]["diff_pct"]) > 0


def test_sverka_all_ok_and_keys_and_fact_match_harj():
    sv = _csv(bag.OUT_SVERKA)
    assert [r["id"] for r in sv] == list(bag.CANDS) and all(r["ok"] == "ok" for r in sv)
    for r in sv:
        assert float(r["max_abs_drv"]) == 0.0 and float(r["max_rel_drv"]) == 0.0 and int(r["rows_common"]) == int(r["rows_lgbm_pos"]) == 39488
        assert float(r["m17_harj_own"]) == pytest.approx(float(r["m17_harj_known"]), abs=1e-6)
        assert float(r["m17_lgbm_own"]) == pytest.approx(KNOWN[r["id"]], abs=5e-7)


def test_known_answer_mismatch_refused(monkeypatch):
    real = bag.vorota_row
    monkeypatch.setattr(bag, "vorota_row", lambda cand, repo=spec.REPO: real(cand, repo) | {"m17_full": "0.9"})
    with pytest.raises(SravError, match="не равен известному"):
        bag.refuse_if_bad(bag.build())


def test_harj_wrong_sha_refused_before_reading(tmp_path, monkeypatch):
    src = spec.harj_src()
    p = tmp_path / "harj.csv"
    rows = list(csv.reader(open(spec.HARJ_SRC, encoding="utf-8", newline="")))
    i = rows[0].index("sha256")
    for r in rows[1:]:
        if r[0] == "22":
            r[i] = hashlib.sha256(b"x").hexdigest()
    with open(p, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    monkeypatch.setattr(readers.pd, "read_parquet", lambda *a, **k: pytest.fail("данные прочитаны до проверки sha"))
    with pytest.raises(SravError, match="sha256 файла"):
        bag.build(harj_csv=p)
    assert src[22]["sha256"] != hashlib.sha256(b"x").hexdigest()


def test_series_read_has_date_predicate_and_no_deferred_rows(monkeypatch):
    seen = []
    real = pd.read_parquet
    monkeypatch.setattr(readers.pd, "read_parquet", lambda *a, **k: (seen.append(k.get("filters")), real(*a, **k))[1])
    res = bag.build()
    assert seen == [[("date", "<", FORBID)]] * 3  # HAR-J и два ряда BAG: у каждого чтения предикат даты
    assert all(r["rows_lgbm"] == 39488 for r in res["sverka"])


def test_main_table_and_holm_set_do_not_contain_reference_rows_and_old_rows_unchanged():
    main = _csv(spec.OUT_CSV)
    assert not {r["id"] for r in main} & set(bag.CANDS) and len(main) == 8 * len(spec.ALL_WINDOWS)
    by = {(r["id"], r["window"]): r for r in main}
    assert float(by[("H22-11.ENS.K", "full")]["m17_lgbm"]) == pytest.approx(0.863762, abs=5e-7) and float(by[("H22-18.ENSK1.K", "full")]["m17_lgbm"]) == pytest.approx(0.839556, abs=5e-7)
    assert float(by[("H1-5.VOL", "full")]["diff_pct"]) == pytest.approx(-25.338383775, abs=5e-7)


def test_md_section_7_has_rows_of_both_and_k_rows_and_follows_csv():
    md = spec.OUT_MD.read_text(encoding="utf-8")
    assert "## 7. Справочно: устойчивые версии h22" in md and md.index("## 7.") > md.index("## Оговорки")
    s7 = md[md.index("## 7."):]
    full = s7[s7.index("### full"):s7.index("### 2022–2025")]
    rows = {r["id"]: r for r in _csv(spec.OUT_CSV) + _csv(bag.OUT_CSV) if r["window"] == "full" and r["id"] in (*bag.CANDS, *bag.K_IDS)}
    assert full.count("| 22 |") == 4
    for vid, r in rows.items():
        assert f"| {vid} | {float(r['m17_lgbm']):.4f} | {float(r['m17_harj']):.4f} | {float(r['diff_pct']):+.2f} |" in full
    assert "### 2022–2025" in s7 and "не отбираются" in s7 and "консервативные" in s7


def test_outputs_without_bag_are_old_and_with_bag_are_deterministic():
    from models_v2.gl3v.lgbm_srav import __main__ as m, run
    res = run.build()
    old, new1, new2 = m.outputs(res), m.outputs(res, bag.build()), m.outputs(res, bag.build())
    assert set(new1) == set(old) | {bag.OUT_CSV, bag.OUT_SVERKA} and new1 == new2
    assert new1[spec.OUT_MD].startswith(old[spec.OUT_MD]) and all(new1[k] == old[k] for k in old if k != spec.OUT_MD)
    assert all(p.read_text(encoding="utf-8") == t for p, t in new1.items())  # записанное = пересчёту
