"""Лист H22, G4: сверка происхождения прежних утверждений — статус строки, сводка «прежнее → версия → L6», чтение рядов T2-FULL / T2U.Kv из текущего входа.

Числа T2-FULL (1,0755; без HYDR 1,1031; зёрна 1,0479 / 1,1063 / 1,0724; без выходных 1,0959) и T2U.Kv (1,0750; без HYDR 1,1028) — известные ответы из `docs/cikly/k2_n1.md:79–82`
и `docs/otchety/gl3v/T2/HYDR/HYDR.md` §2 (получены не этим кодом). Ожидание «ряд есть» читается из текущего входа, не закреплено (№ 224 г).
Ряды нужны для реальных тестов; нет рядов — они пропускаются, а тесты отсутствия ряда (подмена `frames_of`) идут всегда, где есть L6.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import series as S
from models_v2.gl3v.xgbfix import h22_core as C
from models_v2.gl3v.xgbfix import h22_data as D
from models_v2.gl3v.xgbfix import h22_doc3, h22_run, h22_sverka
from tests.test_gl3v_xgbfix_h22_mut import mutant

NEED_L6 = pytest.mark.skipif(not (S.ROOT / "data/regen/gl3v/UPR8/UPR8.XG22.L6_add_s42.parquet").exists(), reason="нет рядов L6")


def have(key: str) -> bool:
    """Файлы ряда версии есть в текущем входе (без чтения)."""
    return any((S.ROOT / p).exists() for p in D.version(key)["series"])


def assert_status_known(m) -> None:
    """Известные ответы статуса: допуск 5e-5 включительно слева, отказы при отсутствии числа или ряда."""
    assert m.status(1.1031, 1.10307) == "воспроизведено"
    assert m.status(1.1031, 1.1031 + 4.9e-5) == "воспроизведено" and m.status(1.1031, 1.1031 - 4.9e-5) == "воспроизведено"
    assert m.status(1.1031, 1.1031 + 5.1e-5) == "не совпало" and m.status(1.1031, 1.1036) == "не совпало"
    assert m.status(1.1031, None) == "ряда нет в копии"
    assert m.status(None, 1.0) == "прежнего числа для этой версии нет" and m.status(None, None) == "прежнего числа для этой версии нет"


def test_status_known_answers() -> None:
    assert_status_known(h22_sverka)


def test_status_mutants_are_caught(tmp_path) -> None:
    for old, new in (("abs(comp - prior) < TOL", "abs(comp - prior) < 5e-2"), ("abs(comp - prior) < TOL", "abs(comp) < TOL"), ("if comp is None:", "if False:")):
        with pytest.raises((AssertionError, TypeError)):
            assert_status_known(mutant(tmp_path, h22_sverka, old, new))


def synthetic() -> pd.DataFrame:
    rows = [("S5", "T2-FULL", "М17 full без HYDR", 1.1031, 1.10308, "воспроизведено"), ("S7", "T2S4.Kc", "М17 full без HYDR", np.nan, 1.0792, "x"),
            ("S8", "UPR8.XG22.L6", "М17 full без HYDR", np.nan, 1.0811, "x"), ("S10", "UPR8.XG22.L6", "М17 full, зерно 43", np.nan, 1.0553, "x"),
            ("S9", "T2-FULL", "М17 full, зерно 43", 1.1063, np.nan, "ряда нет в копии")]
    return pd.DataFrame(rows, columns=["id", "version", "quantity", "prior", "computed", "status"]).assign(claim="c")


def test_summary_known_answer_and_mutants(tmp_path) -> None:
    """Сводка: по одной строке на прежнее число; L6 — та же величина (не Kc и не другая величина); нет ряда — пересчёт «—»."""
    out = h22_doc3.summary_rows(synthetic())
    assert [r[0] for r in out] == ["S5", "S9"]
    assert out[0][3:] == ["М17 full без HYDR", "1,1031", "1,1031", "воспроизведено", "1,0811 (S8)"]
    assert out[1][3:] == ["М17 full, зерно 43", "1,1063", "—", "ряда нет в копии", "1,0553 (S10)"]
    for old, new in (("r[\"version\"] == L6", "r[\"version\"] == KC"), ("r[\"quantity\"] == x[\"quantity\"]", "r[\"quantity\"].notna()")):
        m = mutant(tmp_path, h22_doc3, old, new)
        assert m.summary_rows(synthetic()) != out


@NEED_L6
def test_values_read_current_input_and_match_independent_sources() -> None:
    """L6: числа функции values равны числам, полученным другим путём (P1/P5 csv листа, таблица «без бумаги»)."""
    v = h22_sverka.values("L6")
    p1 = pd.read_csv(h22_run.OUT / "P1_TOCHKA.csv")
    p5 = pd.read_csv(h22_run.OUT / "P5_ZERNA.csv").set_index("seed")
    p2 = pd.read_csv(h22_run.OUT / "P2_SVODKA.csv")
    assert abs(v["point"] - p1[(p1["version"] == "UPR8.XG22.L6") & (p1["window"] == "osn")]["m17"].iloc[0]) < 1e-9
    assert all(abs(v[f"seed{s}"] - p5.loc[s, "m17_osn"]) < 1e-9 for s in (42, 43, 44))
    assert abs(v["hydr"] - p2[(p2["version"] == "UPR8.XG22.L6") & (p2["window"] == "osn")]["max"].iloc[0]) < 1e-9
    assert v["hydr"] > v["point"]  # HYDR — бумага с наименьшей потерей: без неё среднее выше


@NEED_L6
def test_values_mutants_are_caught(tmp_path) -> None:
    ref = h22_sverka.values("L6")
    for old, new in (('("HYDR",)', "()"), ("zip(D.seed_ids(key), D.seed_tables(fr))", "zip(reversed(D.seed_ids(key)), D.seed_tables(fr))"), ('C.m17_of(L["nowk"])', 'C.m17_of(L["osn"])')):
        mv = mutant(tmp_path, h22_sverka, old, new).values("L6")
        assert mv != ref


@pytest.mark.skipif(not have("T2FULL") or not have("T2UKv"), reason="нет рядов T2-FULL / T2U.Kv в текущем входе")
def test_prior_claims_reproduced_from_current_series() -> None:
    """Прежние числа (4 знака) воспроизводятся из рядов; 1,1031 > 1,100 у T2-FULL — а у L6 те же величины ниже цели."""
    full, kv, l6 = h22_sverka.values("T2FULL"), h22_sverka.values("T2UKv"), h22_sverka.values("L6")
    want = {"point": 1.0755, "hydr": 1.1031, "seed42": 1.0479, "seed43": 1.1063, "seed44": 1.0724, "nowk": 1.0959}
    assert {k: round(full[k], 4) for k in want} == want
    assert (round(kv["point"], 4), round(kv["hydr"], 4)) == (1.0750, 1.1028)
    for rid, claim, src, applies, key, qty, prior in h22_sverka.VALUE_ROWS:
        if prior is not None:
            assert h22_sverka.status(prior, {"T2FULL": full, "T2UKv": kv}[key][qty]) == "воспроизведено", rid
    assert all(l6[k] <= 1.100 for k in want)


@NEED_L6
def test_no_series_gives_absent_status_and_l6_tables_do_not_depend_on_old_versions(monkeypatch) -> None:
    """Нет рядов T2-FULL / T2U.Kv → values None → «ряда нет в копии»; таблицы L6 (П1–П6, вердикт) побитно те же, что записаны."""
    orig = D.frames_of

    def fake(key):
        if key in ("T2FULL", "T2UKv"):
            raise S.NoSeries("нет")
        return orig(key)

    monkeypatch.setattr(D, "frames_of", fake)
    assert h22_sverka.values("T2FULL") is None and h22_sverka.values("T2UKv") is None and h22_sverka.values("L6") is not None
    built = h22_run.build_all()
    s = built["SVERKA"]
    assert (s[s["prior"].notna() & s["version"].isin(["T2-FULL", "T2U.Kv"])]["status"] == "ряда нет в копии").all()
    for name in ("P1_TOCHKA", "P2_BEZ_BUMAGI", "P2_SVODKA", "P3_PO_GODAM", "P3_BEZ_GODA", "P4_BUTSTRAP", "P5_ZERNA", "P6_PO_BUMAGAM", "VERDIKT"):
        assert h22_run.csv_text(built[name]) == (h22_run.OUT / f"{name}.csv").read_text(encoding="utf-8"), name


@NEED_L6
def test_sverka_csv_has_no_missing_series_when_inputs_exist() -> None:
    """Записанная сверка: у каждого прежнего числа при наличии ряда в текущем входе есть пересчёт (не «ряда нет»)."""
    s = pd.read_csv(h22_run.OUT / "SVERKA.csv")
    for key in ("T2FULL", "T2UKv"):
        name = D.VERSIONS[key][0]
        absent = (s[(s["version"] == name) & s["prior"].notna()]["status"] == "ряда нет в копии").all()
        assert absent == (not have(key))
    assert C.GOAL == 1.1


def test_p2_deviation_row_takes_numbers_from_csv_and_catches_wrong_source(tmp_path) -> None:
    """Отступление (г) USTOJCHIVOST_H22.md (правка 04.12): порог П2 записан при известном прежнем «без HYDR» другой версии; числа — из `SVERKA.csv`, `VERDIKT.csv`, `P2_SVODKA.csv`.
    Независимая сверка: числа читаются из csv тестом отдельно; подмена прежнего числа доходит до текста; мутанты «число от другой версии (T2U.Kv)» и «выше ↔ не выше» ловятся; текст есть в записанном md."""
    from models_v2.gl3v.xgbfix import h22_doc, h22_doc4  # noqa: PLC0415
    T = h22_doc.load(h22_run.OUT)
    txt = h22_doc4.p2_text(T)
    s = pd.read_csv(h22_run.OUT / "SVERKA.csv")
    old = s[(s["id"] == "S5")].iloc[0]
    assert old["version"] == "T2-FULL" and old["quantity"] == "М17 full без HYDR"
    sv = pd.read_csv(h22_run.OUT / "P2_SVODKA.csv")
    mx = sv[(sv["version"] == "UPR8.XG22.L6") & (sv["window"] == "osn")].iloc[0]
    f4 = lambda x: f"{x:.4f}".replace(".", ",")  # noqa: E731
    assert f"«без HYDR {f4(old['prior'])}»" in txt and f"{f4(mx['max'])} ({mx['max_ticker']}" in txt and "T2-FULL" in txt and old["source"] in txt
    assert "значение выше порога 1,100" in txt and "то есть не выше порога" in txt and "1,1031" in txt
    assert txt in (h22_run.OUT / h22_run.MD).read_text(encoding="utf-8")
    T2 = {**T, "SVERKA": T["SVERKA"].copy()}
    T2["SVERKA"].loc[T2["SVERKA"]["id"] == "S5", "prior"] = 1.0900
    t2 = h22_doc4.p2_text(T2)
    assert "«без HYDR 1,0900»" in t2 and "значение не выше порога" in t2 and t2 != txt
    m = mutant(tmp_path, h22_doc4, '(s["version"] == "T2-FULL") & (s["applies_to"] == "T2-FULL")', '(s["version"] == "T2U.Kv") & (s["applies_to"] == "T2U.Kv")')
    assert "«без HYDR 1,1028»" in m.p2_text(T) and m.p2_text(T) != txt
    m = mutant(tmp_path, h22_doc4, 'rel = "выше" if float(old["prior"]) > thr else "не выше"', 'rel = "выше" if float(old["prior"]) < thr else "не выше"')
    assert m.p2_text(T) != txt
