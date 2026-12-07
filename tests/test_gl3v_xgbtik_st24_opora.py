"""Л15 (X-025): таблица «опора / итоговая версия / HAR-J» — известный ответ на синтетике, отказ при неоткрытой паре, сверка с источниками, мутанты `st24_opora`."""
from __future__ import annotations

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as HH

from models_v2.gl3v.xgbtik import sravn_core as C, sravn_data as D, st24_md as T, st24_opora as S

VERS = {1: ("S1", "T2c30"), 5: ("S5", "T2c30"), 22: ("S22", "T2a")}
TK = [f"T{k:02d}" for k in range(17)]
XG = {}  # (ступень, форма, h) -> (full, 2019)
for _h, (_s, _f) in VERS.items():
    XG[(S.OPORA, _f, _h)] = (1.0 + _h, 2.0 + _h)
    XG[(_s, _f, _h)] = (3.0 + _h, 4.0 + _h)
XG[(*S.SRAVN, 22)] = (5.0, 6.0)


def xgb(stupen, forma, h):
    return XG[(stupen, forma, h)]  # пары, которых нет в словаре, — KeyError: лишняя пара не запрашивается


def hj_frame(h):
    """HAR-J: у бумаги k потеря L = 0,1(k+1) + h/100 в окне; 2022 — на 1 выше (внутри full, вне dev); вне окон — потеря 100 (год 2016, цель после среза, rv = 0)."""
    rows = []
    for k, t in enumerate(TK):
        L = 0.1 * (k + 1) + h / 100
        for date, tp, rv, loss in (("2018-03-01", "2018-03-02", 1.0, L), ("2022-05-02", "2022-05-03", 1.0, L + 1.0), ("2016-12-30", "2017-01-02", 1.0, 100.0),
                                   ("2025-12-30", "2026-01-02", 1.0, 100.0), ("2019-04-01", "2019-04-02", 0.0, 100.0)):
            rows.append({"ticker": t, "date": pd.Timestamp(date), "tp": pd.Timestamp(tp), "rv": rv, "loss": loss})
    return pd.DataFrame(rows)


HJ_FULL = {h: 0.9 + h / 100 + 0.5 for h in (1, 5, 22)}  # среднее по бумагам (0,1(k+1)) = 0,9; 2022 даёт +0,5 к среднему бумаги


def t2019():
    return {h: {t: 0.3 + h / 1000 for t in TK} for h in (1, 5, 22)}


def rows_with(mod=S, **kw):
    args = dict(version=lambda h: VERS[h], opened=lambda s, f: None, xgb=xgb, harj=hj_frame, t2019=t2019)
    args.update(kw)
    return mod.build_rows(**args)


def get(rows, kind, h):
    return T.pick(rows, kind, h)


def test_known_answer_table():
    rows = rows_with()
    assert len(rows) == 3 * 3 + 1  # опора, итог, HAR-J на три горизонта + строка сравнения h22
    for h, (s, f) in VERS.items():
        assert (get(rows, "opora", h)["stupen"], get(rows, "opora", h)["forma"]) == (S.OPORA, f)  # форма опоры — форма версии горизонта
        assert (get(rows, "versiya", h)["full"], get(rows, "versiya", h)["t19"]) == (3.0 + h, 4.0 + h)
        assert (get(rows, "opora", h)["full"], get(rows, "opora", h)["t19"]) == (1.0 + h, 2.0 + h)
        assert get(rows, "harj", h)["full"] == pytest.approx(HJ_FULL[h])  # строгое окно: вне окон потеря 100 не входит
        assert get(rows, "harj", h)["t19"] == pytest.approx(0.3 + h / 1000)  # 2019 — отдельный прогон, не окно ряда
    assert get(rows, "sravn", 22)["stupen"] == "T19u25" and get(rows, "sravn", 1) is None and get(rows, "sravn", 5) is None


def test_harj_full_window_and_17_tickers():
    assert S.harj_full(hj_frame(5)) == pytest.approx(HJ_FULL[5])
    with pytest.raises(C.Refusal):  # не 17 бумаг — М17 не считается
        S.harj_full(hj_frame(5)[lambda d: d["ticker"] != TK[0]])


def test_unopened_pair_is_refused_before_reading():
    def opened(s, f):
        if s == S.OPORA and f == "T2a":
            raise C.Refusal("не открыта")

    seen = []
    with pytest.raises(C.Refusal):
        rows_with(opened=opened, xgb=lambda *a: seen.append(a) or xgb(*a))
    assert all(a[2] != 22 for a in seen)  # до горизонта с неоткрытой парой дошли, саму пару не читали


def test_real_check_opened_refuses_pair_absent_in_popytki(tmp_path, monkeypatch):
    p = tmp_path / "POPYTKI.csv"
    p.write_text("popytka;krug;stupen;forma;data_vremya;okna_otkryty;sha_vhodov;sha_koda;reshenie_vladeltsa\n1;1;S1;T2a;x;full 2017-2025; 2019;a;b;c\n", encoding="utf-8")
    monkeypatch.setattr(D, "POPYTKI", p)
    with pytest.raises(C.Refusal):
        rows_with(opened=D.check_opened)  # пары T18gp_0 в файле нет


def test_cross_check_known_and_mismatch(tmp_path):
    rows = rows_with()
    st = tmp_path / "STUPENI.csv"
    head = "stupen;forma;h;M17_full;M17_2019\n"
    good = "".join(f"{r['stupen']};{r['forma']};{r['h']};{T.f4(r['full'])};{T.f4(r['t19'])}\n" for r in rows if r["kind"] != "harj" and r["h"] != 1)
    vy = tmp_path / "VYBOR.csv"
    vy.write_text("kartina;h;stupen;forma;M17_full;M17_2019\nA;1;S1;T2c30;4,0000;5,0000\n", encoding="utf-8")
    st.write_text(head + good, encoding="utf-8")
    assert len(S.cross_check(rows, st, vy)) == 6
    st.write_text(head + good.replace("5,0000;6,0000", "5,0000;6,0001", 1), encoding="utf-8")  # одно число расходится в четвёртом знаке
    with pytest.raises(C.Refusal):
        S.cross_check(rows, st, vy)
    st.write_text(head + good, encoding="utf-8")
    vy.write_text("kartina;h;stupen;forma;M17_full;M17_2019\nA;1;S1;T2c30;4,0000;5,0001\n", encoding="utf-8")  # h1 из svodka расходится
    with pytest.raises(C.Refusal):
        S.cross_check(rows, st, vy)


def test_md_width_csv_roundtrip_and_dash():
    rows = rows_with()
    md = T.md_text(rows, "статус", "источник")
    assert all(len(x) <= T.WIDTH for x in md.splitlines() if x.startswith("|"))
    assert "| строка сравнения | — | — | 5,0000 |" in md and "| HAR-J K11.Jl15 | 1,4100 | 1,4500 | 1,6200 |" in md
    back = T.parse_csv(T.csv_text(rows))
    assert get(back, "opora", 5)["full"] == 6.0 and get(back, "harj", 22)["t19"] == pytest.approx(0.322) and T.csv_text(back) == T.csv_text(rows)


def test_wide_table_is_refused():
    with pytest.raises(ValueError):
        T.md_table(["x" * 70], [["1"]])


MUT = [("harj_t19(t19, h)", "harj_full(harj(h))"),  # 2019 HAR-J берётся из общего ряда вместо отдельного прогона
       ('("opora", (OPORA, ver[1]))', '("opora", (OPORA, "T2a"))'),  # форма опоры не та, что у версии
       ('C.mask(S, "full")', 'C.mask(S, "dev")'),  # окно HAR-J full — окно dev
       ("opened(*pair)\n", "")]  # проверка «пара открыта» снята


@pytest.mark.parametrize("old,new", MUT)
def test_mutants_are_caught(tmp_path, old, new):
    mod = HH.mod(HH.mutant(tmp_path, "st24_opora.py", old, new), "st24_opora")
    refused = []

    def opened(s, f):
        refused.append((s, f))
        raise C.Refusal("нет")

    def failing():
        try:
            rows = rows_with(mod)
            assert get(rows, "harj", 5)["t19"] == pytest.approx(0.305)
            assert get(rows, "harj", 5)["full"] == pytest.approx(HJ_FULL[5])
            assert get(rows, "opora", 22)["forma"] == "T2a" and get(rows, "opora", 5)["forma"] == "T2c30" and get(rows, "opora", 1)["forma"] == "T2c30"
            with pytest.raises(C.Refusal):
                rows_with(mod, opened=opened)
        except (AssertionError, KeyError, pytest.fail.Exception):
            return True
        return False

    assert failing()


def test_mutant_base_passes_same_checks(tmp_path):
    """Контроль: те же проверки на неизменной копии проходят (мутанты падают из-за мутации, не из-за теста)."""
    mod = HH.mod(HH.mutant(tmp_path, "st24_opora.py", "OPORA = ", "OPORA = "), "st24_opora")
    rows = rows_with(mod)
    assert get(rows, "harj", 5)["t19"] == pytest.approx(0.305) and get(rows, "harj", 5)["full"] == pytest.approx(HJ_FULL[5])
