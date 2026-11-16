"""W6_DX (Ж-283, 5а): `w6dx_doc.render` — отчёт только из таблиц (№ 125, 151, 158). Известный ответ: render(таблицы из CSV) = боевой REPORT.md; подстановка в таблицу значения-метки обязана появиться в тексте (иначе число вписано);
формулировки п. 1 блока Ж-283 («прошли B8», «номинально лучше обоих бустингов на 10 % / 5 %», «подтверждения нет», «Подтверждено») — только при выполнении условий (Δ < 0, p скорр. < 0,05, p SPA). Мутанты — копии `w6dx_doc.py` в tmp_path."""
from __future__ import annotations

import pytest

import test_s18_w6dx_ver as V
import test_s18_wr_ver as R
from models_v2.s18 import w6dx as WD
from models_v2.s18 import w6dx_doc as DOC

Q1, Q2, HR = ("W6-Q1",), ("W6-Q2",), ("W6-Q2", "W7-Q2L")


def tabs() -> dict:
    return {t: V.csvx(t).copy() for t in WD.TABS}


def put(tb, table, key: dict, **kv):
    df = tb[table]
    m = df[list(key)].eq(list(key.values())).all(axis=1)
    assert m.sum() == 1, (table, key)
    for k, v in kv.items():
        if isinstance(v, float) and df[k].dtype.kind == "i":
            df[k] = df[k].astype(float)
        df.loc[m, k] = v
    return tb


def text(tb, ready=True, admitted=True) -> str:
    return DOC.render(tb, ready, admitted)


def cell(s, b, **kv):
    return dict(series=s, base=b, **kv)


def d_real(m, mp, tmp):
    rep = m.render(tabs(), True, True)
    assert rep == WD.IO.file_body(V.DXD / "REPORT.md"), "render(CSV-таблицы) ≠ боевой REPORT.md"
    for s in ("Q1 номинально лучше обоих бустингов на уровне 10 %", "Q2 номинально лучше обоих бустингов на уровне 5 %", "Q1 и Q2 прошли B8", "После действующей поправки на поиск подтверждения нет", "**независимая проверка на новых данных.** Не проводилась."):
        assert s in rep, "нет формулировки: " + s
    assert "Подтверждено" not in rep and all("Q1 против S-RCK" in ln for ln in rep.splitlines() if "99,7" in ln), "99,7 % — только Q1 против S-RCK; «Подтверждено» нигде"
    pos = [rep.index("%d. **%s" % (i + 1, t)) for i, t in enumerate(DOC.LEVELS)]
    assert pos == sorted(pos), "пять уровней не по порядку"


SENT = [("DX_TABLE", cell("W6-Q1", "K2"), "delta_pct", -7.7791, "лучше XGBoost на 7,78 %"), ("DX_TABLE", cell("W6-Q2", "K3"), "p_dm", 0.0123, "0,0123"), ("DX_TABLE", cell(*HR), "delta_pct", -8.883, "-8,883"),
        ("DX_TABLE", cell(*HR), "p_spa_c", 0.0456, "0,0456"), ("DX_TABLE", cell(*HR), "p_adj", 0.0321, "0,0321"), ("DX_TABLE", cell(*HR), "lo90", -3.333, "-3,333"),
        ("DX_TABLE", cell("W6-Q1", "S-RCK"), "qlike_h", 0.123456, "0,123456"), ("DX_TABLE", cell("W6-Q1", "S-RCK"), "p_boot", 0.4321, "0,4321"),
        ("DX_DAY", cell("W6-Q1", "S-RCK"), "day_share", 0.4321, "Доля дня у Q1 против S-RCK — 43,2 %"), ("DX_DAY", cell("W6-Q2", "K3"), "delta_wo_pct", -6.543, "-6,543"), ("DX_DAY", cell("W6-Q2", "K3"), "p_dm_wo", 0.7777, "0,7777"),
        ("DX_YEARS", cell("W6-Q1", "K2", kind="period", period="2022"), "delta_pct", -12.34, "-12,34"), ("DX_DIST", cell("W6-Q1", "K2", scope="all"), "wins", 777, "777 /"),
        ("DX_DIST", cell("W6-Q1", "K2", scope="all"), "best22_pp", -9.87, "-9,87"), ("DX_DIST", cell("W6-Q1", "K2", scope="active"), "worst22_pp", 6.54, "6,54")]


def d_numbers_from_tables(m, mp, tmp):
    base = m.render(tabs(), True, True)
    for table, key, col, val, exp in SENT:
        assert exp not in base, "метка %s есть в исходном тексте" % exp
        assert exp in m.render(put(tabs(), table, key, **{col: val}), True, True), "число %s (%s.%s) не из таблицы — вписано в код отчёта" % (exp, table, col)


def d_conditions(m, mp, tmp):
    r = m.render(put(put(tabs(), "DX_TABLE", cell("W6-Q1", "K2"), delta_pct=1.0, p_dm=0.01), "DX_TABLE", cell("W6-Q1", "K3"), delta_pct=-3.0, p_dm=0.001), True, True)
    assert "Q1 номинально лучше обоих бустингов на уровне 10 % не показано" in r and "НЕ лучше XGBoost" in r, "Δ ≥ 0 не должна давать «номинально лучше»"
    r = m.render(put(put(tabs(), "DX_TABLE", cell("W6-Q1", "K2"), p_dm=0.004), "DX_TABLE", cell("W6-Q1", "K3"), p_dm=0.003), True, True)
    assert "Q1 номинально лучше обоих бустингов на уровне 1 %" in r, "оба p < 0,01 → уровень 1 %"
    conf = "Подтверждено (Δ < 0 и p скорректированное < 0,05)"
    for pa, dl, vd, want in ((0.03, -3.0, "", True), (0.06, -3.0, "", False), (0.03, 1.0, "", False)):
        assert (conf in m.render(put(tabs(), "DX_TABLE", cell("W6-Q1", "K3"), p_adj=pa, delta_pct=dl, verdict=vd), True, True)) is want, "подтверждение: p_adj %s Δ %s" % (pa, dl)
    for vd, want in (("Q2 численно лучше Q2L; не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)", False), ("Q2 лучше Q2L; подтверждено (p Холма N < 0,05 и p SPA < 0,05)", True)):
        assert (conf in m.render(put(tabs(), "DX_TABLE", cell(*HR), p_adj=0.01, delta_pct=-1.0, verdict=vd), True, True)) is want, "H-R1: вердикт SPA %s" % vd
    r = m.render(tabs(), True, False)
    assert "Q1 и Q2 прошли B8" not in r and "НЕ подтверждён" in r, "без admitted «прошли B8» не пишется"
    nt = tabs()
    for k, df in nt.items():
        nt[k] = df[(df["series"] != "W7-Q2L") & (df["base"] != "W7-Q2L")].reset_index(drop=True)
    r = m.render(nt, False, True)
    assert "Q2 против Q2L: ряд без квадратов для Q2 не считался" in r and "Q2 против Q2L: Δ" not in r, "без Q2L строка вклада квадратов не строится"


HONEST = (d_real, d_numbers_from_tables, d_conditions)
MUT = {
    "z01_chislo_vpisano_v_kod": ([("f(abs(r.delta_pct), 2)", '"3,14"')], [d_numbers_from_tables]),
    "z02_znak_delta_ne_uchten_v_nominalnom": ([("all(r.delta_pct < 0 and r.p_dm < a for r, _ in rs)", "all(r.p_dm < a for r, _ in rs)")], [d_conditions]),
    "z03_porog_podtverzhdeniya_0_5": (([('(t["p_adj"] < 0.05)', '(t["p_adj"] < 0.5)')]), [d_conditions]),
    "z04_podtverzhdeno_bez_znaka_delta": ([('(t["delta_pct"] < 0) & ', "")], [d_conditions]),
    "z05_podtverzhdeno_bez_SPA": ([('~t["verdict"].fillna("").str.contains("не подтверждено")', '(t["p_adj"] >= 0)')], [d_conditions]),
    "z06_99_7_dlya_Q2": ([('(d["series"] == "W6-Q1") & (d["base"] == "S-RCK")].iloc[0]', '(d["series"] == "W6-Q2") & (d["base"] == "S-RCK")].iloc[0]')], [d_numbers_from_tables]),
    "z07_admitted_ignoriruetsya": ([("if admitted else", "if True else")], [d_conditions]),
    "z08_kvadraty_Q2_ne_Q2L": ([('("W6-Q2", "W7-Q2L", "Q2 против Q2L")', '("W6-Q2", "W6-Q1L", "Q2 против Q2L")')], [d_numbers_from_tables]),
    "z09_uroven_5_proveden": ([('"5. **%s.** Не проводилась.\\n"', '"5. **%s.** Проведена.\\n"')], [d_real]),
    "z10_poryadok_urovnej_znachimosti": ([("for a in (0.01, 0.05, 0.10)", "for a in (0.10, 0.05, 0.01)")], [d_real]),
    "z11_p_SPA_vpisano": ([("f(r.p_spa_c, 4)", '"0,1395"')], [d_numbers_from_tables]),
    "z12_delta_bez_dnya_vpisano": ([("f(r.delta_wo_pct, 3)", '"-0,004"')], [d_numbers_from_tables]),
    "z13_god_po_vkladu_a_ne_delta": ([('.at[p, "delta_pct"], 2)', '.at[p, "contrib_pp"], 2)')], [d_numbers_from_tables]),
}


@pytest.mark.parametrize("fn", HONEST, ids=lambda f: f.__name__)
def test_honest(fn, monkeypatch, tmp_path):
    fn(DOC, monkeypatch, tmp_path)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_mutant_caught(k, monkeypatch, tmp_path):
    edits, checks = MUT[k]
    m = R.load_mut("models_v2/s18/w6dx_doc.py", edits, tmp_path, "doc")
    why = None
    for c in checks:
        try:
            c(m, monkeypatch, tmp_path)
        except (AssertionError, SystemExit) as e:
            why = "%s: %s" % (c.__name__, str(e)[:100])
            break
    print("ПОЙМАН", k, why)
    assert why, "мутант %s не пойман проверками %s" % (k, [c.__name__ for c in checks])
