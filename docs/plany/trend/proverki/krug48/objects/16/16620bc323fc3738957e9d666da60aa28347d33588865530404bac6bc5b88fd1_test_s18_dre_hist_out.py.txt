"""Тестировщик HT, G5: отчёт и CSV генерируются из таблиц — каждое число отчёта равно значению таблицы (своё форматирование), подмена числа в таблице меняет отчёт, шапка.
Мутанты: число в отчёте подменено/вписано, перепутана колонка, потерян шапочный sha."""
import hashlib
import re

import numpy as np
import pandas as pd
import pytest

import s18_dre_helpers as X

H, HM = X.HT, X.HM


def n(x, d=3):
    return ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")


def p(x):
    return ("%.4f" % x).replace(".", ",")


def line(md: str, start: str) -> list:
    hit = [s for s in md.splitlines() if s.startswith(start)]
    assert len(hit) == 1, (start, len(hit))
    return [c.strip() for c in hit[0].strip("|").split(" | ")]


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    return X.build_res(tmp_path_factory.mktemp("res"))


@pytest.fixture(scope="module")
def tx(res):
    return HM.texts(res)


def test_four_files_named(tx):
    assert sorted(tx) == ["DRE_HIST.md", "DRE_HIST_T1.csv", "DRE_HIST_T2.csv", "DRE_HIST_T3.csv"]


def test_table1_cells_equal_table_values(res, tx):
    for o in res["t1"].itertuples():
        c = line(tx["DRE_HIST.md"], "| %s | %s |" % (o.base, n(o.qlike_dre, 6)))
        assert c == [o.base, n(o.qlike_dre, 6), n(o.qlike_base, 6), n(o.delta_abs, 6), n(o.delta_pct), "[%s; %s]" % (n(o.lo90_pct), n(o.hi90_pct)), p(o.p_dm), p(o.p_boot), p(o.p_holm5), p(o.p_N)]


def test_additions_table_and_reading_lines(res, tx):
    md, t1 = tx["DRE_HIST.md"], res["t1"].set_index("base")
    for b in ("K2", "K3"):
        assert line(md, "| %s | %s |" % (b, n(t1.loc[b, "A_pp"]))) == [b, n(t1.loc[b, "A_pp"]), "[%s; %s]" % (n(t1.loc[b, "A_lo90"]), n(t1.loc[b, "A_hi90"]))]
    for b in H.PAIRS:
        t2, o = res["t2"], t1.loc[b]
        s = [x for x in md.splitlines() if x.startswith("- **DRe против %s:**" % b)]
        assert len(s) == 1
        d, nd = t2[(t2["base"] == b) & (t2["item"] == "day")].iloc[0], t2[(t2["base"] == b) & (t2["item"] == "no_day")].iloc[0]
        for frag in ("Δ = %s %%" % n(o["delta_pct"]), "p DM = %s" % p(o["p_dm"]), "Вклад 24.02.2022: %s п.п." % n(d["contrib_pp"], 4), "(%s QLIKE" % n(d["contrib_abs"], 6),
                     "Без этой даты: Δ = %s %% [%s; %s]" % (n(nd["delta_pct"]), n(nd["lo90_pct"]), n(nd["hi90_pct"])), "Холм-5 %s" % p(o["p_holm5"]), "по N = %d %s" % (o["N"], p(o["p_N"]))):
            assert frag in s[0], frag


def test_table2_year_rows_and_day_row(res, tx):
    md = tx["DRE_HIST.md"]
    for b in H.PAIRS:
        d = res["t2"][res["t2"]["base"] == b]
        sec = md.split("#### DRe против %s" % b)[1].split("####")[0].split("Активная дата")[0]
        for o in d[d["item"] == "period"].itertuples():
            assert "| %s | %d | %d | %s | %s | %s |" % (o.key, o.n, o.active_n, n(o.delta_pct), n(o.contrib_pp, 4), n(o.contrib_abs, 6)) in sec
        o = d[d["item"] == "day"].iloc[0]
        assert "| day | 2022-02-24 | %d | %d | %s | — | — | %s | %s |" % (o["n"], o["active_n"], "—", n(o["contrib_pp"], 4), n(o["contrib_abs"], 6)) in sec


def test_table3_rows(res, tx):
    for _, o in res["t3"].iterrows():
        c = line(tx["DRE_HIST.md"], "| %s | %s |" % (o["pair"], o["sample"]))
        assert c[2:9] == [str(o["n"]), n(o["delta_pct_obs"]), n(o["sd_d"], 5), n(o["se_hac"], 6), n(o["rho1"]), n(o["n_eff"], 0), n(o["halfwidth90_pct"])]
        assert [int(re.sub(r"\D", "", x)) for x in c[9:]] == [int(o["n_req_%g" % h]) for h in H.TARGETS]


def test_csv_equal_tables_and_header(res, tx):
    for name, key in HM.CSV.items():
        txt = tx[name]
        head = txt.splitlines()[:3]
        assert "посчитано по сохранённым рядам, исследовательское, на изученной истории" in head[0] and head[1].startswith("# код sha256: ") and head[2].startswith("# входы sha256: ")
        back = pd.read_csv(__import__("io").StringIO(txt), comment="#")
        a = res[key]
        for col in a.columns:
            if a[col].dtype.kind == "f":
                assert np.allclose(back[col], a[col], rtol=1e-11, atol=1e-12, equal_nan=True), (name, col)
            else:
                assert list(back[col].fillna("")) == list(a[col].fillna("")), (name, col)
    assert "a.parquet=abc" in tx["DRE_HIST_T1.csv"] and "REG.json=def" in tx["DRE_HIST_T1.csv"] and "N из S.W15.DR.registered: 1091" in tx["DRE_HIST_T1.csv"]


def test_header_code_sha_is_sha_of_own_files(tx):
    from pathlib import Path
    h = hashlib.sha256()
    for f in HM.OWN:
        h.update((X.ROOT / "models_v2/s18" / f).read_bytes())
    assert "# код sha256: %s;" % h.hexdigest() in tx["DRE_HIST_T1.csv"] and "Статус: посчитано по сохранённым рядам, исследовательское" in tx["DRE_HIST.md"]
    assert HM.OWN == ("dre_hist.py", "dre_hist_t.py", "dre_hist_tie.py", "dre_hist_adm.py", "dre_hist_md.py") and all((Path(X.ROOT) / "models_v2/s18" / f).exists() for f in HM.OWN)


def test_report_header_has_all_input_and_source_shas(res, tx):
    md = tx["DRE_HIST.md"]
    for f in X.AD.FILES:
        assert "%s=%s" % (f.rsplit("/", 1)[1], hashlib.sha256((res["root"] / f).read_bytes()).hexdigest()) in md


@pytest.mark.parametrize("tab,col", [("t1", "delta_pct"), ("t1", "qlike_dre"), ("t1", "p_dm"), ("t1", "p_holm5"), ("t1", "A_pp"), ("t1", "lo90_pct"), ("t2", "contrib_pp"), ("t2", "delta_pct"),
                                      ("t2", "contrib_abs"), ("t2", "active_n"), ("t3", "n_eff"), ("t3", "se_hac"), ("t3", "n_req_0.885")])
def test_every_report_number_flows_from_tables(res, tx, tab, col):
    """Подмена значения в таблице обязана менять отчёт (числа не вписаны руками)."""
    r2 = dict(res, **{tab: res[tab].copy()})
    r2[tab][col] = r2[tab][col] * 1.37 + 0.011
    assert HM.texts(r2)["DRE_HIST.md"] != tx["DRE_HIST.md"] and HM.texts(r2)[{"t1": "DRE_HIST_T1.csv", "t2": "DRE_HIST_T2.csv", "t3": "DRE_HIST_T3.csv"}[tab]] != tx[{"t1": "DRE_HIST_T1.csv", "t2": "DRE_HIST_T2.csv", "t3": "DRE_HIST_T3.csv"}[tab]]


def test_program_n_is_a_parameter_not_a_constant_in_text(res, tmp_path):
    ls, tp, act = X.syn(9)
    r7 = dict(res, N=7, t1=H.t1(ls, tp, 7))
    t = HM.texts(r7)
    body = t["DRE_HIST.md"].split("## Оговорки")[0]
    assert "n = 7" in body and "по N = 7 " in body and "N из S.W15.DR.registered: 7" in t["DRE_HIST_T1.csv"] and "1091" not in body + t["DRE_HIST_T1.csv"].split("входы")[0]


def test_caveats_do_not_hardcode_program_n(res):
    ls, tp, act = X.syn(9)
    assert "1091" not in HM.texts(dict(res, N=7, t1=H.t1(ls, tp, 7)))["DRE_HIST.md"]


def test_caveats_do_not_hardcode_min_pool_and_t2_keys(res, monkeypatch):
    """«до включения (N дат)» берётся из RW.MIN_POOL, ключи T2 — str(n) от числа дат, не литералы 630 / 2198 / 2197."""
    from models_v2.s18 import r_walk

    monkeypatch.setattr(r_walk, "MIN_POOL", 17)
    md = HM.texts(res)["DRE_HIST.md"]
    assert "до включения (17 дат)" in md and "630" not in md
    keys = set(res["t2"]["key"])
    n_all = int(res["t2"][res["t2"]["item"] == "all"]["key"].iloc[0])
    assert n_all != 2198 and str(n_all - 1) in keys and "2197" not in keys


def test_ties_and_admission_lines_are_embedded_verbatim(res, tx):
    md = tx["DRE_HIST.md"]
    assert "- сверка один" in md and "- сверка два" in md and "### Раздел допуска" in md and "- строка допуска" in md


def test_report_free_of_nan_and_has_no_stray_numbers_for_unknown_family(res, tx):
    assert "nan" not in tx["DRE_HIST.md"].lower() and "Семейства поправок: (а) %s" % H.FAM_A in tx["DRE_HIST.md"] and "(б) %s" % (H.FAM_B % 1091) in tx["DRE_HIST.md"]
