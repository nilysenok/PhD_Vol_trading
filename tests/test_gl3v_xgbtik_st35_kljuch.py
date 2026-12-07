"""st35 (К11-Л2), Д5: ключ ячейки включает sha файла ряда СВОЕЙ опоры и горизонта — подмена ряда при том же остальном даёт промах кэша; ступень опоры A читает ряд опоры A, а не B; у производных ключ зависит ещё от
источника, доли и правила выходных. Реестр: имена, горизонты, источники, регистрация и снятие. Мутанты (пойманы): ключ без sha ряда; ступень на опоре A читает ряд опоры B; производная без ключа источника."""
from __future__ import annotations

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
from test_gl3v_xgbtik_st35_helpers import reg, world  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import consts, st29_stages as S29, st32_stages as S32, st35_opora as OP, st35_run as RUN, st35_stages as S, store

H5, YEAR = 5, 2019
A, B = "lpc62g", "lpc62k"


def ctx(a="a" * 64, b="b" * 64) -> dict:
    return {"matrix": "m", "grid": "g", "code": "c", "cols": ["f0"], "opora": {f"{o}_h{h}": s for o, s in ((A, a), (B, b)) for h in (1, 5, 22)}}


def put_source(root, stage: str, tickers, key="k0") -> None:
    for t in tickers:
        store.save(pd.DataFrame({"ticker": [t], "date": [pd.Timestamp("2019-01-09")], "yhat": [0.0]}), {"stage": stage, "ticker": t, "h": H5, "year": YEAR}, f"{key}-{t}", root)


def test_key_misses_when_opora_series_replaced(tmp_path, reg):  # noqa: F811  (ключи деревьев и нулевой ступени читает реестр круга 10 — нужна регистрация)
    k0, k1 = S.key(ctx(), f"T28{A}_0", "AAA", H5, YEAR, tmp_path), S.key(ctx(a="c" * 64), f"T28{A}_0", "AAA", H5, YEAR, tmp_path)
    assert k0 and k1 and k0 != k1
    store.save(pd.DataFrame({"ticker": ["AAA"], "date": [pd.Timestamp("2019-01-09")], "yhat": [0.0]}), {"stage": f"T28{A}_0", "ticker": "AAA", "h": H5, "year": YEAR}, k0, tmp_path)
    assert store.is_done(f"T28{A}_0", "AAA", H5, YEAR, k0, tmp_path) and not store.is_done(f"T28{A}_0", "AAA", H5, YEAR, k1, tmp_path)


def test_derived_key_misses_when_series_or_source_replaced(tmp_path):
    put_source(tmp_path, S.tree_stage(A, "b"), ["AAA"])
    st = f"T28{A}b25"
    k0 = S.key(ctx(), st, "AAA", H5, YEAR, tmp_path)
    assert k0 and S.key(ctx(a="c" * 64), st, "AAA", H5, YEAR, tmp_path) != k0  # подмена ряда опоры
    put_source(tmp_path, S.tree_stage(A, "b"), ["AAA"], key="k1")
    assert S.key(ctx(), st, "AAA", H5, YEAR, tmp_path) != k0  # подмена ячейки источника
    assert S.key(ctx(), f"T28{A}b50", "AAA", H5, YEAR, tmp_path) != S.key(ctx(), st, "AAA", H5, YEAR, tmp_path)  # доля — в ключе


def test_common_derived_key_needs_all_17_sources_and_changes_with_any(tmp_path):
    from models_v2.gl3v.common import data
    ts = list(data.TICKERS)
    st = f"T28{A}v25"
    put_source(tmp_path, S.tree_stage(A, "v"), ts[:-1])
    assert S.key(ctx(), st, ts[0], H5, YEAR, tmp_path) is None  # у одной бумаги источник не готов
    put_source(tmp_path, S.tree_stage(A, "v"), ts)
    k0 = S.key(ctx(), st, ts[0], H5, YEAR, tmp_path)
    assert k0
    put_source(tmp_path, S.tree_stage(A, "v"), ts[-1:], key="k9")
    assert S.key(ctx(), st, ts[0], H5, YEAR, tmp_path) != k0  # сменился источник ДРУГОЙ бумаги — общие деревья обучены иначе


def test_key_depends_only_on_own_opora_and_horizon(tmp_path, reg):  # noqa: F811
    base = S.key(ctx(), f"T28{B}_0", "AAA", H5, YEAR, tmp_path)
    assert S.key(ctx(a="z" * 64), f"T28{B}_0", "AAA", H5, YEAR, tmp_path) == base  # чужая опора ключ не меняет
    assert S.key(ctx(b="z" * 64), f"T28{B}_0", "AAA", H5, YEAR, tmp_path) != base
    c = ctx()
    c["opora"][f"{B}_h22"] = "z" * 64
    assert S.key(c, f"T28{B}_0", "AAA", H5, YEAR, tmp_path) == base and S.key(c, f"T28{B}_0", "AAA", 22, YEAR, tmp_path) != S.key(ctx(), f"T28{B}_0", "AAA", 22, YEAR, tmp_path)


def test_mutant_key_without_opora_sha_is_caught(tmp_path):
    put_source(tmp_path, S.tree_stage(A, "b"), ["AAA"])
    pkg = H.mutant(tmp_path, "st35_stages.py", '"opora_sha": ctx["opora"][f"{sp[\'o\']}_h{h}"], ', "")
    m = H.mod(pkg, "st35_stages")
    st = f"T28{A}b25"
    assert m.key(ctx(), st, "AAA", H5, YEAR, tmp_path) == m.key(ctx(a="c" * 64), st, "AAA", H5, YEAR, tmp_path)  # мутант не различает ряды…
    assert S.key(ctx(), st, "AAA", H5, YEAR, tmp_path) != S.key(ctx(a="c" * 64), st, "AAA", H5, YEAR, tmp_path)  # …боевой различает


def test_mutant_stage_on_opora_A_reads_series_of_B_is_caught(tmp_path):
    put_source(tmp_path, S.tree_stage(A, "b"), ["AAA"])
    pkg = H.mutant(tmp_path, "st35_stages.py", "ctx[\"opora\"][f\"{sp['o']}_h{h}\"]", f'ctx["opora"]["{B}_h{{h}}".format(h=h)]')
    m = H.mod(pkg, "st35_stages")
    st = f"T28{A}b25"
    assert m.key(ctx(), st, "AAA", H5, YEAR, tmp_path) == m.key(ctx(a="c" * 64), st, "AAA", H5, YEAR, tmp_path)  # мутант: ключ ступени A не зависит от ряда A…
    assert S.key(ctx(), st, "AAA", H5, YEAR, tmp_path) != S.key(ctx(a="c" * 64), st, "AAA", H5, YEAR, tmp_path)  # …боевой — зависит


def test_mutant_derived_key_without_source_is_caught(tmp_path):
    put_source(tmp_path, S.tree_stage(A, "b"), ["AAA"])
    m = H.mod(H.mutant(tmp_path, "st35_stages.py", '"source_key": sk, ', ""), "st35_stages")
    st = f"T28{A}b25"
    k0m = m.key(ctx(), st, "AAA", H5, YEAR, tmp_path)
    k0 = S.key(ctx(), st, "AAA", H5, YEAR, tmp_path)
    put_source(tmp_path, S.tree_stage(A, "b"), ["AAA"], key="k1")
    assert m.key(ctx(), st, "AAA", H5, YEAR, tmp_path) == k0m and S.key(ctx(), st, "AAA", H5, YEAR, tmp_path) != k0


def test_run_reads_series_named_by_the_stage_not_another(monkeypatch):
    """Задание счёта ступени опоры A просит у `prepare` ряд A (а не другой): имена запросов — по ступеням."""
    asked = []
    monkeypatch.setattr(RUN.OP, "prepare", lambda panel, comps, name, h, root=None: asked.append((name, h)) or (name, h))
    monkeypatch.setattr(RUN, "_W", {"panel": None, "comps": None, "full": {}})
    assert RUN.full_of(f"T12_28{A}vt", 22) == (A, 22) and RUN.full_of("T28st_0", 5) == ("st", 5) and RUN.full_of(f"T28{A}b25", 5) == (A, 5)
    assert asked == [(A, 22), ("st", 5), (A, 5)]


def test_unready_inputs_give_no_key(tmp_path, reg):  # noqa: F811
    assert S.key(ctx(), f"T28{A}b25", "AAA", H5, YEAR, tmp_path) is None  # источник (T12_28…bt) не готов
    assert S.key(ctx(), f"T12_28{A}vt", "AAA", H5, 2018, tmp_path) is None  # нет total_gain якоря Y−1
    with pytest.raises(KeyError):
        S.key(ctx(), "T27lp62g_0", "AAA", H5, YEAR, tmp_path)  # ступень круга 10 — не из st35


def test_registry_names_horizons_sources():
    assert [s for s in S.ST35 if s.endswith("_0")] == [f"T28{o}_0" for o in OP.NAMES] and len(OP.NAMES) == 8 and len(OP.TREES) == 7 and "lpceg" not in OP.TREES
    for o in OP.TREES:
        for fam in "vb":
            names = [f"T28{o}{fam}{u}" for u in (25, 50, 75, 100)]
            assert names == S.family_names(o, fam) and all(S.ST35[n]["hs"] == (1, 5, 22) and S.ST35[n]["source"] == S.tree_stage(o, fam) and S.ST35[n]["kind"] == "d" for n in names)
    assert S.ST35["T28lpc62gbt_5"]["hs"] == S.ST35["T12_28lpc62gvt"]["hs"] == (1, 5, 22) and S.ST35["T12_28lpc62gbt"]["source"] == "T28lpc62gbt_5" and S.ST35["T12_28lpc62gvt"]["source"] == "T28lpc62gvt_5"
    assert S.tree_stage("st", "v") == "T12_27stv100" and S.tree_stage("st", "b") == "T12_27st12" and not [s for s in S.ST35 if s.startswith("T28st") and "t_5" in s]  # у st деревья — готовые круга 10
    assert S.stages_of_opora("lpceg") == ["T28lpceg_0"] and S.stages_of_opora("st", False) == ["T28st_0"] and len(S.stages_of_opora("lpc62g")) == 13
    assert S.opora_of("T28lpc62gv75") == "lpc62g" and S.family("T28lpc62gb50")[0] == "T28lpc62gb25" and S.family_key("T28lpc62gv25") == S.family_key("T28lpc62gv100") != S.family_key("T28lpc62gb25")


def test_register_adds_stages_and_unregister_restores(reg):
    assert set(S.ST35) <= set(S29.ST29) and set(S.ST35) <= set(consts.STAGES) and "T28p1_0" in S.ST35  # опора-замена из фикстуры
    assert S29.ST29["T28lpc62gbt_5"] == {"kind": "tune", "s": "lpc62g", "z": "l", "source": None, "hs": (1, 5, 22)} and S29.link_of("T28st_0") == "l" and S29.link_of("T28lpc62gv25") == "l"
    assert "T28lpc62gv25" not in S32.ST32 and "T28lpc62gbt_5" in S32.ST32  # производные в реестр круга 10 не входят: считаются не его ячейками
    S.unregister()
    assert not (set(S.ST35) & set(S29.ST29)) and not (set(S.ST35) & set(consts.STAGES)) and "T27lp62g_0" in S29.ST29 and "T28p1_0" not in S.ST35
