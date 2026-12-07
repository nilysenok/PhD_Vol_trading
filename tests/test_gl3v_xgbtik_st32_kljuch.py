"""st32 (К10-Л2), Д5: ключ ячейки включает sha файла ряда СВОЕЙ опоры и горизонта — подмена ряда при том же остальном даёт промах кэша; ступень опоры A читает ряд опоры A, а не B.
Реестр ступеней: имена, горизонты, источники, регистрация в реестре круга 9 и её снятие. Запуск: имя выбранной опоры из `OPORY_K10_dev.csv`. Мутанты: ключ без sha ряда; ступень на опоре A читает ряд опоры B."""
from __future__ import annotations

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
from test_gl3v_xgbtik_st32_helpers import STAGE, reg, world  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import consts, st29_stages as S29, st32_opora as OP, st32_run as RUN, st32_stages as S, store

H5, YEAR = 5, 2019


def ctx(a="a" * 64, b="b" * 64) -> dict:
    return {"matrix": "m", "grid": "g", "code": "c", "cols": ["f0"], "opora": {f"{o}_h{h}": s for o, s in (("lp62g", a), ("lp62k", b)) for h in (1, 5, 22)}}


def test_key_misses_when_opora_series_replaced(tmp_path):
    k0, k1 = S.key(ctx(), "T27lp62g_0", "AAA", H5, YEAR, tmp_path), S.key(ctx(a="c" * 64), "T27lp62g_0", "AAA", H5, YEAR, tmp_path)
    assert k0 and k1 and k0 != k1
    rows = pd.DataFrame({"ticker": ["AAA"], "date": [pd.Timestamp("2019-01-09")], "yhat": [0.0]})
    store.save(rows, {"stage": "T27lp62g_0", "ticker": "AAA", "h": H5, "year": YEAR}, k0, tmp_path)
    assert store.is_done("T27lp62g_0", "AAA", H5, YEAR, k0, tmp_path) and not store.is_done("T27lp62g_0", "AAA", H5, YEAR, k1, tmp_path)


def test_key_depends_only_on_own_opora_and_horizon(tmp_path):
    base = S.key(ctx(), "T27lp62k_0", "AAA", H5, YEAR, tmp_path)
    assert S.key(ctx(a="z" * 64), "T27lp62k_0", "AAA", H5, YEAR, tmp_path) == base  # чужая опора (lp62g) ключ lp62k не меняет
    assert S.key(ctx(b="z" * 64), "T27lp62k_0", "AAA", H5, YEAR, tmp_path) != base
    c = ctx()
    c["opora"]["lp62k_h22"] = "z" * 64
    assert S.key(c, "T27lp62k_0", "AAA", H5, YEAR, tmp_path) == base and S.key(c, "T27lp62k_0", "AAA", 22, YEAR, tmp_path) != S.key(ctx(), "T27lp62k_0", "AAA", 22, YEAR, tmp_path)


def test_key_differs_by_opora_name_with_same_sha(tmp_path):
    same = ctx(a="a" * 64, b="a" * 64)
    assert S.key(same, "T27lp62g_0", "AAA", H5, YEAR, tmp_path) != S.key(same, "T27lp62k_0", "AAA", H5, YEAR, tmp_path)


def test_mutant_key_without_opora_sha_is_caught(tmp_path):
    pkg = H.mutant(tmp_path, "st32_stages.py", '"opora_sha": ctx["opora"][f"{o}_h{h}"], ', "")
    m = H.mod(pkg, "st32_stages")
    assert m.key(ctx(), "T27lp62g_0", "AAA", H5, YEAR, tmp_path) == m.key(ctx(a="c" * 64), "T27lp62g_0", "AAA", H5, YEAR, tmp_path)  # мутант не различает ряды…
    assert S.key(ctx(), "T27lp62g_0", "AAA", H5, YEAR, tmp_path) != S.key(ctx(a="c" * 64), "T27lp62g_0", "AAA", H5, YEAR, tmp_path)  # …боевой код различает


def test_mutant_stage_on_opora_A_reads_series_of_B_is_caught(tmp_path):
    pkg = H.mutant(tmp_path, "st32_stages.py", "sp, o = ST32[stage], opora_of(stage)", 'sp, o = ST32[stage], "lp62k"')
    m = H.mod(pkg, "st32_stages")
    assert m.key(ctx(), "T27lp62g_0", "AAA", H5, YEAR, tmp_path) == m.key(ctx(a="c" * 64), "T27lp62g_0", "AAA", H5, YEAR, tmp_path)  # мутант: ключ ступени lp62g не зависит от ряда lp62g…
    assert S.key(ctx(), "T27lp62g_0", "AAA", H5, YEAR, tmp_path) != S.key(ctx(a="c" * 64), "T27lp62g_0", "AAA", H5, YEAR, tmp_path)  # …боевой — зависит


def test_run_reads_series_named_by_the_stage_not_another(monkeypatch):
    """Задание счёта ступени опоры A просит у `prepare` ряд A (а не другой): имена запросов — по ступеням."""
    asked = []
    monkeypatch.setattr(RUN.OP, "prepare", lambda panel, comps, name, h, root=None: asked.append((name, h)) or (name, h))
    monkeypatch.setattr(RUN, "_W", {"panel": None, "comps": None, "full": {}})
    assert RUN.full_of("T12_27lp62gv100", 22) == ("lp62g", 22) and RUN.full_of("T27st_0", 5) == ("st", 5) and RUN.full_of("T27lp62gu25", 5) == ("lp62g", 5)
    assert asked == [("lp62g", 22), ("st", 5), ("lp62g", 5)]


def test_unready_inputs_give_no_key(tmp_path):
    assert S.key(ctx(), "T27lp62gu25", "AAA", H5, YEAR, tmp_path) is None  # источник (T12_27lp62g12) не готов
    assert S.key(ctx(), "T12_27lp62gv100", "AAA", H5, 2018, tmp_path) is None  # нет total_gain якоря Y−1
    with pytest.raises(KeyError):
        S.key(ctx(), "T26k12_5", "AAA", H5, YEAR, tmp_path)  # ступень круга 9 — не из st32


def test_registry_names_horizons_sources():
    assert len([s for s in S.ST32 if s.endswith("_0")]) == 13 and all(S.ST32[f"T27{o}_0"]["hs"] == (1, 5, 22) for o in OP.OPORY)
    assert S.ST32["T27lp62g12_5"]["hs"] == S.ST32["T12_27lp62g12"]["hs"] == S.ST32["T27lp62gv100_5"]["hs"] == S.ST32["T12_27stv100"]["hs"] == (1, 5, 22) and S.ST32["T27stu25"]["hs"] == (5, 22)
    assert S.ST32["T12_27lp62g12"]["source"] == "T27lp62g12_5" and S.ST32["T12_27lp62gv100"]["source"] == "T27lp62gv100_5" and S.ST32["T27lp62gu25"]["source"] == "T12_27lp62g12"
    assert S.stages_of_opora("lp62g") == ["T27lp62g_0", "T27lp62gv100_5", "T12_27lp62gv100", "T27lp62g12_5", "T12_27lp62g12", "T27lp62gu25"] and S.stages_of_opora("st", False) == ["T27st_0"]
    assert S.opora_of("T12_27stv100") == "st" and S.opora_of("T27lp62g12_5") == "lp62g" and S.CHAINS["lp62g12"] == ("T27lp62g12_5", "T12_27lp62g12")


def test_register_adds_stages_to_round9_registry_and_unregister_restores(reg):
    assert set(S.ST32) <= set(S29.ST29) and set(S.ST32) <= set(consts.STAGES)
    assert S29.ST29["T27lp62g12_5"] == {"kind": "tune", "s": "lp62g", "z": "l", "source": None, "hs": (1, 5, 22)} and S29.link_of("T27st_0") == "l"  # связь не q: метка ln(RV + EPS)
    S.unregister()
    assert not (set(S.ST32) & set(S29.ST29)) and not (set(S.ST32) & set(consts.STAGES)) and "T26k_0" in S29.ST29


def test_cols_for_zero_is_empty_and_tree_cols_end_with_jumps(tmp_path):
    from models_v2.gl3v.xgbtik.st25_k14 import JCOLS
    assert S.cols_for("T27lp62g_0", H5, YEAR, ["f0", "f1"], tmp_path) == []
    with pytest.raises(ValueError, match="уже есть"):
        S.cols_for("T27lp62g12_5", H5, YEAR, ["f0", JCOLS[0]], tmp_path)


def test_vybrana_parses_csv_lines(tmp_path):
    p = tmp_path / "o.csv"
    p.write_text("опора,h1\nдля деревьев выбрана,lp62g,,,\n", encoding="utf-8")
    assert RUN.vybrana(p) == "lp62g"
    p.write_text("опора,h1\nдля деревьев выбрана: lp62k\n", encoding="utf-8")
    assert RUN.vybrana(p) == "lp62k"
    p.write_text("для деревьев выбрана,st\n", encoding="utf-8")
    assert RUN.vybrana(p) is None  # `st` в выбор не входит (карточка п. 4.3)
    p.write_text("опора,h1\n", encoding="utf-8")
    assert RUN.vybrana(p) is None and RUN.vybrana(tmp_path / "нет.csv") is None
