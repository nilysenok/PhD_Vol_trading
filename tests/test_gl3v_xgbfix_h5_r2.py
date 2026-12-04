"""Лист H5, круг 2: `files_by_window` в манифесте, снимок живых файлов выпуска (класс № 178 / 215: `--check` не краснеет от будущего выпуска), наборы входов, В2 рядом, 2019, перечень для кода выпуска.
Синтетика с известным ответом и мутанты — копия модуля во временном каталоге теста (тест падает, если фрагмент мутации не найден)."""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.common import fix_h_r4, reestr
from models_v2.gl3v.lest_xg5 import spec as S
from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.xgbfix import h5_calc as C, h5_doc as D, h5_doc2 as D2, h5_main as M, h5_more as MORE, h5_pack as P, h5_rel as REL, h5_snap as SN

HAVE = (C.OUT / "h5_snap.csv").exists()
need = pytest.mark.skipif(not HAVE, reason="csv пакета ещё не записаны (`h5_main --write`)")
needser = pytest.mark.skipif(not (HAVE and all(S.series_path("XL6", st, s).exists() for st in ("dev", "add") for s in S.SEEDS3)), reason="нет рядов XL6 в этой копии")


_LOADED: dict = {}


def cached_load_all() -> dict:
    """Ряды читаются с диска один раз на файл тестов (read-only, детерминированно): иначе каждый `compute` — +10 с."""
    if "A" not in _LOADED:
        _LOADED["A"] = _REAL_LOAD_ALL()
    return _LOADED["A"]


_REAL_LOAD_ALL = C.load_all


@pytest.fixture(autouse=True)
def _fast_load(monkeypatch):
    monkeypatch.setattr(C, "load_all", cached_load_all)


def load_mut(tmp: Path, mod, old: str, new: str, name: str = "mut"):
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert old in src, f"мутант не отличается от честного пути: нет фрагмента {old!r}"
    p = tmp / f"{name}.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---- (1) files_by_window --------------------------------------------------------------------------------------------------------------------------------------------------
def version() -> dict:
    z = json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))
    return {"series_id": z["id"], "kl": "KL1", "h": 5, "series": z["series"], "files_by_window": z["files_by_window"]}


def m17_of(v: dict, w: str) -> float:
    fr = sser.version_frames(v, w)
    return C.own_metrics(C.core.pair_losses(fr, fr, 5, "dev" if w == "dev" else "full"), C.YEARS[w])["m17"]


@need
@needser
def test_version_in_memory_through_stat_series_gives_known_m17_bitwise():
    v = version()
    assert m17_of(v, "full") == 0.6227651807698222 and round(m17_of(v, "dev"), 4) == 0.3793  # числа листа (R14-формат: dev — один файл на зерно, full — dev + добавка)


@need
def test_files_by_window_format_only_parquet_and_json_apart():
    z = json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))
    fb = z["files_by_window"]
    assert [len(g) for g in fb["dev"]] == [1, 1, 1] and [len(g) for g in fb["full"]] == [2, 2, 2]
    assert all(p.endswith(".parquet") for gs in fb.values() for g in gs for p in g) and all(p.endswith(".parquet") for p in z["series"])
    assert all(p.endswith(".json") for p in z["series_meta"]) and set(z["series"]) == {p for g in fb["full"] for p in g}
    assert fb["full"][0] == fb["dev"][0] + [p for p in fb["full"][0] if "_add_" in p]


@need
def test_mutant_json_in_parquet_list_is_caught(tmp_path):
    T = M.read_tables()
    m = load_mut(tmp_path, D, '{r["path"]: r["sha256"] for r in xs if r["path"].endswith(".parquet")}, {r', '{r["path"]: r["sha256"] for r in xs}, {r', "doc_mut_series")
    par, _ = m.series_split(T)
    assert any(p.endswith(".json") for p in par) and len(par) == 12  # мутант кладёт служебные json в список parquet: формат манифеста нарушен (его ловит `test_files_by_window_format_only_parquet_and_json_apart` на ZAMOROZKA.json)
    assert all(p.endswith(".parquet") for p in D.series_split(T)[0]) and len(D.series_split(T)[0]) == 6
    assert all(p.endswith(".parquet") for gs in D.files_by_window(T).values() for g in gs for p in g)
    z = json.loads(m.zam_json(T))  # документ мутанта не проходит проверку формата теста выше
    assert any(p.endswith(".json") for p in z["series"]) and not all(p.endswith(".parquet") for p in z["series"])


@need
@needser
def test_json_among_parquet_files_makes_version_unreadable():
    v = copy.deepcopy(version())
    v["files_by_window"]["dev"][0].append(next(p for p in v["series"] if False) if False else next(iter(json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))["series_meta"])))
    with pytest.raises(Exception):  # noqa: B017  — служебный json нельзя читать как ряд
        sser.version_frames(v, "dev")


# ---- (2) снимок: --check не краснеет от будущего выпуска -----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def future(tmp_path, monkeypatch):
    """Живые файлы выпуска во временной копии с «будущим выпуском»: строки версии в SPEC / KAL / VERIFY, RELEASE = 15, реестр со сдвинутыми позициями; код выпуска — настоящий."""
    fx = tmp_path / "otchety"
    for r in SN.FX_READ:
        (fx / r).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SN.FX / r, fx / r)
    for r, add in (("FIX/FIX_R4_SPEC.csv", f"{SN.IDENT}"), ("KAL/KAL_OSN.csv", "LAD"), ("VERIFY_STATUS_ITOG.csv", SN.IDENT)):
        t = (fx / r).read_text(encoding="utf-8").splitlines()
        cols = next(csv.reader([t[0]]))
        row = {c: "x" for c in cols} | ({"series_id": add} if r.startswith("FIX") else {"series": add, "label": add, "model": add} if r.startswith("KAL") else {"объект": add})
        with open(fx / r, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, cols, lineterminator="\n").writerow(row)
    reg = tmp_path / "REESTR.csv"
    old = reestr.REESTR.read_text(encoding="utf-8").splitlines()
    reg.write_text("\n".join(old[:1] + [old[1]] * 3 + old[1:]) + "\n", encoding="utf-8")  # три лишние строки в начале: позиции всех строк пакета сдвинуты
    monkeypatch.setattr(SN, "FX", fx)
    monkeypatch.setattr(reestr, "REESTR", reg)
    monkeypatch.setattr(fix_h_r4, "RELEASE", 15)
    return fx


@need
@needser
def test_check_stays_green_when_live_release_files_change(future, capsys):
    disk = M.read_tables()
    live = SN.take()
    assert SN.facts(live["h5_snap.csv"][1]) != SN.facts(disk["h5_snap.csv"])  # подмена живых файлов действительно видна живому пути
    assert SN.facts(live["h5_snap.csv"][1])[("fact", "spec_rows_ident")] == "1" and SN.facts(disk["h5_snap.csv"])[("fact", "spec_rows_ident")] == "0"
    before = {p.name: p.read_bytes() for p in C.OUT.iterdir()}
    assert M.check() == 0 and "check: ok" in capsys.readouterr().out
    assert before == {p.name: p.read_bytes() for p in C.OUT.iterdir()}  # --check ничего не пишет


@need
@needser
def test_gotovnost_shows_current_state_reads_only(future, capsys):
    before = {p.name: p.read_bytes() for p in C.OUT.iterdir()}
    assert M.gotovnost() == 0
    out = capsys.readouterr().out
    assert "шаг 2: выполнено (остаётся)" in out and "<- изменилось" in out and "изменён после сборки" in out and "FIX_R4_SPEC.csv" in out
    assert before == {p.name: p.read_bytes() for p in C.OUT.iterdir()}


@need
@needser
def test_mutant_check_reading_live_files_is_caught(future, tmp_path):
    disk = M.read_tables()
    mut = load_mut(tmp_path, C, "    if frozen is None:\n        snap = SN.take(", "    if True:\n        snap = SN.take(", "calc_mut_live")
    mut.load_all = cached_load_all
    bad = {n: C.to_text(*v) for n, v in mut.compute(disk).items()}
    assert bad["h5_gotovnost.csv"] != (C.OUT / "h5_gotovnost.csv").read_text(encoding="utf-8")  # `--check` на таком коде покраснел бы от будущего выпуска (честный — см. `test_check_stays_green…`)


@need
@needser
def test_mutant_closure_read_live_is_caught(tmp_path, monkeypatch):
    mut = load_mut(tmp_path, C, "for f, sha in SN.closure_rows(F)]", "for f, sha in [(f, C_sha(S.ROOT / f)) for f in P.closure(root=S.ROOT)]]", "calc_mut_cl")
    mut.C_sha = lambda p: "0" * 64
    disk = M.read_tables()
    assert C.to_text(*mut.t_closure(SN.facts(disk["h5_snap.csv"]))) != C.to_text(*C.t_closure(SN.facts(disk["h5_snap.csv"])))
    monkeypatch.setattr(P, "closure", lambda **k: (_ for _ in ()).throw(AssertionError("живое замыкание прочитано")))
    C.t_closure(SN.facts(disk["h5_snap.csv"]))  # честный путь живое замыкание не читает


def make_tree(tmp: Path, names: tuple) -> dict:
    for n in names:
        (tmp / n).parent.mkdir(parents=True, exist_ok=True)
        (tmp / n).write_text("X = 1\n", encoding="utf-8")
    return {n: P.sha256_file(tmp / n) for n in names}


def test_closure_drift_tool_change_is_soft_and_code_change_is_hard(tmp_path, monkeypatch):
    a, b = f"{P.TOOLING}_src.py", "models_v2/gl3v/t2/core.py"
    rec = make_tree(tmp_path, (a, b))
    monkeypatch.setattr(P, "closure", lambda root=None, **k: [a, b])
    assert P.closure_drift(rec, tmp_path) == ([], [])
    (tmp_path / a).write_text("X = 2\n", encoding="utf-8")
    hard, soft = P.closure_drift(rec, tmp_path)
    assert hard == [] and len(soft) == 1 and a in soft[0]  # правка `fix_h_src.py` — строка в `--gotovnost`, не красный `--check`
    (tmp_path / b).write_text("X = 2\n", encoding="utf-8")
    hard, soft = P.closure_drift(rec, tmp_path)
    assert len(hard) == 1 and b in hard[0] and len(soft) == 1


def test_closure_drift_sees_added_and_removed_files(tmp_path, monkeypatch):
    a, b = "models_v2/gl3v/t2/core.py", "models_v2/gl3v/t2/spec.py"
    rec = make_tree(tmp_path, (a,))
    monkeypatch.setattr(P, "closure", lambda root=None, **k: [a, b])
    assert P.closure_drift(rec, tmp_path)[0] == [f"{b}: нет в пакете"]
    monkeypatch.setattr(P, "closure", lambda root=None, **k: [])
    assert P.closure_drift(rec, tmp_path)[0] == [f"{a}: нет в замыкании"]


@need
def test_g4_does_not_fail_on_changed_release_tool_but_names_it(capsys, monkeypatch):
    z = json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))
    tool = next(r["file"] for r in z["code_files_closure"] if r["file"].startswith(P.TOOLING))
    z2 = {**z, "code_files_closure": [{**r, "sha256": "0" * 64} if r["file"] == tool else r for r in z["code_files_closure"]]}
    assert M.g4_closure(z2) == [] and any(tool in x for x in M.g4_soft(z2))
    z3 = {**z, "code_files_closure": [{**r, "sha256": "0" * 64} if r["file"].endswith("t2/core.py") else r for r in z["code_files_closure"]]}
    assert any("t2/core.py" in x for x in M.g4_closure(z3))


@need
def test_check_refuses_without_snapshot_instead_of_reading_live(tmp_path, monkeypatch, capsys):
    out = tmp_path / "h5"
    shutil.copytree(C.OUT, out)
    (out / "h5_snap.csv").unlink()
    monkeypatch.setattr(C, "OUT", out)
    assert M.check() == 1 and "нет файла снимка" in capsys.readouterr().out


# ---- (3) наборы входов -------------------------------------------------------------------------------------------------------------------------------------------------------
META_I5 = {"features_all": ["a", "b", "c", "d"], "seed": 42, "models": [{"anchor": 2017, "cols": [0, 1]}, {"anchor": 2018, "cols": [0, 2]}, {"anchor": 2019, "cols": [0, 1]}]}
META_XL = {"features": ["a", "b"], "seed": 42, "models": [{"anchor": 2017}, {"anchor": 2018}]}


def test_fit_sets_known_answer_cols_fixed_and_missing():
    assert MORE.fit_sets(META_I5) == [(2017, 42, ("a", "b")), (2018, 42, ("a", "c")), (2019, 42, ("a", "b"))]
    assert MORE.fit_sets(META_XL) == [(2017, 42, ("a", "b")), (2018, 42, ("a", "b"))]
    assert MORE.fit_sets({"seed": 1, "models": [{"anchor": 2017}]}) == [(2017, 1, None)]  # перечня нет — «не записано», не подстановка


def test_merge_sets_repeat_must_match_else_refuses(tmp_path):
    again = {**META_I5, "models": [{"anchor": 2017, "cols": [0, 1]}]}
    assert MORE.merge_sets([META_I5, again])[(2017, 42)] == ("a", "b")
    with pytest.raises(SystemExit):
        MORE.merge_sets([META_I5, {**META_I5, "models": [{"anchor": 2017, "cols": [0, 3]}]}])
    m = load_mut(tmp_path, MORE, 'if (a, s) in got and got[(a, s)] != f:', "if False:", "more_mut_merge")
    assert m.merge_sets([META_I5, {**META_I5, "models": [{"anchor": 2017, "cols": [0, 3]}]}])[(2017, 42)] == ("a", "b")  # мутант молча принял бы иной набор


@need
def test_real_input_sets_i5_four_xl6_one_and_table_consistent():
    R = M.read_tables()["h5_inputs.csv"]
    i5, xl = [r for r in R if r["series"] == "I5K1"], [r for r in R if r["series"] == "XL6K1"]
    assert len(i5) == len(xl) == 27 and len({r["set_no"] for r in i5}) == 4 and len({r["features"] for r in i5}) == 4
    assert len({r["features"] for r in xl}) == 1 and xl[0]["features"] == "rv_d0+rv_w0+rv_m0+jump" and {r["set_no"] for r in xl} == {"1"}
    sets = D2.sets_of(R, "I5K1")
    assert [n for n, *_ in sets] == [1, 2, 3, 4] and sum(c for *_, c in sets) == 27
    assert "**4** на 27 обучений" in "\n".join(D2.s_inputs(M.read_tables()))


# ---- (4) В2 рядом -------------------------------------------------------------------------------------------------------------------------------------------------------------
@need
def test_b2_side_by_side_same_code_and_equal_to_main_table():
    T = M.read_tables()
    R, B = T["h5_b2cmp.csv"], T["h5_b2.csv"]
    xl = {r["key"]: r["value"] for r in R if r["series"] == "XL6K1" and r["kind"] == "item"}
    rec = {r["item"]: r["recomputed"] for r in B}
    assert float(xl["loss_dev_pct"]) == float(rec["потеря dev к K2, %"]) and float(xl["tickers_ok"]) == float(rec["бумаг ≤ 1,0 % (из 17)"]) and float(xl["years_ok"]) == float(rec["лет ≤ 1,0 % (из 5)"])
    i5 = {r["key"]: float(r["value"]) for r in R if r["series"] == "I5K1" and r["kind"] == "item"}
    assert i5["tickers_ok"] == 17 and i5["years_ok"] == 5 and i5["b2_pass"] == 1
    assert D2.fail_text(R, "I5K1") == "все годы и все бумаги в пределах порога"
    assert "годы 2019" in D2.fail_text(R, "XL6K1") and "MOEX" in D2.fail_text(R, "XL6K1") and "PHOR" in D2.fail_text(R, "XL6K1")


def test_fail_text_lists_exactly_rows_with_ok_zero():
    R = [{"kind": "year", "series": "S", "key": "2019", "value": "1.3", "ok": "0"}, {"kind": "year", "series": "S", "key": "2020", "value": "0.1", "ok": "1"},
         {"kind": "ticker", "series": "S", "key": "AAA", "value": "-0.2", "ok": "1"}, {"kind": "ticker", "series": "S", "key": "BBB", "value": "1.5", "ok": "0"}]
    t = D2.fail_text(R, "S")
    assert "2019" in t and "BBB" in t and "2020" not in t and "AAA" not in t


# ---- (5) значимость, 2019, строка отклонения от цели -----------------------------------------------------------------------------------------------------------------------------
def dm(window, p_two, ref="I5K1"):
    return {"ref": ref, "window": window, "p_two": p_two}


def test_conf_phrase_known_answer_and_threshold(tmp_path):
    rows = [dm("dev", "0.879"), dm("full", "0.049"), dm("y2019", "0.05"), dm("y2022_2025", ""), dm("full", "0.001", "D1K1")]
    t = D2.conf_phrase(rows)
    assert t == "различие не подтверждено (p двуст. ≥ 0,05) в окнах: dev, 2019; различие подтверждено (p двуст. < 0,05) в окнах: full основное"
    m = load_mut(tmp_path, D2, "float(x[\"p_two\"]) >= D.ALPHA", "float(x[\"p_two\"]) > D.ALPHA", "doc2_mut_thr")
    assert m.conf_phrase(rows) != t  # p = 0,05 ровно: граница «не подтверждено»


@pytest.mark.parametrize("fact,target,want", [(0.4171, 0.385, "факт 2019 выше цели на 8,3 %"), (0.35, 0.385, "факт 2019 ниже цели на 9,1 %"), (0.385, 0.385, "факт 2019 равен цели")])
def test_target_line_derived_from_numbers_known_answer(fact, target, want):
    assert D2.target_line(fact, target) == want


def test_mutant_target_line_sign_flipped_is_caught(tmp_path):
    m = load_mut(tmp_path, D2, "'выше' if d > 0 else 'ниже'", "'выше' if d < 0 else 'ниже'", "doc2_mut_sign")
    assert m.target_line(0.4171, 0.385) != D2.target_line(0.4171, 0.385) and m.target_line(0.35, 0.385) != D2.target_line(0.35, 0.385)


@need
def test_card_target_line_follows_substituted_fact_and_sign():
    T = M.read_tables()
    T2 = copy.deepcopy(T)
    D.pick(T2["h5_years.csv"], series="XL6K1", window="full", year="2019")["m17_year"] = "0.3"
    a, b = "\n".join(D.s_target2019(T)), "\n".join(D.s_target2019(T2))
    assert "XL6·К1: факт 2019 выше цели на 8,3 % (М17 года)" in a and "XL6·К1: факт 2019 ниже цели на 22,1 % (М17 года)" in b


def F2019(base=0.4117, x=0.4171, i5=0.4118):
    f = {("s3dm", "XL6K1|m17_base"): str(base), ("s3dm", "XL6K1|m17_x"): str(x), ("s3dm", "I5K1|m17_x"): str(i5), ("s3dm", "XL6K1|p_two"): "0.45", ("s3dm", "I5K1|p_two"): "0.98"}
    return f


def windows2019(x=0.4171, i5=0.4118, d1=0.4085):
    return [{"series": s, "window": "y2019", "m17": str(m), "d1": str(m)} for s, m in (("XL6K1", x), ("I5K1", i5), ("D1K1", d1))]


def test_t_y2019_known_answer_and_refuses_on_mismatch():
    cols, rows = MORE.t_y2019(windows2019(), F2019(), 0.385)
    by = {r["series"]: r for r in rows}
    assert abs(by["XL6K1"]["vs_target_pct"] - 100 * (0.4171 / 0.385 - 1)) < 1e-9 and abs(by["XL6K1"]["vs_harj_pct"] - 100 * (0.4171 / 0.4117 - 1)) < 1e-9
    assert by["HARJ_EXACT"]["vs_harj_pct"] == 0.0 and by["HARJ_EXACT"]["m17_year"] == 0.4117 and by["D1K1"]["p_two_harj"] == ""
    with pytest.raises(SystemExit):
        MORE.t_y2019(windows2019(x=0.5), F2019(), 0.385)  # лист С и пересчёт расходятся — другие ряды


# ---- (6) перечень для кода выпуска -----------------------------------------------------------------------------------------------------------------------------------------
@need
def test_release_table_six_items_confirmed_and_flips_when_code_changed():
    T = M.read_tables()
    F = SN.facts(T["h5_snap.csv"])
    cols, rows = REL.table(F)
    assert [r["n"] for r in rows] == [1, 2, 3, 4, 5, 6] and all(r["verdict"].startswith("подтверждено") for r in rows)
    assert all(r["place"] and "0" != r["place"].split(":")[-1] for r in rows[:4]) and "fix_h_r4.py" in rows[0]["place"]
    for key, val, n in (("acc_lad", "True", 0), ("in_ids", "True", 1), ("delta_r15", "1", 2), ("group_lest_files", "3", 3), ("id_in_lat", "True", 5)):
        F2 = {**F, ("release", key): val}
        assert REL.table(F2)[1][n]["verdict"].startswith("опровергнуто"), key  # код выпуска изменился после сборки — пункт переходит в «опровергнуто»


def test_lineof_and_func_span_known_answer(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("A = 1\n\n\ndef f():\n    return 1\n\n\ndef g():\n    pass\n", encoding="utf-8")
    assert REL.lineof(p, "def g") == 8 and REL.lineof(p, "def f", 4) == 0 and REL.lineof(p, "нет такого") == 0 and REL.func_span(p, "f") == (4, 5) and REL.func_span(p, "h") == (0, 0)


def test_overlay_probe_is_read_only_and_real_code_blocks_lad():
    p = REL.probes()
    r = {k: v for kind, k, v in p if kind == "release"}
    assert r["acc_lad"] is False and r["acc_i5"] is True and r["in_ids"] is False and r["delta_r14"] == "1" and r["delta_r15"] == "0"
    assert r["id_in_cyr"] is True and r["id_in_lat"] is False and r["codepoint"] == "U+041A"
    assert fix_h_r4.RELEASE == r["release_no"]


# ---- (7) вне git ----------------------------------------------------------------------------------------------------------------------------------------------------------------
@need
def test_outside_table_lists_links_with_sha_and_copies():
    O = M.read_tables()["h5_outside.csv"]
    by = {r["path"]: r for r in O}
    link = next(r for r in O if r["symlink"] == "да")
    assert link["link_target"] and len(link["sha256"]) == 64 and all(r["in_git"] in ("да", "нет") for r in O)
    assert any(r["group"] == "XL6" and r["path"].endswith(".parquet") and r["in_git"] == "нет" for r in O) and any("x0_order" in p for p in by) and any("features_pit_v3" in p for p in by)
    assert "gl3-v-lestnicy" in "\n".join(D2.s_outside(M.read_tables()))
