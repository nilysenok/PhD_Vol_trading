"""RR-DOC-T (OT.G1): отчёт `S_RR_REPORT.md` (`rr_doc*.py`) на СИНТЕТИЧЕСКИХ таблицах оценки во временном каталоге (реестр и CHECKPOINT — синтетические копии формата). Боевые таблицы S_RR_*, S_RR_REPORT.md, CHECKPOINT,
реестр, ряды RR не читаются и не пишутся; QLIKE реальных рядов не считается. Ожидания — из CSV таблиц и собственных формул теста (не из кода автора). Мутанты М12 в генераторе и в проверке — `test_s18_rr_doc_mut.py`
(копии модулей через `RR_MUT_DIR`, подпроцесс); подмены готового отчёта / таблиц / ключа — здесь, на текстах и файлах."""
import copy
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import s18_rr_eval_helpers as H
from s18_rr_eval_helpers import C, DK, DOC, DS, E, T

STAMP = "15.11.2026 12:00:00"
BAD_WORDS = ["ЗАМЕНА S-RCK", "Замена  S-RCK", "замена s-rck", "заменить S-RCK", "ЗАМЕНИТЬ S-RCK", "эквивалентно", "Эквивалентны", "независимое подтверждение", "Параметры восстановлены", "ПАРАМЕТРЫ ВОССТАНОВЛЕНЫ"]


def _num(x, f="%.4f"):
    return (f % x).replace(".", ",").replace("-", "−")


def _sha_all(*paths) -> dict:
    return H.snap(*paths)


def _strong(inp: dict) -> dict:
    r = np.random.default_rng(3)
    for k in ("S-RRK", "S-RRD"):
        inp["F"][k] = inp["rv"] * np.exp(r.normal(0, 0.02, len(inp["rv"])))
    inp["F"]["X1_R(S-RRK)"] = inp["F"]["S-RRK"] * 1.01
    return inp


def _build(tmp_path_factory, name, strong):
    td = tmp_path_factory.mktemp(name)
    mp = pytest.MonkeyPatch()
    H.isolate(mp, td)
    inp = H.inputs()
    inp = _strong(inp) if strong else inp
    rep = td / "rep"
    rep.mkdir()
    ck = H.make_ckpt(td, reg=dict(H.N_REG, registered_at=STAMP))
    tr = td / "ALL_TRIALS.csv"
    tr.write_text("id,name,formula,params,status,registered_at\n" + "".join('%s,n,f,p,зарегистрирована,%s\n' % (i, STAMP) for i in DOC.IDS) + 'X1,др,f,p,зарегистрирована,10.11.2026 04:21:00\n', encoding="utf-8")
    paths = dict(rrdir=td / "RR", rck=td / "rck.parquet", rcd=td / "rcd.parquet")
    E.write(rep, ck, inp, **paths)
    (rep / DOC.REPORT).write_text(DOC.current(rep, ck, trials=tr), encoding="utf-8")
    mp.undo()
    return dict(td=td, rep=rep, ck=ck, tr=tr, paths=paths, inp=inp)


@pytest.fixture(scope="module", params=["weak", "strong"])
def w(request, tmp_path_factory):
    return _build(tmp_path_factory, "rr_doc_" + request.param, request.param == "strong")


@pytest.fixture(scope="module")
def weak(tmp_path_factory):
    return _build(tmp_path_factory, "rr_doc_weak1", False)


def _d(w):
    return DOC.load(w["rep"], w["ck"], trials=w["tr"])


def _txt(w):
    return (w["rep"] / DOC.REPORT).read_text(encoding="utf-8")


def _csv(w, name):
    return pd.read_csv(w["rep"] / name, comment="#", keep_default_na=False, na_values=["nan", "NaN", ""])


def _copy(w, name):
    d = w["td"] / name
    shutil.copytree(w["rep"], d / "rep")
    shutil.copy2(w["ck"], d / "CHECKPOINT.json")
    shutil.copy2(w["tr"], d / "ALL_TRIALS.csv")
    return dict(w, rep=d / "rep", ck=d / "CHECKPOINT.json", tr=d / "ALL_TRIALS.csv")


# ---------- честный отчёт ----------
def test_honest_check_is_empty_and_reads_only(w):
    c = _copy(w, "ro")
    before = _sha_all(c["rep"], c["ck"], c["tr"])
    assert DK.check(c["rep"], c["ck"], trials=c["tr"]) == []
    assert _sha_all(c["rep"], c["ck"], c["tr"]) == before
    assert DK.problems(_txt(w), _d(w)) == []


def test_first_two_lines_and_sections(w):
    L = _txt(w).split("\n")
    d = _csv(w, "S_RR_DEC.csv").set_index("id")
    assert L[0] == E.MARK and "не независимое подтверждение" in L[0]
    assert L[1].startswith("%s: %s — %s, Δ(S-RRK к S-RRKl) = " % (DOC.QUESTION, d.at["ответ Ж-273", "value"], d.at["RR-DEC", "value"]))
    pos = [_txt(w).find("## %d. %s" % (i + 1, h)) for i, h in enumerate(DOC.HEADS)]
    assert len(DOC.HEADS) == 11 and min(pos) > 0 and pos == sorted(pos)
    st, tb = _csv(w, "S_RR_STATS.csv"), _csv(w, "S_RR_TABLE.csv").set_index("series")
    r = st[(st["kind"] == "main") & (st["hypothesis"] == "S-RRK|S-RRKl")].iloc[0]
    assert "Δ(S-RRK к S-RRKl) = %s %%" % _num(r["delta_pct"], "%+.4f") in L[1] and _num(r["lo90"], "%+.4f") in L[1]
    assert L[1].endswith(d.at["RR-DEC", "text"]) or d.at["RR-DEC", "text"] in L[1]
    assert "Код: **%s**." % d.at["RR-DEC", "value"] in _txt(w) and "Ответ на вопрос Ж-273: **%s**." % d.at["ответ Ж-273", "value"] in _txt(w)
    assert "Δ(S-RRKl к S-RCK) = %s %%" % _num(tb.at["S-RRKl", "d_S-RCK_pct"], "%+.4f") in _txt(w)
    assert "Δ(S-RRK к S-RRKl) = %s %% [" % _num(r["delta_pct"], "%+.4f") in _txt(w).split("Раздельно:")[1]


def test_numbers_in_report_equal_tables_independently(w):
    txt, tb, st = _txt(w), _csv(w, "S_RR_TABLE.csv").set_index("series"), _csv(w, "S_RR_STATS.csv")
    assert set(C.SHOWN) <= set(tb.index) and len(C.SHOWN) == 11
    for k in C.SHOWN:
        line = [ln for ln in txt.split("\n") if ln.startswith("| %s |" % DS.LBL[k])]
        assert line and _num(tb.at[k, "qlike"], "%.6f") in line[0], k
        for b in ("S-RCK", "S-RCD"):
            if k != b:
                assert _num(tb.at[k, "d_%s_pct" % b], "%+.4f") in line[0], (k, b)
    for h, (a, b) in T.HYP.items():
        r = st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (a, b))].iloc[0]
        row = [ln for ln in txt.split("\n") if ln.startswith("| %s |" % h)]
        assert row and _num(r["delta_pct"], "%+.4f") in row[0] and _num(r["p_holm_N"], "%.4g") in row[0] and _num(r["p_spa_c"], "%.4g") in row[0], h
        ok = r["delta_pct"] < 0 and r["p_holm_N"] < 0.05 and r["p_spa_c"] < 0.05
        want = "лучше %s; подтверждено" % b if ok else "численно не лучше %s; не подтверждено" % b if not r["delta_pct"] < 0 else "численно лучше %s; не подтверждено" % b
        assert want in row[0], (h, row[0])


def test_series_labels_belong_to_their_rows(w):
    tb = _csv(w, "S_RR_TABLE.csv").set_index("series")
    lines = _txt(w).split("\n")
    for k in ("S-RRK", "S-RRKl", "S-RRKp", "S-RRD", "S-RCK", "S-RCD"):
        mine = [ln for ln in lines if ln.startswith("| %s (" % k)]
        assert len(mine) == 1 and _num(tb.at[k, "qlike"], "%.6f") in mine[0], k


def test_key_and_registry_numbers_in_report(w):
    k, txt = json.loads(w["ck"].read_text(encoding="utf-8")), _txt(w)
    assert "N = %d" % k[C.KEY]["n_holm"] in txt and "N_wide = %d" % k[C.KEY]["n_holm_wide"] in txt and "m = 10" in txt
    assert "rows = 4" in txt and STAMP in txt


def test_generator_has_no_typed_decimal_numbers():
    assert DK.p_source() == []


def test_load_refused_without_keys(w):
    c = _copy(w, "nokey")
    cp = json.loads(c["ck"].read_text(encoding="utf-8"))
    del cp[C.KEY]
    c["ck"].write_text(H.RR._dump(cp), encoding="utf-8")
    with pytest.raises(SystemExit):
        DOC.load(c["rep"], c["ck"], trials=c["tr"])
    assert DK.check(c["rep"] / "nope", c["ck"], trials=c["tr"]) == ["нет отчёта %s" % DOC.REPORT]


# ---------- М12: подмена числа, подписи, слов, знака Δ в готовом отчёте / CSV ----------
def _row(txt, h):
    return [ln for ln in txt.split("\n") if ln.startswith("| %s |" % h)][0]


def _cells(row):
    return [c.strip() for c in row.strip("|").split("|")]


@pytest.mark.parametrize("kind", ["delta_number", "delta_sign", "qlike_number", "series_label", "verdict_word", "p_holm", "code_in_line2", "answer_in_sec1"])
def test_m12_substituted_report_is_caught(w, kind):
    txt, d = _txt(w), _d(w)
    row = _row(txt, "H-RR3")
    c = _cells(row)
    if kind == "delta_number":
        new = txt.replace(row, row.replace(c[2], "0,9999", 1))
    elif kind == "delta_sign":
        new = txt.replace(row, row.replace(c[2], ("+" + c[2][1:]) if c[2].startswith("−") else "−" + c[2].lstrip("+"), 1))
    elif kind == "qlike_number":
        ln = [x for x in txt.split("\n") if x.startswith("| HAR-J (K1) |")][0]
        new = txt.replace(ln, ln.replace(_cells(ln)[1], "1,000000", 1))
    elif kind == "series_label":
        new = txt.replace("S-RRKl (контроль", "S-RRKp (контроль", 1)
    elif kind == "verdict_word":
        v = c[7]
        new = txt.replace(row, row.replace(v, v.replace("не лучше", "лучше") if "не лучше" in v else v.replace("численно лучше", "численно хуже") if "численно лучше" in v else v.replace("лучше", "хуже"), 1))
    elif kind == "p_holm":
        new = txt.replace(row, row.replace(c[5], "0,00001", 1))
    elif kind == "code_in_line2":
        L = txt.split("\n")
        L[1] = L[1].replace("RR-DEC-", "RR-DEC-9", 1)
        new = "\n".join(L)
    else:
        new = txt.replace("Ответ на вопрос Ж-273: **", "Ответ на вопрос Ж-273: **да/", 1)
    assert new != txt
    assert DK.problems(new, d), "подмена %s не поймана" % kind


def test_m12_substituted_word_not_confirmed_to_confirmed(weak):
    txt = _txt(weak)
    assert "не подтверждено" in txt
    assert DK.problems(txt.replace("не подтверждено", "подтверждено", 1), _d(weak))


@pytest.mark.parametrize("name,col", [("S_RR_TABLE.csv", "qlike"), ("S_RR_STATS.csv", "delta_pct")])
def test_m12_substituted_csv_number_is_caught_by_check(w, name, col):
    c = _copy(w, "csv_" + name[5:10])
    df = pd.read_csv(c["rep"] / name, comment="#", keep_default_na=False)
    raw = (c["rep"] / name).read_text(encoding="utf-8").split("\n")
    i = [j for j, ln in enumerate(raw) if not ln.startswith("#")][0]
    cols = raw[i].split(",")
    row = raw[i + 1].split(",")
    row[cols.index(col)] = "0.777777"
    raw[i + 1] = ",".join(row)
    (c["rep"] / name).write_text("\n".join(raw), encoding="utf-8")
    bad = DK.check(c["rep"], c["ck"], trials=c["tr"])
    assert bad and any("sha" in b for b in bad), bad
    assert len(df.columns) > 3


def test_sign_of_delta_in_stats_table_and_verdict_column(w):
    d = _d(w)
    st = copy.deepcopy(d["st"])
    i = st[(st["kind"] == "main")].index[0]
    st.loc[i, "verdict"] = "лучше %s; подтверждено (p Холма N < 0,05 и p SPA < 0,05)" % st.loc[i, "base"] if not st.loc[i, "verdict"].startswith("лучше") else "численно не лучше %s; не подтверждено" % st.loc[i, "base"]
    f = dict(d, st=st)
    assert any("вердикт" in b for b in DK.p_verdict(f))
    assert DK.p_verdict(d) == []


# ---------- запреты ----------
@pytest.mark.parametrize("phrase", BAD_WORDS)
def test_forbidden_phrase_any_case_is_caught(w, phrase):
    assert DK.p_words(_txt(w) + "\n" + phrase, _d(w)), phrase
    assert DK.problems(_txt(w) + "\n" + phrase, _d(w))


def test_honest_phrases_are_not_flagged(w):
    d = _d(w)
    assert DK.p_words(_txt(w), d) == []
    assert DK.p_words(_txt(w) + "\nне независимое подтверждение; S-RCK не заменяется без решения владельца", d) == []


def test_confirmed_outside_condition_is_flagged_only_when_not_dec1(weak):
    d, txt = _d(weak), _txt(weak)
    assert d["key"]["decision"] != "RR-DEC-1"
    for s in ("Подтверждено", "подтверждено"):
        assert DK.p_words(txt + "\n" + s, d), s
    assert DK.p_words(txt + "\nне подтверждено; подтверждено (p Холма N < 0,05)", d) == []
    f = copy.deepcopy(d)
    f["key"]["decision"] = "RR-DEC-1"
    assert DK.p_words(txt + "\nподтверждено", f) == []


# ---------- № 182 б: согласованная подмена таблицы решения и ключа ----------
def test_consistent_forgery_of_decision_table_and_key_is_caught_on_texts(weak):
    d = _d(weak)
    assert d["key"]["decision"] != "RR-DEC-1"
    f = copy.deepcopy(d)
    f["dec"].loc["RR-DEC", "value"], f["dec"].loc["ответ Ж-273", "value"] = "RR-DEC-1", "да"
    f["key"]["decision"], f["key"]["answer"] = "RR-DEC-1", "да"
    forged = DOC.build(f)
    assert forged != _txt(weak) and forged.split("\n")[1].count("да") >= 1
    assert DK.problems(forged, f), "согласованная подмена DEC + ключа не поймана"


def test_consistent_forgery_in_files_is_caught_by_check(weak):
    c = _copy(weak, "forge")
    p = c["rep"] / "S_RR_DEC.csv"
    raw = p.read_text(encoding="utf-8")
    code = re.search(r"RR-DEC-\w+", raw).group(0)
    assert code != "RR-DEC-1"
    p.write_text(raw.replace(code, "RR-DEC-1"), encoding="utf-8")
    cp = json.loads(c["ck"].read_text(encoding="utf-8"))
    cp[C.KEY]["decision"], cp[C.KEY]["answer"] = "RR-DEC-1", "да"
    cp[C.KEY]["outputs"]["S_RR_DEC.csv"] = E._sha(p)
    c["ck"].write_text(H.RR._dump(cp), encoding="utf-8")
    (c["rep"] / DOC.REPORT).write_text(DOC.current(c["rep"], c["ck"], trials=c["tr"]), encoding="utf-8")
    assert DK.check(c["rep"], c["ck"], trials=c["tr"])


def test_answer_yes_only_at_dec1_rule(weak):
    d = _d(weak)
    f = copy.deepcopy(d)
    f["key"]["answer"] = "да"
    assert any("ключа" in b or "ответ" in b for b in DK.p_head(DOC.build(f), f, DK.ref_dec(f)))


def test_registry_checks(weak):
    d = _d(weak)
    assert DK.p_reg(d) == []
    f = copy.deepcopy(d)
    f["tr"] = f["tr"].iloc[:3]
    assert DK.p_reg(f)
    f = copy.deepcopy(d)
    f["key"]["n_holm"] = 886
    assert DK.p_reg(f)
