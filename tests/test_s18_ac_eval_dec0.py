"""S-AC-EVAL, ветки без реальных рядов (S_AC_SPEC разд. 8.4; гейты E.G1, E.G2; AC-M11/M12/M19/M20), тестировщик: ветка исхода по ключам (`ac_eval_cfg.branch`), коды AC-DEC-0п / 0д-А / 0д-0 с конкретным результатом и следующим шагом
(числа — из ключей `S.AC.OR`, `S.AC.SYN` и `S_AC_SYN.csv` с sha из ключа), ключ `S.AC.eval` ПЕРВЫМ, затем таблица (№ 30), отказ до первой записи (№ 174), N из СВОЕГО ключа (№ 178), `--check` только читает. Всё в tmp; боевые файлы не трогаются."""
import json
from pathlib import Path

import pytest

import s18_ac_eval_helpers as H
from models_v2.s18 import ac_eval as E
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_dec0 as D0


def cp_of(c):
    return json.loads(Path(c).read_text(encoding="utf-8"))


def test_branch_known_answers_and_contradictions():
    reg = dict(H.REG)
    flat = dict(reg, n=877, n_wide=3459)
    ok = {C.REG: reg, C.OR: dict(verdict="годен"), C.SYN: dict(admitted=True)}
    assert C.branch(ok) == "ok" and C.branch({C.REG: flat, C.OR: dict(verdict="годен"), C.SYN: dict(admitted=False)}) == "0d" and C.branch({C.REG: flat, C.OR: dict(verdict="AC-DEC-0п")}) == "0p"
    for bad in ({C.REG: flat, C.OR: dict(verdict="годен"), C.SYN: dict(admitted=True)},          # допуск пройден, N не вырос
                {C.REG: reg, C.OR: dict(verdict="годен"), C.SYN: dict(admitted=False)},          # допуск не пройден, N вырос
                {C.REG: reg, C.OR: dict(verdict="AC-DEC-0п")}, {C.REG: dict(reg, n=882), C.OR: dict(verdict="годен"), C.SYN: dict(admitted=True)}, {C.OR: dict(verdict="годен")},
                {C.REG: flat, C.OR: dict(verdict="годен")}):
        with pytest.raises(SystemExit):
            C.branch(bad)


def test_registered_n_is_own_key_not_max_over_keys(tmp_path):                              # № 178
    c, rep = H.checkpoint(tmp_path, "ok")                                                  # у S.TA.registered 900 / 3500 > 881 / 3467
    assert C.registered_n(c) == (881, 3467, 877, 3459)
    k = cp_of(c)
    del k[C.REG]
    H.dump(c, k)
    with pytest.raises(SystemExit):
        C.registered_n(c)


@pytest.mark.parametrize("lo_mem,lo_int,code", [(0.3, 0.3, "AC-DEC-0д-А"), (0.25, 0.25, "AC-DEC-0д-А"), (0.2499, 0.3, "AC-DEC-0д-0"), (0.3, 0.1, "AC-DEC-0д-0")])
def test_code_0d_a_vs_0_by_level_a_lower_bounds_at_threshold(tmp_path, lo_mem, lo_int, code):
    c, rep = H.checkpoint(tmp_path, "0d", lo_mem, lo_int)
    got, res = D0.code_of(cp_of(c), rep)
    assert got == code
    df = D0.dec0(cp_of(c), rep)
    row = df.set_index("id")
    assert row.loc["AC-DEC", "value"] == code and row.loc["ответ Ж-271", "value"] == "не проверено" and "Следующий шаг: " + D0.NEXT[code] in row.loc["AC-DEC", "text"]
    assert "share_A" in res and "share_Б" in res and "admitted = False" in res and "S-RCK не заменяется" in row.loc["AC-DEC", "text"] and "пилот не запускался" in row.loc["AC-DEC", "text"]


def test_code_0p_result_numbers_from_key_and_next_step(tmp_path):
    c, rep = H.checkpoint(tmp_path, "0p")
    df = D0.dec0(cp_of(c), rep).set_index("id")
    t = df.loc["AC-DEC", "text"]
    assert df.loc["AC-DEC", "value"] == "AC-DEC-0п" and "0,00012" in t and "0,00020" in t and "слои поглощают различие C" in t and "Следующий шаг: " + D0.NEXT["AC-DEC-0п"] in t
    k = cp_of(c)
    k[C.OR]["g_full"]["mem"] = 0.0007777                                                   # число не вписано в генератор: подмена в ключе меняет текст
    H.dump(c, k)
    assert "0,00078" in D0.dec0(cp_of(c), rep).loc[0, "text"]


def test_0d_text_numbers_from_keys_and_csv(tmp_path):
    c, rep = H.checkpoint(tmp_path, "0d")
    t1 = D0.dec0(cp_of(c), rep).loc[0, "text"]
    k = cp_of(c)
    k[C.SYN]["a"]["Y.mem.B.new.share_e.mean"] = 0.123
    H.dump(c, k)
    t2 = D0.dec0(cp_of(c), rep).loc[0, "text"]
    assert t1 != t2 and "0,123" in t2 and "0,050" in t1


def test_0d_refuses_when_csv_sha_differs_from_key(tmp_path):
    c, rep = H.checkpoint(tmp_path, "0d")
    p = rep / "S_AC_SYN.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("0.3", "0.9"), encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        D0.dec0(cp_of(c), rep)


def test_dec0_not_applicable_when_admitted(tmp_path):
    c, rep = H.checkpoint(tmp_path, "ok")
    with pytest.raises(SystemExit, match="допуск пройден"):
        D0.code_of(cp_of(c), rep)


# ---- запись: ключ первым, отказ до записи, перезапись отказана ----
def _order_probe(mod, tp, branch="0d"):
    c, rep = H.checkpoint(tp, branch)
    seen = []
    orig = mod._put
    mod._put = lambda ck, cp: seen.append((rep / mod.DEC).exists()) or orig(ck, cp)
    try:
        mod.write(rep, c)
    finally:
        mod._put = orig
    return seen, c, rep


@pytest.mark.parametrize("branch", ["0d", "0p"])
def test_write_key_first_then_table_and_content(tmp_path, branch):
    seen, c, rep = _order_probe(E, tmp_path, branch)
    k = cp_of(c)[C.KEY]
    assert seen == [False] and (rep / E.DEC).exists()                                       # на момент записи ключа таблицы с решением ещё нет (№ 30)
    assert k["branch"] == C.branch(cp_of(c)) and k["outputs"] == {E.DEC: E._sha_text((rep / E.DEC).read_text(encoding="utf-8"))} and k["answer"] == D0.NOT_CHECKED and (k["n"], k["n_wide"]) == (877, 3459)
    assert (rep / E.DEC).read_text(encoding="utf-8").startswith("# " + E.MARK) and E.check_dec0(rep, c) == []
    assert sorted(p.name for p in rep.glob("S_AC_*.csv")) == sorted(["S_AC_OR.csv", "S_AC_SYN.csv", "S_AC_DEC.csv"] if branch == "0d" else ["S_AC_OR.csv", "S_AC_DEC.csv"])            # реальных таблиц нет


def test_mutation_table_before_key_is_caught(tmp_path):
    m = H.mutant(E, tmp_path / "m", ('    _put(ckpt, cp)                              # ключ — первым\n    (rep / DEC).write_text(tx, encoding="utf-8")\n', '    (rep / DEC).write_text(tx, encoding="utf-8")\n    _put(ckpt, cp)\n'))
    seen, *_ = _order_probe(m, tmp_path / "w")
    assert seen == [True]


def test_overwrite_refused_and_nothing_changes(tmp_path):
    seen, c, rep = _order_probe(E, tmp_path)
    before = (H.sha(c), H.sha(rep / E.DEC))
    with pytest.raises(SystemExit, match="перезапись отказана"):
        E.write(rep, c)
    assert (H.sha(c), H.sha(rep / E.DEC)) == before


def test_refusal_before_first_write_when_syn_csv_tampered(tmp_path):                       # № 174: отказ ДО записи ключа и таблицы
    c, rep = H.checkpoint(tmp_path, "0d")
    p = rep / "S_AC_SYN.csv"
    p.write_text(p.read_text(encoding="utf-8") + "z,1\n", encoding="utf-8")
    before = H.sha(c)
    with pytest.raises(SystemExit):
        E.write(rep, c)
    assert H.sha(c) == before and not (rep / E.DEC).exists()


def test_ok_branch_without_series_refuses_before_any_write(tmp_path):
    c, rep = H.checkpoint(tmp_path, "ok")
    before = H.sha(c)
    with pytest.raises(SystemExit, match="нет рядов AC"):
        E.write(rep, c, acdir=tmp_path / "none")
    assert H.sha(c) == before and not (rep / E.DEC).exists()


def test_mutation_overwrite_allowed_is_caught(tmp_path):
    m = H.mutant(E, tmp_path / "m", ('    if KEY in cp:\n        raise SystemExit("ключ S.AC.eval уже есть — перезапись отказана")\n    df = D0.dec0(cp, rep)', "    df = D0.dec0(cp, rep)"))
    seen, c, rep = _order_probe(E, tmp_path / "w")
    m.write_dec0(rep, c)                                                                    # мутант перезаписывает; честный отказывал (тест выше)


# ---- check_dec0 ----
def test_check_dec0_catches_tampering(tmp_path):
    seen, c, rep = _order_probe(E, tmp_path)
    assert E.check_dec0(rep, c) == []
    t = (rep / E.DEC).read_text(encoding="utf-8")
    (rep / E.DEC).write_text(t.replace("AC-DEC-0д", "AC-DEC-0п", 1), encoding="utf-8")
    assert E.check_dec0(rep, c) != []
    (rep / E.DEC).write_text(t, encoding="utf-8")
    k = cp_of(c)
    k[C.KEY]["answer"] = "да"                                                               # AC-M19: «да» не при AC-DEC-1
    H.dump(c, k)
    assert any("ключ S.AC.eval" in b for b in E.check_dec0(rep, c))
    k[C.KEY]["answer"] = D0.NOT_CHECKED
    k[C.KEY]["n"] = 999                                                                     # N ключа ≠ S.AC.registered
    H.dump(c, k)
    assert any("N в ключе" in b for b in E.check_dec0(rep, c))
    k[C.KEY]["n"] = 877
    k[C.REG]["n"] = 881                                                                     # N вырос при непройденном допуске: `branch` отказывает (SystemExit, не список — ветка «N вырос» в check_dec0 недостижима)
    H.dump(c, k)
    with pytest.raises(SystemExit, match="N вырос"):
        E.check_dec0(rep, c)


def test_check_reads_only_and_catches_substituted_syn_csv(tmp_path):                       # AC-M12
    seen, c, rep = _order_probe(E, tmp_path)
    before = {p: H.sha(p) for p in (c, *rep.glob("*"))}
    assert E.check(rep, c) == []
    assert {p: H.sha(p) for p in (c, *rep.glob("*"))} == before
    p = rep / "S_AC_SYN.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("0.5", "0.6"), encoding="utf-8")
    with pytest.raises(SystemExit):
        E.check(rep, c)


def test_mutation_check_that_writes_is_caught(tmp_path):
    seen, c, rep = _order_probe(E, tmp_path / "w")
    m = H.mutant(E, tmp_path / "m", ('    k, p = cp.get(KEY) or {}, rep / DEC\n', '    k, p = cp.get(KEY) or {}, rep / DEC\n    p.write_text("x", encoding="utf-8")\n'))
    assert E.check(rep, c) == []
    assert any("AC-M12" in b for b in m.check(rep, c))                                      # мутант переписал таблицу решения — хэши до и после различны


@pytest.mark.parametrize("pair,case", [
    (("    out[\"ok\"] = all(lo >= s[\"thresholds\"][\"share_min\"] for _, lo in (out[\"mem\"], out[\"int\"]))", "    out[\"ok\"] = all(lo > s[\"thresholds\"][\"share_min\"] for _, lo in (out[\"mem\"], out[\"int\"]))"), (0.25, 0.25)),
    (("    out[\"ok\"] = all(lo >= s[\"thresholds\"][\"share_min\"] for _, lo in (out[\"mem\"], out[\"int\"]))", "    out[\"ok\"] = all(lo >= s[\"thresholds\"][\"share_min\"] for _, lo in (out[\"mem\"],))"), (0.3, 0.1)),
    (("    out[\"ok\"] = all(lo >= s[\"thresholds\"][\"share_min\"] for _, lo in (out[\"mem\"], out[\"int\"]))", "    out[\"ok\"] = any(lo >= s[\"thresholds\"][\"share_min\"] for _, lo in (out[\"mem\"], out[\"int\"]))"), (0.3, 0.1)),
    (("    out[\"ok\"] = all(lo >= s[\"thresholds\"][\"share_min\"] for _, lo in (out[\"mem\"], out[\"int\"]))", "    out[\"ok\"] = all(m >= s[\"thresholds\"][\"share_min\"] for m, _ in (out[\"mem\"], out[\"int\"]))"), (0.1, 0.1))])
def test_mutation_level_a_rule_is_caught(tmp_path, pair, case):
    m = H.mutant(D0, tmp_path / "m", pair)
    c, rep = H.checkpoint(tmp_path / "w", "0d", *case)
    assert m.code_of(cp_of(c), rep)[0] != D0.code_of(cp_of(c), rep)[0]


def test_mutation_syn_csv_sha_not_checked_is_caught(tmp_path):
    m = H.mutant(D0, tmp_path / "m", ('    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != s["csv_sha256"]:\n', "    if not p.exists():\n"))
    c, rep = H.checkpoint(tmp_path / "w", "0d")
    p = rep / "S_AC_SYN.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("0.3", "0.9"), encoding="utf-8")
    m.dec0(cp_of(c), rep)
    with pytest.raises(SystemExit):
        D0.dec0(cp_of(c), rep)


def test_mutation_n_grew_in_0d_not_refused_is_caught(tmp_path):
    m = H.mutant(C, tmp_path / "m", ('    if grew != (0, 0):\n', "    if False:\n"))
    own = dict(H.REG)
    cp = {C.REG: own, C.OR: dict(verdict="годен"), C.SYN: dict(admitted=False)}
    assert m.branch(cp) == "0d"
    with pytest.raises(SystemExit):
        C.branch(cp)
