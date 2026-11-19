"""W15-E-T, `w15_doc.py` (разд. 8, 11): SHORT (только дописывается), REPORT — механически из таблиц, запреты без учёта регистра, статусы без ключа, `--check` только читает.
Мир — синтетический (`s18_w15_helpers`), E.compute подменён готовым результатом. Мутанты в памяти (№ 123, 125, 151, 174, 187)."""
import io
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_w15_helpers import fake_paths, mutant, world_res  # noqa: E402
from test_s18_w15_eval import typed_numbers  # noqa: E402
from models_v2.s18 import w15_doc as D  # noqa: E402
from models_v2.s18 import w15_eval as E  # noqa: E402

NOW = "19.11.2026 18:40:00"


@pytest.fixture(scope="module")
def res():
    return world_res()


@pytest.fixture
def env(tmp_path, monkeypatch, res):
    monkeypatch.setattr(E, "compute", lambda ps=None: res)
    return fake_paths(tmp_path)


def _tabs(res):
    tx = E.texts(res)
    return D.parse(tx["W15_MAIN.csv"]), D.parse(tx["W15_BOUND.csv"]), D.parse(tx["W15_YEARS.csv"])


def _snap(ps):
    return {p.name: p.read_bytes() for p in list(ps.rep.glob("W15_*")) + [ps.ckpt, ps.trials]}


# ---------- запреты (№ 187) ----------

@pytest.mark.parametrize("txt,hit", [("Замена S-RCK найдена", "замена s-rck"), ("РЕКОРД", "рекорд"), ("это Новый Метод", "новый метод"), ("замена W9-U1n", "замена w9-u1n"),
                                     ("Замена W11-S1cA", "замена w11-s1ca"), ("Строгий факторный эксперимент", "строгий факторный эксперимент"), ("Подтверждено на новых данных", "подтверждено на новых данных")])
def test_scan_case_insensitive(txt, hit):
    assert D.scan(txt) == [hit] and D.scan("обычный текст: подтверждено на изученной истории") == []
    assert mutant("w15_doc", "t = text.lower()", "t = text").scan(txt) == []          # мутант без регистра пропускает


def test_report_has_no_forbidden_phrases_and_write_refuses_before_any_file(env, monkeypatch):
    rep = D.build_all(env, None, NOW)["W15_REPORT.md"]
    assert D.scan(rep) == [] and "не независимое подтверждение" in rep
    monkeypatch.setattr(D, "report", lambda *a: rep + "\nэто РЕКОРД\n")
    with pytest.raises(SystemExit):
        D.write(env)
    assert list(env.rep.glob("W15_*")) == [] and not list(env.rep.glob("*.tmp"))          # до первой записи (№ 174)
    m = mutant("w15_doc", "    bad = scan(rep)\n    if bad:", "    bad = []\n    if bad:")
    m.report = lambda *a: rep + "\nэто РЕКОРД\n"
    m.E = E
    assert "W15_REPORT.md" in m.build_all(env, None, NOW)                              # мутант пропускает запрещённое


# ---------- допуск ----------

def test_admit_fields_known_answer(env):
    d = env.team_rep("DR")
    d.mkdir(parents=True)
    assert D.admit_fields("DR", "W15-DR1", env) == (None, "", "")
    (d / "ADMIT.json").write_text(json.dumps({"admitted": True, "result": {"null_dr1": {"b8": 0.56, "mean_all": 0.7}, "eff_dr1": {"share_oracle": 0.5}, "eff_other": {"share": 0.9}, "x_dr1": 1}}), encoding="utf-8")
    assert D.admit_fields("DR", "W15-DR1", env) == (True, "0.560 / 0.700", "eff 0.500 (порог 0.40)")
    (d / "ADMIT.json").write_text(json.dumps({"admitted": False, "result": {}}), encoding="utf-8")
    assert D.admit_fields("DR", "W15-DR1", env) == (False, "", "")


# ---------- SHORT: 10 вариантов, статусы без числа ----------

def test_short_rows_order_status_and_empty_numbers_without_key(env, res):
    m, b, _ = _tabs(res)
    (env.team_rep("HW")).mkdir(parents=True)
    (env.team_rep("HW") / "ADMIT.json").write_text(json.dumps({"admitted": False, "result": {}}), encoding="utf-8")
    (env.team_rep("LB")).mkdir(parents=True)
    (env.team_rep("LB") / "ADMIT.json").write_text(json.dumps({"admitted": True, "result": {}}), encoding="utf-8")
    rows = {r["variant"]: r for r in D.short_rows(m, b, env)}
    assert [r["variant"] for r in D.short_rows(m, b, env)] == ["01 W15-DR", "02 W15-BD", "03 W15-SV", "04 W15-HW", "05 W15-HR", "06 W15-LB", "07 недельный прогноз", "08 W15-BR", "09 W15-TW", "10 W15-WP"]
    assert rows["07 недельный прогноз"]["status"] == "закрыт без расчёта: нужного архива нет" and rows["05 W15-HR"]["status"] == "недостающее звено"
    assert rows["04 W15-HW"]["status"] == "не пройден допуск" and rows["06 W15-LB"]["status"] == "ещё не посчитан: нет ключа S.W15.LB.eval" and rows["09 W15-TW"]["status"].startswith("ещё не посчитан: нет ключа S.W15.TW.eval")
    for v in ("03 W15-SV", "04 W15-HW", "05 W15-HR", "06 W15-LB", "07 недельный прогноз", "08 W15-BR", "09 W15-TW", "10 W15-WP"):
        assert all(rows[v][k] == "" for k in D.COLS[2:] + D.STAT)                      # числа пустые
    assert rows["01 W15-DR"]["status"] == "посчитано, предварительно" and rows["02 W15-BD"]["status"] == "посчитано, предварительно"
    # мутант: без ключа — «посчитано» (№ 151)
    mu = mutant("w15_doc", 'r["status"] = "недостающее звено" if x == "HR" else "ещё не посчитан: нет ключа %s" % C.eval_key(x, E.WAVE)', 'r["status"] = "посчитано, предварительно"')
    mu.E = E
    assert {r["variant"]: r for r in mu.short_rows(m, b, env)}["06 W15-LB"]["status"] == "посчитано, предварительно"


def test_short_rows_numbers_come_from_tables(env, res):
    m, b, _ = _tabs(res)
    r = D.short_rows(m, b, env)[0]
    bb, u = b[b["team"] == "DR"].iloc[0], m[(m["team"] == "DR") & (m["hypothesis"] == "H-DR:U1n")].iloc[0]
    ctl = m[(m["team"] == "DR") & (m["hypothesis"] == "H-DR:ctl")].iloc[0]
    k1 = m[(m["team"] == "DR") & (m["hypothesis"] == "ref|W15-DR1|K1")].iloc[0]
    assert r["qlike"] == "%.12f" % u["qlike_h"] and r["d_w9_pct"] == "%+.4f" % bb["d_w9_pct"] and int(r["active_dates"]) == int(bb["active_dates"]) and r["p_adj_u1n"] == "%.4g" % u["p_adj"]
    assert r["add_K2"] == "%+.4f [%+.4f]" % (bb["A_K2"], bb["L_K2"]) and r["add_K3"] == "%+.4f [%+.4f]" % (bb["A_K3"], bb["L_K3"]) and r["d_harq_pct"] == "%+.3f" % k1["delta_pct"]
    assert r["vs_control"].startswith("Δ %+.3f %%; p DM %.4g; p Холма N %.4g; " % (ctl["delta_pct"], ctl["p_dm"], ctl["p_adj"])) and ctl["verdict"] in r["vs_control"]
    assert r["st_numeric_3_4_5"] == "да / да / нет" and r["st_new_dates"] == "не проводилось" and r["st_signif_nominal_05"] in ("да", "нет")
    assert r["st_bound_sim_3_4_5"].count("/") == 2 and r["st_admit"] == "нет файла допуска"      # ADMIT.json нет — не «пройден» и не «не пройден»
    d = env.team_rep("DR")
    d.mkdir(parents=True)
    for adm, want in ((False, "не пройден допуск"), (True, "пройден")):
        (d / "ADMIT.json").write_text(json.dumps({"admitted": adm, "result": {}}), encoding="utf-8")
        assert D.short_rows(m, b, env)[0]["st_admit"] == want
    mu = mutant("w15_doc", '"нет файла допуска" if ad[0] is None else', '"не пройден допуск" if ad[0] is None else')
    mu.E = E
    (d / "ADMIT.json").unlink()
    assert mu.short_rows(m, b, env)[0]["st_admit"] == "не пройден допуск"           # мутант смешивает «нет файла» и «не пройден»


def test_build_short_only_appends_and_never_overwrites():
    rows = [dict.fromkeys(D.COLS + D.STAT, "") | {"variant": "01 W15-DR", "status": "посчитано, предварительно", "qlike": "0.1"}]
    t1 = D.build_short(None, rows, "t1")
    assert D.build_short(t1, rows, "t2") == t1                                         # без изменений версий не добавляется
    rows2 = [dict(rows[0], qlike="0.2")]
    t2 = D.build_short(t1, rows2, "t3")
    v = D.parse_short(t2)
    assert [(r["version"], r["qlike"], r["written_at"]) for r in v] == [("1", "0.1", "t1"), ("2", "0.2", "t3")]       # v1 цела, v2 дописана
    assert D.latest(t2)["01 W15-DR"]["qlike"] == "0.2"
    assert D.build_short(t2, rows2, "t4") == t2 and D.build_short(t2, rows, "t5").count("\n") == t2.count("\n") + 1       # возврат к старому значению — новая версия 3
    assert D.parse_short(D.build_short(t2, rows, "t5"))[-1]["version"] == "3"


@pytest.mark.parametrize("old,new", [
    ("if lr is None or any(str(lr[k]) != str(r[k]) for k in COLS + STAT):", "if True:"),                                 # повторный write дописывает версию
    ("if lr is None or any(str(lr[k]) != str(r[k]) for k in COLS + STAT):", "if lr is None:"),                          # статус перезаписан не будет, но и новая версия не придёт
    ("    kept = list(prev)\n", "    kept = [r for r in prev if r['variant'] not in {x['variant'] for x in rows}]\n"),       # прежняя версия стёрта
    ("version=int(lr[\"version\"]) + 1 if lr else 1", "version=1"),
])
def test_build_short_mutants_are_caught(old, new):
    m = mutant("w15_doc", old, new)
    r0 = dict.fromkeys(D.COLS + D.STAT, "") | {"variant": "01 W15-DR", "status": "s", "qlike": "0.1"}
    r1 = dict(r0, qlike="0.2")
    seq = lambda mod: [mod.build_short(None, [r0], "a"), mod.build_short(mod.build_short(None, [r0], "a"), [r0], "b"), mod.build_short(mod.build_short(None, [r0], "a"), [r1], "b")]       # noqa: E731
    assert seq(m) != seq(D)


def test_write_twice_identical_and_changed_row_adds_version(env, res, monkeypatch):
    D.write(env)
    first = {p.name: p.read_bytes() for p in env.rep.glob("W15_*")}
    assert sorted(first) == ["W15_BOUND.csv", "W15_MAIN.csv", "W15_REPORT.md", "W15_SHORT.csv", "W15_YEARS.csv"] and not list(env.rep.glob("*.tmp"))
    assert len((env.rep / "W15_SHORT.csv").read_text(encoding="utf-8").strip().splitlines()) == 11            # шапка + 10 вариантов
    D.write(env)
    assert {p.name: p.read_bytes() for p in env.rep.glob("W15_*")} == first                                  # повторный --write не дописывает версию
    b2 = res["bound"].copy()
    b2.loc[b2["team"] == "DR", "A_K2"] += 0.5
    monkeypatch.setattr(E, "compute", lambda ps=None: dict(res, bound=b2))
    D.write(env)
    sv = D.parse_short((env.rep / "W15_SHORT.csv").read_text(encoding="utf-8"))
    assert len(sv) == 11 and [r["version"] for r in sv if r["variant"] == "01 W15-DR"] == ["1", "2"]
    assert sv[:10] == D.parse_short(first["W15_SHORT.csv"].decode("utf-8"))                          # прежние версии на месте
    assert [r for r in sv if r["variant"] == "01 W15-DR"][0]["add_K2"] != [r for r in sv if r["variant"] == "01 W15-DR"][1]["add_K2"]


# ---------- прямой ответ: механически, знак и «лучше / хуже» (№ 125) ----------

def _mb(deltas: dict, st: dict):
    m = pd.DataFrame([dict(team="DR", hypothesis="ref|S|%s" % k, delta_pct=v) for k, v in deltas.items()])
    row = dict(team="DR", series="S", A_min_2197=1.25, L_min_2197=0.5)
    for c in (3, 4, 5):
        for n in ("point", "sim", "search"):
            row["st_%s_%d" % (n, c)] = st.get((n, c), False)
    return m, pd.DataFrame([row | dict(team="BD", series="S2", st_point_3=True, st_sim_3=False), row])


def test_answer_known_cases_and_mutants():
    m, b = _mb({"K1": -1.0, "W12-CL-HARQJ": -0.5, "W12-CL-RGARCH": -0.1}, {("point", 3): True, ("sim", 3): True})
    m = pd.concat([m, m.assign(team="BD", hypothesis=m["hypothesis"])])
    m.loc[(m["team"] == "BD") & (m["hypothesis"] == "ref|S|K1"), "hypothesis"] = "ref|S2|K1"
    m.loc[(m["team"] == "BD") & (m["hypothesis"] == "ref|S|W12-CL-HARQJ"), "hypothesis"] = "ref|S2|W12-CL-HARQJ"
    m.loc[(m["team"] == "BD") & (m["hypothesis"] == "ref|S|W12-CL-RGARCH"), "hypothesis"] = "ref|S2|W12-CL-RGARCH"
    m.loc[(m["team"] == "BD") & (m["hypothesis"] == "ref|S2|W12-CL-RGARCH"), "delta_pct"] = +0.2           # BD хуже RG-аналога
    out = "\n".join(D._answer(m, b))
    assert "не менее 3 п.п. к обоим бустингам, точкой: BD, DR" in out and "одновременной 90 % границей: DR" in out and "границей с учётом поиска: ни один посчитанный вариант" in out
    assert "DR: лучше классики" in out and "BD: не лучше классики хотя бы против одной из трёх" in out and "Â_min +1.2500, L_min +0.5000" in out
    for old, new in (("all(d < 0 for d in ds)", "any(d < 0 for d in ds)"), ("all(d < 0 for d in ds)", "all(d > 0 for d in ds)"), ("if bool(r[\"st_%s_%d\" % (n, c)])", "if not bool(r[\"st_%s_%d\" % (n, c)])")):
        mu = mutant("w15_doc", old, new)
        assert "\n".join(mu._answer(m, b)) != out


# ---------- REPORT: структура, числа из таблиц, не вписаны в генератор (№ 151) ----------

def test_report_sections_and_numbers_from_tables(env, res):
    rep = D.build_all(env, None, NOW)["W15_REPORT.md"]
    for h in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8."):
        assert h in rep
    assert E.STATUS in rep and E.sha_text("w15_bound.py", "w15_eval.py", "w15_doc.py") in rep and E.CAUTION in rep
    m, b, y = _tabs(res)
    bb = b[b["team"] == "DR"].iloc[0]
    assert "%+.4f" % bb["A_K3"] in rep and "%+.4f" % bb["L_min"] in rep and ("%.4g" % m[(m["team"] == "DR") & (m["block"] == "6а")].iloc[0]["p_dm"]) in rep
    assert "«Проценты разных строк не складываются»" in rep and "не независимое подтверждение" in rep


def test_report_numbers_change_with_input_not_typed(tmp_path, monkeypatch, res):
    """Другой вход (A_K3 = 2,5 вместо 4,5) — другие числа в отчёте: ничего не вписано в генератор."""
    other = world_res(2.5)
    reps = []
    for r in (res, other):
        monkeypatch.setattr(E, "compute", lambda ps=None, r=r: r)
        reps.append(D.build_all(fake_paths(tmp_path / ("w%d" % len(reps))), None, NOW)["W15_REPORT.md"])
    assert "+4.5000" in reps[0] and "+4.5000" not in reps[1] and "+2.5000" in reps[1] and "+2.5000" not in reps[0]
    assert reps[0] != reps[1]


def test_no_result_numbers_typed_in_doc_generator():
    assert typed_numbers(Path(D.__file__).read_text(encoding="utf-8")) == []
    assert typed_numbers(Path(D.__file__).read_text(encoding="utf-8") + '\nx = "3,0097"')


# ---------- --check: пересчёт и только чтение (№ 123) ----------

def test_check_ok_then_detects_each_tampered_file_and_never_writes(env):
    D.write(env)
    assert D.check(env) == []
    for name in ("W15_MAIN.csv", "W15_BOUND.csv", "W15_YEARS.csv", "W15_REPORT.md"):
        f = env.rep / name
        orig = f.read_text(encoding="utf-8")
        mm = re.search(r"(?<=[ ,|])\d\.\d{4,}", orig.split("\n", 3)[3] if name.endswith("csv") else orig)
        f.write_text(orig.replace(mm.group(0), mm.group(0)[:-1] + ("7" if mm.group(0)[-1] != "7" else "8"), 1), encoding="utf-8")
        tampered = f.read_bytes()
        bad = D.check(env)
        assert any(name in b for b in bad), name                                       # подменённое число найдено
        assert f.read_bytes() == tampered                                              # и не переписано
        f.write_text(orig, encoding="utf-8")
    assert D.check(env) == []


def test_check_short_last_version_and_missing_files(env):
    D.write(env)
    s = env.rep / "W15_SHORT.csv"
    orig = s.read_text(encoding="utf-8")
    s.write_text(orig.replace("посчитано, предварительно", "проверено", 1), encoding="utf-8")
    assert any("W15_SHORT.csv: последняя версия строки 01 W15-DR" in b for b in D.check(env))
    s.write_text(orig, encoding="utf-8")
    (env.rep / "W15_REPORT.md").unlink()
    snap = _snap(env)
    assert D.check(env) == ["W15_REPORT.md: нет файла"] and _snap(env) == snap and not (env.rep / "W15_REPORT.md").exists()


def test_check_detects_erased_older_version_of_short(env, res, monkeypatch):
    D.write(env)
    b2 = res["bound"].copy()
    b2.loc[b2["team"] == "DR", "A_K2"] += 0.5
    monkeypatch.setattr(E, "compute", lambda ps=None: dict(res, bound=b2))
    D.write(env)                                                                   # версия 2 строки DR
    assert D.check(env) == []
    s = env.rep / "W15_SHORT.csv"
    lines = s.read_text(encoding="utf-8").splitlines(keepends=True)
    i = next(k for k, ln in enumerate(lines) if ln.startswith("1,") and "01 W15-DR" in ln)
    del lines[i]                                                                   # версия 1 стёрта
    s.write_text("".join(lines), encoding="utf-8")
    assert any("версии строки 01 W15-DR" in b and "стёрта" in b for b in D.check(env))


def test_check_history_mutant_blind_to_erased_version_is_caught(env, res, monkeypatch):
    D.write(env)
    b2 = res["bound"].copy()
    b2.loc[b2["team"] == "DR", "A_K2"] += 0.5
    monkeypatch.setattr(E, "compute", lambda ps=None: dict(res, bound=b2))
    D.write(env)
    s = env.rep / "W15_SHORT.csv"
    lines = s.read_text(encoding="utf-8").splitlines(keepends=True)
    del lines[next(k for k, ln in enumerate(lines) if ln.startswith("1,") and "01 W15-DR" in ln)]
    s.write_text("".join(lines), encoding="utf-8")
    blind = mutant("w15_doc", "    by, bad = {}, []\n", "    return []\n    by, bad = {}, []\n")
    blind.E = E
    assert D.check(env) != [] and blind.check(env) == []                          # слепая история пропускает стёртую версию


def test_answer_refuses_clearly_without_cl_row():
    m, b = _mb({"K1": -1.0}, {})                                                  # строк W12-CL нет
    with pytest.raises(SystemExit, match="нет строки ref|W12-CL"):
        D._answer(m, b)
    mu = mutant("w15_doc", "            if sel.empty:\n", "            if False:\n")
    with pytest.raises(IndexError):
        mu._answer(m, b)                                                          # мутант без отказа даёт сырой IndexError


PROSE = '''    rows = []
    for f in sorted(ps.rep.glob("VERIFY_*.md")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            c = [q.strip() for q in ln.strip("|").split("|")]
            if c and c[0].startswith("W15-" + x):
                rows.append(dict(team=x, verdict="воспроизведён из входов" if c[1].startswith("да") else "не воспроизведён", files=""))
    last = {r["team"].strip(): r for r in rows}
'''
LAST = '    last = {r["team"].strip(): r for r in rows}\n'


def _reg(env, *lines):
    (env.rep / "VERIFY_STATUS.csv").write_text("# реестр\nteam,verdict,files,note\n" + "".join(ln + "\n" for ln in lines), encoding="utf-8")


def test_independent_status_from_registry_known_answers(env, res):
    m, b, _ = _tabs(res)
    st = lambda: D.short_rows(m, b, env)[0]["st_independent"]                     # noqa: E731
    assert st() == "не проводилась" and D.verified("DR", env) == "не проводилась"          # нет реестра
    (env.rep / "VERIFY_DR.md").write_text("| W15-DR1 | да | x |\n", encoding="utf-8")       # проза реестром не является
    assert D.verified("DR", env) == "не проводилась"
    _reg(env, "BD,воспроизведён из входов,,")                                       # чужая команда
    assert st() == "не проводилась"
    _reg(env, "DR, воспроизведён из входов ,,n", "BD,не воспроизведён,,")           # пробелы обрезаются, шапка # и заголовок пропущены
    assert st() == "проверено независимо: воспроизведён из входов" and D.verified("BD", env) == "проверено независимо: не воспроизведён"
    _reg(env, "DR,воспроизведён из входов,,", "DR,не воспроизведён,,")              # последняя строка команды побеждает
    assert D.verified("DR", env) == "проверено независимо: не воспроизведён"
    _reg(env, "DR,не воспроизведён,,", "DR,воспроизведён из входов,,")
    assert D.verified("DR", env) == "проверено независимо: воспроизведён из входов"
    (env.rep / "A.md").write_text("x", encoding="utf-8")
    (env.rep / "B.md").write_text("x", encoding="utf-8")
    _reg(env, 'DR,воспроизведён из входов,A.md; B.md,"n, с запятой"')              # несколько файлов, запятая в note
    assert D.verified("DR", env) == "проверено независимо: воспроизведён из входов"
    (env.rep / "B.md").unlink()
    with pytest.raises(SystemExit, match="B.md"):
        D.verified("DR", env)                                                       # отсутствующий файл — отказ


def test_independent_status_missing_file_refuses_before_any_write(env):
    _reg(env, "DR,воспроизведён из входов,НЕТ_ФАЙЛА.md,")
    with pytest.raises(SystemExit, match="НЕТ_ФАЙЛА"):
        D.write(env)
    assert [p.name for p in env.rep.glob("W15_*")] == [] and not list(env.rep.glob("*.tmp")) and (env.rep / "VERIFY_STATUS.csv").exists()       # до первой записи (№ 174)


@pytest.mark.parametrize("name,old,new", [
    ("проза вернули", LAST, PROSE),
    ("первая строка команды", LAST, '    last = {}\n    for r in rows:\n        last.setdefault(r["team"].strip(), r)\n'),
    ("нет проверки файлов", "    if miss:\n", "    if False:\n"),
    ("команда без строки получает статус", '    if r is None:\n        return "не проводилась"\n', '    if r is None:\n        r = dict(verdict="воспроизведён из входов", files="")\n'),
])
def test_independent_status_mutants_are_caught(env, name, old, new):
    mu = mutant("w15_doc", old, new)
    mu.E = E
    env.rep.mkdir(parents=True, exist_ok=True)

    def outcome(mod):
        _reg(env, "DR,воспроизведён из входов,,", "DR,не воспроизведён,,", "BD,воспроизведён из входов,НЕТ_ФАЙЛА.md,")
        o = []
        for x in ("DR", "BD", "SV"):
            try:
                o.append(mod.verified(x, env))
            except SystemExit:
                o.append("отказ")
        return o
    assert outcome(D) == ["проверено независимо: не воспроизведён", "отказ", "не проводилась"]
    assert outcome(mu) != outcome(D), name
    if name == "нет проверки файлов":                                               # запись: честный отказывает до файлов, мутант пишет
        mu_ps = env
        (env.rep / "VERIFY_STATUS.csv").write_text("team,verdict,files,note\nDR,воспроизведён из входов,НЕТ_ФАЙЛА.md,\n", encoding="utf-8")
        mu.write(mu_ps)
        assert (env.rep / "W15_SHORT.csv").exists()


def test_check_mutants_write_or_blind_are_caught(env):
    D.write(env)
    f = env.rep / "W15_MAIN.csv"
    f.write_text(f.read_text(encoding="utf-8") + "# подмена\n", encoding="utf-8")
    blind = mutant("w15_doc", "        elif cur != s:", "        elif False:")
    blind.E = E
    assert D.check(env) and blind.check(env) == []                                     # слепой check пропускает подмену
    wr = mutant("w15_doc", "    tx, bad = build_all(ps, old, \"—\"), []", "    tx, bad = build_all(ps, old, \"—\"), []\n    write(ps)")
    wr.E = E
    (env.rep / "W15_REPORT.md").unlink()
    wr.check(env)
    assert (env.rep / "W15_REPORT.md").exists()                                        # мутант пишет — тест «не пишет» это видит (см. предыдущий тест)


def test_check_detects_checkpoint_touch(env, monkeypatch, res):
    D.write(env)

    def touching(ps=None):
        env.ckpt.write_text('{"y": 2}', encoding="utf-8")
        return res
    monkeypatch.setattr(E, "compute", touching)
    assert any("изменились" in b for b in D.check(env))


def test_main_dispatch(monkeypatch, capsys):
    monkeypatch.setattr(D, "write", lambda *a: None)
    monkeypatch.setattr(D, "check", lambda *a: [])
    assert D.main(["--write"]) == 0 and D.main(["--check"]) == 0 and "OK" in capsys.readouterr().out and D.main([]) == 2
    monkeypatch.setattr(D, "check", lambda *a: ["плохо"])
    assert D.main(["--check"]) == 1


# ---------- допуск на реальных ADMIT.json: регистр ключей (TW: null_TW1, eff_TW1), нераспознанный формат — отказ ----------

REAL = {"DR": "wdr1", "BD": "bd1", "SV": "sv1", "HW": "hw1", "HR": "hr1", "LB": "lb1", "BR": "wbr1", "TW": "tw1", "WP": "wwp1"}


def _real_ps():
    from models_v2.s18 import w1_eval_cfg as C
    return C.Paths(wave="W15")


@pytest.mark.parametrize("x", sorted(REAL))
def test_admit_fields_real_admit_json_equals_result_numbers(x):
    ps = _real_ps()
    res = json.loads((ps.team_rep(x) / "ADMIT.json").read_text(encoding="utf-8"))["result"]
    suf = REAL[x]
    nul = res["null_" + suf] if "null_" + suf in res else res["null_" + suf.upper()]
    eff = res["eff_" + suf] if "eff_" + suf in res else res["eff_" + suf.upper()]
    ok, b8, share = D.admit_fields(x, "W15-%s1" % x, ps)
    assert ok is True and b8 == "%.3f / %.3f" % (nul["b8"], nul["mean_all"])
    assert "eff %.3f" % eff["share_oracle" if "share_oracle" in eff else "share"] in share and share.endswith("(порог 0.40)")
    if x == "TW":
        assert (b8, share) == ("0.106 / 0.089", "eff 0.670 (порог 0.40)")


def test_admit_fields_case_mutant_empties_tw_and_is_caught():
    mu = mutant("w15_doc", 'k.lower().startswith("null_") and k.lower().endswith(suf)', 'k.startswith("null_") and k.endswith(suf)')
    assert mu.admit_fields("DR", "W15-DR1", _real_ps())[1] == D.admit_fields("DR", "W15-DR1", _real_ps())[1]     # у нижнего регистра мутант не виден
    with pytest.raises(SystemExit):
        mu.admit_fields("TW", "W15-TW1", _real_ps())                                  # TW: b8 пуст -> отказ (без отказа была бы пустая ячейка)
    assert D.admit_fields("TW", "W15-TW1", _real_ps())[1] == "0.106 / 0.089"


def _unrecognized(env, x="BD"):
    d = env.team_rep(x)
    d.mkdir(parents=True, exist_ok=True)
    (d / "ADMIT.json").write_text(json.dumps({"admitted": True, "result": {"чужой_формат": {"b8": 0.1}}}), encoding="utf-8")


def test_unrecognized_admit_format_refuses_not_silent_empty_cell(env):
    _unrecognized(env)
    with pytest.raises(SystemExit, match="не распознаны B8"):
        D.admit_fields("BD", "W15-BD1", env)
    mu = mutant("w15_doc", '    if a.get("admitted") and res and not (b8 and sh):', "    if False:")
    assert mu.admit_fields("BD", "W15-BD1", env) == (True, "", "")                    # мутант молча даёт пустую ячейку


def test_refusal_before_any_write_and_after_write_mutant_is_caught(env):
    _unrecognized(env)
    with pytest.raises(SystemExit):
        D.write(env)
    assert list(env.rep.glob("W15_*")) == [] and not list(env.rep.glob("*.tmp"))      # отказ до первой записи (№ 174)
    anchor = '    tx = build_all(ps, _read(ps.rep / SHORT_ID), time.strftime('
    mu = mutant("w15_doc", anchor, '    (ps.rep / "W15_REPORT.md").write_text("x", encoding="utf-8")\n' + anchor)
    with pytest.raises(SystemExit):
        mu.write(env)
    assert (env.rep / "W15_REPORT.md").exists()                                       # мутант: отказ после записи — тест выше это видит
