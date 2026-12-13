"""T1S7: отчёты — генератор совпадает с файлами; `--check` ничего не пишет (мутант «check пишет» ловится); неизвестный флаг — отказ без записи; живой реестр, FIX и код расчёта генератор не читает;
sha кода берётся из снимка расчёта, а не из живого модуля (мутант ловится, № 230 а); подмена числа ловится; контроль HAR-RV помечен «контроль, не замена»; формулы и параметры — по известному ответу."""
from __future__ import annotations

import inspect
import json
import shutil
import textwrap

import pytest

from models_v2.gl3v.t1s7 import report as R, spec as S, specdoc as SD


def need_files():
    if not (S.DOCS / "decision.json").exists():
        pytest.skip("отчётов ещё нет (до счёта)")


def mtimes() -> dict:
    return {p.name: p.stat().st_mtime_ns for p in S.DOCS.iterdir() if p.is_file()}


def mutant(fn, old: str, new: str):
    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src
    live = fn.__globals__

    class Ns(dict):
        def __missing__(self, key):
            return live[key]

    ns = Ns()
    exec(src.replace(old, new, 1), ns)  # noqa: S102
    return ns[fn.__name__]


def copy_dir(tmp_path, monkeypatch):
    need_files()
    d = tmp_path / "S7"
    shutil.copytree(S.DOCS, d)
    monkeypatch.setattr(S, "DOCS", d)
    monkeypatch.setattr(SD, "REFS", d / "spec_refs.json")
    return d


def test_check_matches_and_writes_nothing(capsys):
    need_files()
    before = mtimes()
    assert R.main(["--check"]) == 0 and "OK" in capsys.readouterr().out
    assert mtimes() == before


def test_unknown_flag_refuses_without_write():
    need_files()
    before = mtimes()
    assert R.main(["--chek"]) == 2 and R.main([]) == 2 and R.main(["--help"]) == 2 and R.main(["--check", "--write"]) == 2
    assert mtimes() == before


def test_mutant_check_that_writes_is_caught(tmp_path, monkeypatch):
    d = copy_dir(tmp_path, monkeypatch)
    bad = mutant(R.main, "bad = [n", '[(S.DOCS / n).write_text(t, encoding="utf-8") for n, t in T.items()]\n    bad = [n')
    before = {p.name: p.stat().st_mtime_ns for p in d.iterdir() if p.is_file()}
    assert bad(["--check"]) == 0
    assert {p.name: p.stat().st_mtime_ns for p in d.iterdir() if p.is_file()} != before


def test_generator_does_not_read_live_registry_fix_or_calc_code():
    for mod in (R, SD):
        src = open(mod.__file__, encoding="utf-8").read()
        assert "reestr" not in src and "stat import" not in src and "REESTR" not in src and "FIX_h" not in src and "calc import" not in src and "import calc" not in src, mod.__name__


def test_code_sha_in_report_comes_from_decision_snapshot_and_mutant_is_caught(tmp_path, monkeypatch):
    d = copy_dir(tmp_path, monkeypatch)
    dec = json.loads((d / "decision.json").read_text(encoding="utf-8"))
    assert dec["code_sha"][:12] in (d / "S7_DEV.md").read_text(encoding="utf-8")
    bad = mutant(R.dev_md, "dec['code_sha'][:12]", "S.code_sha()[:12]")  # sha живого модуля
    monkeypatch.setattr(S, "code_sha", lambda: "f" * 64)  # код «изменился» после расчёта
    assert bad(R.load()) != (d / "S7_DEV.md").read_text(encoding="utf-8")  # мутант расходится с файлом — проверка его ловит
    assert R.main(["--check"]) == 0  # честный генератор от живого кода не зависит


def test_substituted_number_in_decision_and_in_text_is_caught(tmp_path, monkeypatch, capsys):
    d = copy_dir(tmp_path, monkeypatch)
    assert R.main(["--check"]) == 0
    t = (d / "SPEC_MIN.md").read_text(encoding="utf-8")
    (d / "SPEC_MIN.md").write_text(t.replace("| 26 |", "| 25 |", 1), encoding="utf-8")
    assert R.main(["--check"]) == 1
    (d / "SPEC_MIN.md").write_text(t, encoding="utf-8")
    dec = json.loads((d / "decision.json").read_text(encoding="utf-8"))
    dec["h5"]["steps"][0]["loss_pct"] += 0.01
    (d / "decision.json").write_text(json.dumps(dec, indent=1, ensure_ascii=False), encoding="utf-8")
    assert R.main(["--check"]) == 1 and "S7_DEV.md" in capsys.readouterr().out


def test_each_version_in_report_has_formula_params_features_loss_years_tickers():
    need_files()
    text = (S.DOCS / "S7_DEV.md").read_text(encoding="utf-8")
    dec = json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))
    n = sum(len(dec[f"h{h}"]["steps"]) + len(dec[f"h{h}"]["controls"]) for h in S.HS)
    assert text.count("\\hat F_{i,t+") == n and "признаков" in text and "параметров" in text and "лет лучше" in text and "бумаг лучше" in text
    for h in S.HS:
        for s in dec[f"h{h}"]["steps"] + dec[f"h{h}"]["controls"]:
            assert f"#### {s['id']}" in text and f"| {s['id']}" in text


def test_harrv_rows_marked_control_and_not_recommended():
    need_files()
    text = (S.DOCS / "S7_DEV.md").read_text(encoding="utf-8")
    rows = [x for x in text.splitlines() if x.startswith("| T1S7.") and f"{S.CONTROL}" in x.split("|")[1]]  # строки таблиц версий (разд. 1)
    assert len(rows) == 2 and all(R.CONTROL_NOTE in x for x in rows)
    dec = json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))
    for h in S.HS:
        rec = dec[f"h{h}"]["recommended"]
        assert rec["cand"] != S.CONTROL and S.build(h, rec["cand"]).jump if rec["cand"] != "BASE" else S.base_spec(h).jump


def fake_dec(exhausted: bool) -> dict:
    st = lambda c, acc, loss, up: {"cand": c, "id": f"T1S7.h1.{c}", "accepted": acc, "cond_a": loss <= 0.5, "cond_b": up <= 1.0, "r_cond_a": True, "r_cond_b": True, "loss_pct": loss, "upper90_pct": up,  # noqa: E731
                                   "r_loss_pct": 0.0, "r_upper90_pct": 0.1, "params": 4, "slopes": 2, "hyper": 0, "components": 1, "refits": 5, "role": "select"}
    steps = [st("E2", not exhausted, 0.7 if exhausted else 0.2, 1.4 if exhausted else 0.7), st("G94", False, 26.0, 34.0)]
    base = st("BASE", False, 0.4, 0.8) | {"id": "T1S5.h1.Z.K1E1", "params": 5, "m17_simple": 0.2847, "role": "base"}
    rec = base | {"exhausted": True} if exhausted else steps[0] | {"exhausted": False, "selected_kl": "KL0", "m17_simple": 0.2847}
    return {"steps": steps, "base": base, "controls": [st("HARRV", False, 0.4, 0.8) | {"m17_simple": 0.2847, "role": "control"}], "recommended": rec}


def test_exhausted_sentence_is_written_when_nothing_accepted_and_only_then():
    ex = "\n".join(R.verdict(fake_dec(True), 1))
    assert R.EXHAUSTED in ex and all(f"- {c}" in ex.replace("  - ", "- ") for c in ("E2", "G94")) and "0.70" in ex
    assert R.EXHAUSTED not in "\n".join(R.verdict(fake_dec(False), 1))
    bad = mutant(R.verdict, 'if rec["exhausted"]:', "if False:")
    with pytest.raises(Exception):
        assert R.EXHAUSTED in "\n".join(bad(fake_dec(True), 1))


def test_equation_known_answer():
    e2, g, p6, base5 = S.build(1, "E2"), S.build(1, "G94"), S.build(5, "P6"), S.base_spec(5)
    assert r"\beta\left(\ln RV^d_{i,t}+\ln RV^w_{i,t}+\ln RV^m_{i,t}\right)" in SD.equation(e2) and r"\beta_d" not in SD.equation(e2) and r"\gamma\ln J_{i,t}" in SD.equation(e2)
    assert r"\beta\ln\mathrm{EWMA}_\lambda(RV)_{i,t}" in SD.equation(g) and "0.94" in SD.notes(g) and r"\alpha+" in SD.equation(g)
    assert r"\alpha_{g(i)}" in SD.equation(p6) and "6 групп" in SD.notes(p6) and r"\alpha_i+" in SD.equation(base5) and r"\beta_{wm}" in SD.equation(base5)
    assert r"\tfrac12\hat\sigma^2" in SD.forecast(e2, "KL0") and "c_d" not in SD.forecast(e2, "KL0")
    assert "c_d" in SD.forecast(p6, "KL1") and r"\tfrac12" not in SD.forecast(p6, "KL1") and "КЛ1" in SD.forecast(p6, "KL1")
    assert r"RV_{i,t+5}" in SD.equation(p6) and r"RV_{i,t+1}" in SD.equation(e2)


def test_spec_min_has_before_after_for_both_horizons():
    need_files()
    text = (S.DOCS / "SPEC_MIN.md").read_text(encoding="utf-8")
    assert text.count("### Модель до") == 2 and text.count("### Модель после") == 2 and text.count("| параметров |") == 2 and text.count("| признаков |") == 2
