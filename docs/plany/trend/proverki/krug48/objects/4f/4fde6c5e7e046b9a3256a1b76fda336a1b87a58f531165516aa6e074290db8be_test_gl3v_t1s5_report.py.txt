"""T1S5: отчёты — генератор совпадает с файлами; `--check` ничего не пишет (мутант «check пишет» ловится); неизвестный флаг — отказ без записи; живых данных реестра и FIX генератор не читает;
подмена числа ловится; фраза об исчерпании упрощения и формулы — по известному ответу; HAR-RV только «контроль, не замена»."""
from __future__ import annotations

import inspect
import json
import shutil
import textwrap

import pytest

from models_v2.gl3v.t1s5 import report as R, spec as S, specdoc as SD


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
    d = tmp_path / "S5"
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
    assert {p.name: p.stat().st_mtime_ns for p in d.iterdir() if p.is_file()} != before  # проверка записи по mtime видит мутанта


def test_generator_does_not_read_live_registry_fix_or_code():
    for mod in (R, SD):
        src = open(mod.__file__, encoding="utf-8").read()
        assert "reestr" not in src and "stat import" not in src and "SS." not in src, mod.__name__


def test_substituted_number_in_decision_and_in_text_is_caught(tmp_path, monkeypatch, capsys):
    d = copy_dir(tmp_path, monkeypatch)
    assert R.main(["--check"]) == 0
    t = (d / "SPEC_MIN.md").read_text(encoding="utf-8")
    (d / "SPEC_MIN.md").write_text(t.replace("| 26 |", "| 25 |", 1), encoding="utf-8")
    assert R.main(["--check"]) == 1
    (d / "SPEC_MIN.md").write_text(t, encoding="utf-8")
    dec = json.loads((d / "decision.json").read_text(encoding="utf-8"))
    dec["h1"]["steps"][1]["loss_pct"] += 0.01
    (d / "decision.json").write_text(json.dumps(dec, indent=1, ensure_ascii=False), encoding="utf-8")
    assert R.main(["--check"]) == 1 and "S5_DEV.md" in capsys.readouterr().out


def test_each_version_in_report_has_formula_params_features_loss_years_tickers():
    need_files()
    text = (S.DOCS / "S5_DEV.md").read_text(encoding="utf-8")
    dec = json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))["h1"]
    assert text.count("\\hat F_{i,t+1}") == len(dec["steps"]) and "признаков" in text and "параметров" in text and "лет лучше" in text and "бумаг лучше" in text
    for s in dec["steps"]:
        assert f"### {s['id']}" in text and f"| {s['id']} |" in text


def test_harrv_rows_marked_control_and_not_recommended():
    need_files()
    text = (S.DOCS / "S5_DEV.md").read_text(encoding="utf-8")
    rows = [x for x in text.splitlines() if x.startswith("|") and ("T1S.S1" in x or "T1S2.R1" in x)]
    assert rows and all("контроль, не замена" in x for x in rows)
    rec = json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))["h1"]["recommended"]
    assert rec["cand"] not in ("T1S.S1", "T1S2.R1") and S.has_jump(R.spec_of(rec["cand"]).regs)


def fake_dec(exhausted: bool) -> dict:
    st = lambda c, p, loss, up: {"cand": c, "id": f"T1S5.h1.{c}", "passed": p, "cond_a": loss <= 0.5, "cond_b": up <= 1.0, "loss_pct": loss, "upper90_pct": up, "params": 6, "components": 2, "refits": 5, "slopes": 4}  # noqa: E731
    steps = [st("R1", True, 0.09, 0.68), st("K1", exhausted is False, 0.7 if exhausted else 0.2, 1.4 if exhausted else 0.7), st("E1", False, 0.9, 1.3), st("R3", False, 1.1, 1.7)]
    return {"steps": steps, "recommended": (steps[0] if exhausted else steps[1]) | {"exhausted": exhausted, "selected_kl": "KL1", "refits": 5, "params": 6, "components": 2}}


def test_exhausted_sentence_is_written_when_nothing_passed_and_only_then():
    ex = "\n".join(R.verdict(fake_dec(True)))
    assert R.EXHAUSTED == "HAR-J h1: упрощение исчерпано на версии Cj-R1 (6 параметров)" and R.EXHAUSTED in ex
    assert all(f"- {c}" in ex for c in ("K1", "E1", "R3")) and "0.70" in ex
    assert R.EXHAUSTED not in "\n".join(R.verdict(fake_dec(False)))
    bad = mutant(R.verdict, 'if rec["exhausted"]:', "if False:")
    with pytest.raises(Exception):
        assert R.EXHAUSTED in "\n".join(bad(fake_dec(True)))


def test_equation_known_answer():
    e = SD.equation(S.build(("E1",)))
    assert r"\beta_{wm}\left(\ln RV^w_{i,t}+\ln RV^m_{i,t}\right)" in e and r"\beta_w\ln" not in e and r"\gamma\ln J_{i,t}" in e
    assert r"\tfrac12\hat\sigma^2" in SD.forecast(S.build(("K1",)), "KL0") and r"c_d" not in SD.forecast(S.build(("K1",)), "KL0")
    assert r"c_d" in SD.forecast(S.build(()), "KL1") and r"\tfrac12" not in SD.forecast(S.build(()), "KL1")
