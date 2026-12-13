"""S-T-DOC, тестировщик: самосогласованные мутации генератора `t_doc` (отчёт пересобран мутантом, sha таблиц в tmp-копии ключа обновлён) — ловят независимые проверки, а не простое «отчёт ≠ пересборке».
Мутации: «подтверждено» / «лучше» при p Холма ≥ 0,05 или Δ ≥ 0 (№ 158, 125, 140); снято раскрытие W.G6 / сменена первая строка (№ 180, разд. 9.6); число вписано в исходник генератора (№ 138); `--check` пишет файл (№ 123).
Читаются настоящие таблицы и ключ (копии в tmp)."""
import csv
import hashlib
import json
import runpy
import shutil
import sys

import pytest

from models_v2.s18 import t_doc as D
from models_v2.s18 import t_doc_fmt as F
from models_v2.s18 import t_eval as E

REP, NAME = E.REP, D.REPORT


@pytest.fixture
def env(tmp_path):
    r = tmp_path / "rep"
    r.mkdir()
    for pat in ("S_TL_*.csv", "S_T_C0.csv", "S_T_DATA.md", "GATES_T_*.md", NAME):
        for p in REP.glob(pat):
            shutil.copyfile(p, r / p.name)
    ck = tmp_path / "CHECKPOINT.json"
    ck.write_text(E.CKPT.read_text(encoding="utf-8"), encoding="utf-8")
    return r, ck


def mutate_stats(r, ck, row_hyp, new_verdict):
    """verdict строки main в `S_TL_STATS.csv` (csv-модулем) + sha таблицы в tmp-ключе: самосогласованная мутация таблицы"""
    p = r / "S_TL_STATS.csv"
    raw = p.read_text(encoding="utf-8").split("\n")
    com = [l for l in raw if l.startswith("#")]
    rows = list(csv.reader([l for l in raw if l and not l.startswith("#")]))
    vi, hi, ki = rows[0].index("verdict"), rows[0].index("hypothesis"), rows[0].index("kind")
    hit = [x for x in rows[1:] if x[ki] == "main" and x[hi] == row_hyp]
    assert len(hit) == 1
    hit[0][vi] = new_verdict
    with p.open("w", encoding="utf-8", newline="") as f:
        f.write("\n".join(com) + "\n")
        csv.writer(f, lineterminator="\n").writerows(rows)
    cp = json.loads(ck.read_text(encoding="utf-8"))
    cp["S.T.eval"]["outputs"]["S_TL_STATS.csv"] = hashlib.sha256(p.read_bytes()).hexdigest()
    ck.write_text(json.dumps(cp, ensure_ascii=False), encoding="utf-8")
    (r / NAME).write_text(D.current(r, ck), encoding="utf-8")


def test_control_honest_tmp_copy_with_own_key_passes(env):
    r, ck = env
    assert D.check(r, ck) == []


@pytest.mark.parametrize("hyp,verdict", [("S-RCKT|S-RCK", "лучше S-RCK; подтверждено"), ("S-RCKT|S-RCD", "лучше S-RCD; подтверждено"), ("S-RCKT|S-RCD", "численно лучше S-RCD; не подтверждено")])
def test_mut_verdict_inconsistent_with_p_holm_or_delta_sign_caught(env, hyp, verdict):
    r, ck = env
    mutate_stats(r, ck, hyp, verdict)
    assert (r / NAME).read_text(encoding="utf-8") == D.current(r, ck)        # отчёт согласован с мутантной таблицей
    assert D.check(r, ck), "формулировка не сверяется с Δ и p Холма: %s" % verdict


def test_mut_generator_without_wg6_disclosure_caught(env, monkeypatch):
    r, ck = env
    real0 = D.section0
    monkeypatch.setattr(D, "section0", lambda cp, rep: [l for l in real0(cp, rep) if "W.G6" not in l])
    (r / NAME).write_text(D.current(r, ck), encoding="utf-8")
    t = (r / NAME).read_text(encoding="utf-8")
    assert t.find("W.G6 (б) красный") > t.find("\n| ряд |")                     # раскрытия до таблиц нет (остались только упоминания в таблице решений)
    assert D.check(r, ck)


def test_mut_generator_first_line_changed_caught(env, monkeypatch):
    r, ck = env
    monkeypatch.setattr(D, "FIRST", "исследовательский результат; гипотеза выбрана заранее")
    (r / NAME).write_text(D.current(r, ck), encoding="utf-8")
    monkeypatch.undo()
    assert D.check(r, ck)


def test_mut_generator_claims_parameters_recovered_caught(env, monkeypatch):
    r, ck = env
    real0 = D.section8
    monkeypatch.setattr(D, "section8", lambda t: real0(t) + ["Параметры δ̂ восстановлены надёжно."])
    (r / NAME).write_text(D.current(r, ck), encoding="utf-8")
    monkeypatch.undo()
    assert D.check(r, ck)


def test_mut_hand_typed_number_in_generator_source_caught(tmp_path, monkeypatch):
    assert D.sources_clean() == []
    src = D.SELF[0].read_text(encoding="utf-8")
    for add in ("\nANS = 'S-RCKT лучше на -0.4123 %'\n", "\nX = 0.2150\n"):
        m = tmp_path / "t_doc_mut.py"
        m.write_text(src + add, encoding="utf-8")
        monkeypatch.setattr(D, "SELF", [m])
        assert D.sources_clean()


def test_mut_check_that_writes_report_is_caught_by_main_guard(env, monkeypatch, capsys):
    r, ck = env
    monkeypatch.setattr(F, "REP", r)
    monkeypatch.setattr(F, "CKPT", ck)
    monkeypatch.setattr(sys, "argv", ["t_doc", "--check"])
    with pytest.raises(SystemExit) as ok:
        runpy.run_module("models_v2.s18.t_doc", run_name="__main__")            # честный запуск на копии
    assert ok.value.code == 0 and "ok" in capsys.readouterr().out
    real_load = F.load

    def writing_load(rep=r):
        (r / NAME).write_text("подмена\n", encoding="utf-8")                      # мутант: проверка пишет отчёт
        return real_load(rep)
    monkeypatch.setattr(F, "load", writing_load)
    with pytest.raises(SystemExit) as mut:
        runpy.run_module("models_v2.s18.t_doc", run_name="__main__")
    assert mut.value.code == 1 and "изменил отчёт" in capsys.readouterr().out
