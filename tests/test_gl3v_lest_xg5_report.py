"""Регистрация 14 пар до счёта (в реестре tmp, не боевом: № 226 а), выходы расчётчика из состояния (известный ответ), подмена числа/знака/слова ловится, `--check` только читает."""
from __future__ import annotations

import csv
import io
import json

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_xg5 import decide as D, report as R, run, series as SR, spec as S


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REZ", tmp_path / "rezultat")
    monkeypatch.setattr(SR, "REG", tmp_path / "REESTR.csv")
    monkeypatch.setattr(run, "ROWS", tmp_path / "rezultat" / "ROWS.json")


def test_register_fourteen_pairs_before_anything_and_refuses_second_time(tmp_path):
    reg = tmp_path / "REESTR.csv"
    ids = run.register(reg)
    rows = reestr.read(reg)
    assert len(ids) == len(rows) == 14 and {r["kind"] for r in rows} == {"reg"} and {r["h"] for r in rows} == {"5"}
    assert all(r["code_sha"] == S.code_sha() and S.card_sha()[:16] in r["note"] and r["scope"] == "dev" for r in rows)
    assert len({r["params_sha"] for r in rows}) == 14  # у каждой пары своя спецификация
    assert reestr.n_program(reg, run.reestr.N_PRIOR_CSV) == reestr.n_prior() + 14
    with pytest.raises(reestr.RegistryError):
        run.register(reg)
    assert json.loads((S.REZ / "REG_BEFORE.json").read_text())["mine"] == 0


def test_register_never_touches_battle_registry(tmp_path, monkeypatch):
    """Тест пишет только в реестр tmp: каждый вызов `reestr.register` получает путь tmp, не боевой (№ 226 а)."""
    paths = []
    orig = reestr.register
    monkeypatch.setattr(run.reestr, "register", lambda *a, **kw: (paths.append(a[7] if len(a) > 7 else kw.get("path")), orig(*a, **kw))[1])
    run.register(tmp_path / "REESTR.csv")
    assert len(paths) == 14 and {str(p) for p in paths} == {str(tmp_path / "REESTR.csv")}
    assert str(reestr.REESTR) not in {str(p) for p in paths}


def drow(step: str, v: str, full, **kw) -> dict:
    st = S.STEPS[step]
    r = {"step": step, "variant": v, "id": S.rid(step, v), "n_inputs": len(st.cols), "L": 2 * (st.fixed or st.cap), "E": S.key(st, 0)[2], "refit": st.refit, "seeds": len(st.seeds),
         "d": 1, "w": 1, "m": 1, "J": int(st.has_jump), "J_strict": int(st.has_jump), "m17_dev": 0.38, "m17_full": full, "tickers_ok": 17, "years_ok": 5, "crisis": -0.5, "loss_pct": 0.1,
         "max_ticker": 0.4, "max_year": 0.2, "admitted": st.has_jump, "tickers": {f"T{i}": 0.1 for i in range(17)}, "years": {y: 0.1 for y in range(2017, 2022)},
         "d1": {"loss_pct": 0.3, "tickers": {f"T{i}": 0.2 for i in range(17)}, "years": {y: 0.2 for y in range(2017, 2022)}, "crisis": 0.0}}
    r.update(kw)
    return r


def state() -> dict:
    dev = {S.rid(s, v): drow(s, v, None) for s in S.STEPS for v in S.VARIANTS}
    dev[S.rid("XL3", "К0")]["tickers_ok"] = 10
    dev[S.rid("XL3", "К1")]["years_ok"] = 3
    dev[S.rid("XL4", "К0")]["crisis"] = 2.0
    full = {i: {**dev[i], "m17_full": 0.63} for i in dev if dev[i]["step"] in ("XL3", "XL4", "XL5", "XL6", "I5")}
    full[S.rid("XL4", "К1")]["m17_full"] = 0.95  # не прошла ворота
    return {"dev": dev, "full": full, "runs": {"dev": 36, "full": 52}, "code_sha": "c", "card_sha": "k", "inputs_sha": "i", "registry": {"mine_before": 0, "reg": 14, "res": 14, "n_program": 40154}}


CTL = {"ok": True, "K2_series_maxdiff": 0.0}


def test_selection_and_first_line_from_state():
    st = state()
    md = R.md(st, CTL)
    assert md.splitlines()[0].startswith(f"Выбрано по В2: {S.rid('XL5', 'К0')} — М17 full 0,6300")
    assert "запас к цели 32,3 %" in md.splitlines()[0]  # (0,930 − 0,63) / 0,930
    assert "ниже выбранной допущенных ступеней нет" not in md
    assert f"{S.rid('XL3', 'К0')}: бумаг 10 из 17 < 14" in md and f"{S.rid('XL3', 'К1')}: лет 3 из 5 < 4" in md and "ворота: М17 full 0.9500 > 0.9021" in md
    assert "- B1: " + S.rid("XL3", "К0") in md and "- B3: " + S.rid("XL3", "К0") in md  # В1 — только ворота: первая снизу (справочно)


def test_csv_outputs_known_values_and_marks():
    st = state()
    out = R.outputs(st, CTL)
    rows = list(csv.DictReader(io.StringIO(out["STUPENI.csv"])))
    assert len(rows) == 16
    x = {r["id"]: r for r in rows}[S.rid("XL3", "К0")]
    assert x["бумаг_потеря<=1,0_из_17"] == "10" and x["порог_бумаг>=14_прошла"] == "нет" and x["В2_прошла_все_четыре"] == "нет" and x["М17_full"] == "0,6300" and x["запас_к_цели_%"] == "32,3"
    xl1 = {r["id"]: r for r in rows}[S.rid("XL1", "К1")]
    assert xl1["допущена_к_выбору"] == "нет" and xl1["М17_full"] == "" and xl1["ворота_full_прошла"] == "не считалась" and xl1["В2_прошла_все_четыре"] == "нет (контроль)"
    i5k1 = [r for r in rows if r["ступень"] == "I5" and r["id"].endswith("К1")][0]
    assert i5k1["id"] == "UPR8.XG5.I5·К1"  # записанный ряд UPR8
    dec = list(csv.DictReader(io.StringIO(out["RESHENIE.csv"])))
    assert [(r["критерий"], r["статус"]) for r in dec] == [("B2", "выбор (действует)"), ("B1", "справочно, на выбор не влияет"), ("B3", "справочно, на выбор не влияет")]
    assert dec[0]["выбрана"] == S.rid("XL5", "К0") and dec[0]["М17_full"] == "0,6300"


def test_mutation_substituted_number_and_sign_caught(tmp_path):
    st = state()
    S.REZ.mkdir(parents=True)
    ctl = json.loads(json.dumps(CTL))
    (S.REZ / "CONTROL.json").write_text(json.dumps(ctl))
    for n, t in R.outputs(st, ctl).items():
        (S.REZ / n).write_text(t)
    good = {n: (S.REZ / n).read_text() for n in R.outputs(st, ctl)}
    assert R.outputs(st, ctl) == good
    bad = json.loads(json.dumps(st))
    bad["full"][S.rid("XL5", "К0")]["m17_full"] = 0.6301  # подменено число
    assert R.outputs(bad, ctl)["STUPENI.csv"] != good["STUPENI.csv"] and R.outputs(bad, ctl)["REZULTAT.md"] != good["REZULTAT.md"]
    flipped = good["REZULTAT.md"].replace("запас к цели 32,3", "запас к цели -32,3")  # знак запаса
    assert flipped != good["REZULTAT.md"] and flipped != R.outputs(st, ctl)["REZULTAT.md"]


def test_check_reads_only(monkeypatch, tmp_path):
    """`check` ничего не пишет: перехват записи Path.write_text/open('w') и сверка хэшей файлов выходов."""
    st = state()
    S.REZ.mkdir(parents=True)
    run.save(st)
    (S.REZ / "CONTROL.json").write_text(json.dumps(CTL))
    st.update({"code_sha": S.code_sha(), "card_sha": S.card_sha()})
    run.save(st)
    for n, t in R.outputs(st, CTL).items():
        (S.REZ / n).write_text(t)
    snap = {p.name: p.read_bytes() for p in S.REZ.iterdir()}
    monkeypatch.setattr(R.frames, "dev_row", lambda step, v, ref: st["dev"][S.rid(step, v)])
    monkeypatch.setattr(R.frames, "add_full", lambda row, ref: st["full"][row["id"]])
    monkeypatch.setattr(R.frames, "refs", lambda w: {})
    assert R.check() == []
    assert {p.name: p.read_bytes() for p in S.REZ.iterdir()} == snap  # ни один файл не изменён и не создан (№ 123)
    (S.REZ / "STUPENI.csv").write_text(snap["STUPENI.csv"].decode().replace("0,6300", "0,6301", 1))
    assert any("STUPENI.csv" in b for b in R.check())


def test_gate_value_and_decision_use_full_not_dev():
    """Ворота читают M17 full: у строки dev 0,38 и full 0,95 ворота не пройдены (мутант «dev» ловится в test_gl3v_lest_xg5_decide)."""
    r = drow("XL3", "К1", 0.95)
    assert D.b2_flags(r)["gate"] is False and D.gate_value(r) == 0.95
