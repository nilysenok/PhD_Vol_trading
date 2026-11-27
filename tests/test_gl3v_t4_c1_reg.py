"""T4-T: реестр цикла 1 — регистрация ДО расчёта (check_reg по id, не по позиции: № 164, 178), состав register_all, порядок
`register_abl` → `ablations`, перезапись файлов отказана. Реальный реестр только читается; запись — подменой `reestr.register/read`."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from tests.gl3v_t4_helpers import caught, mutant, real

O, RUN, LD, FIN, D = real("c1_out"), real("c1_run"), real("c1_ladder"), real("c1_final"), real("c1_data")
HS = ("1", "5", "22")


def _reg_rows(ids):
    return [dict(kind="reg", id=i, team="T4", cycle="C1", h=h) for i in ids for h in HS]


def _res(i, h="1", team="T4"):
    return dict(kind="res", id=i, team=team, cycle="C1", h=h)


IDS = [i for i, _ in O.all_ids("fail")]


def _check_reg_cases(O_, mp):
    def probs(rows):
        mp.setattr(reestr, "read", lambda path=None: rows)
        return O_.check_reg("fail")
    regs = _reg_rows(IDS)
    assert probs(regs) == []
    assert probs(regs + [_res(IDS[0])]) == []
    inter = [r for i in IDS for r in (_reg_rows([i]) + [_res(i)])]          # результат первой пары раньше регистрации последней — норма
    assert probs(inter) == [], "проверка по id, не по позиции строки"
    bad = probs([_res(IDS[3])] + regs)
    assert any("результат до регистрации" in p for p in bad), bad
    assert probs([_res(IDS[3], team="T1")] + regs) == [], "результат чужой команды не считается"
    miss = probs(regs[:-1])
    assert len(miss) == 1 and "не зарегистрировано" in miss[0] and "h=22" in miss[0], miss


def test_check_reg_known_cases(monkeypatch):
    _check_reg_cases(O, monkeypatch)


@pytest.mark.parametrize("tag,old,new", [
    ("res_before_reg_ignored", "elif key not in seen:", "elif False:"),
    ("missing_not_reported", "if (i, h) not in reg]", "if False]"),
])
def test_check_reg_mutants_caught(monkeypatch, tag, old, new):
    assert caught(_check_reg_cases, mutant("c1_out", (old, new), tag="reg_" + tag), monkeypatch), tag


# ---------- register_all / register_abl ----------
def _register_all_check(O_, mp):
    got = []
    mp.setattr(reestr, "register", lambda id, team, cycle, scope, code_sha, params_sha, note="", path=None, *, h: got.append(
        dict(id=id, team=team, cycle=cycle, scope=scope, code=code_sha, params=params_sha, note=note, h=h)))
    n = O_.register_all("fail")
    assert n == len(got) == 3 * len(O_.all_ids("fail"))
    assert len({(g["id"], g["h"]) for g in got}) == n, "дубль пары"
    assert {g["h"] for g in got} == {1, 5, 22}
    assert all((g["team"], g["cycle"], g["scope"]) == ("T4", "C1", "dev") for g in got)
    assert {g["id"] for g in got if "role=reserved" in g["note"]} == {"T4.V7"}, "резерв V7 — три пары, без расчёта"
    assert len({g["params"] for g in got}) == n, "params_sha различает пары"
    return got


def test_register_all_composition_and_mutants(monkeypatch):
    got = _register_all_check(O, monkeypatch)
    assert {g["code"] for g in got} == {O.code_sha()}
    assert caught(_register_all_check, mutant("c1_out", ("H = (1, 5, 22)", "H = (1, 5)"), tag="reg_h2"), monkeypatch)
    assert caught(_register_all_check, mutant("c1_out", ('"T4", "C1", "dev", cs', '"T4", "C1", "full", cs'), tag="reg_full"), monkeypatch)


def _abl_reg_check(O_, mp):
    got = []
    mp.setattr(reestr, "register", lambda id, team, cycle, scope, code_sha, params_sha, note="", path=None, *, h: got.append((id, h, note)))
    chain = ["P1", "X1", "L1", "W1", "U1", "D1", "G1"]
    ids = O_.register_abl(chain, 5, "C", "fail")
    assert [n for n, _ in ids] == chain[:6] and len(got) == 6, "≤ 6 абляций на горизонт"
    assert all(i.startswith("T4.Fabl-") and i.endswith(".C") and h == 5 for (i, h, _), (_, i) in zip(got, ids))


def test_register_abl_composition(monkeypatch):
    _abl_reg_check(O, monkeypatch)
    assert caught(_abl_reg_check, mutant("c1_out", ("for nm in chain[:6]:", "for nm in chain[:7]:"), tag="abl_reg_7"), monkeypatch)


def test_write_new_refuses_overwrite(tmp_path):
    p = tmp_path / "a.csv"
    O.write_new(pd.DataFrame({"x": [1]}), p)
    with pytest.raises(FileExistsError):
        O.write_new(pd.DataFrame({"x": [2]}), p)
    q = tmp_path / "a.md"
    O.write_text_new("1", q)
    with pytest.raises(FileExistsError):
        O.write_text_new("2", q)
    assert p.read_text().split() == ["x", "1"] and q.read_text() == "1"

    def over(O_):
        O_.write_new(pd.DataFrame({"x": [3]}), p)
    with pytest.raises(AssertionError):
        over_mut = mutant("c1_out", ("    if Path(path).exists():\n        raise FileExistsError(f\"{path}: файл существует — перезапись отказана\")\n    Path(path).parent.mkdir(parents=True, exist_ok=True)\n    if str",
                                    "    Path(path).parent.mkdir(parents=True, exist_ok=True)\n    if str"), tag="overwrite_allowed")
        over(over_mut)
        raise AssertionError("мутант перезаписал файл: тест обязан это увидеть")


# ---------- реальный реестр (чтение) ----------
def test_real_registry_complete_and_registered_before_results():
    assert O.check_reg(RUN.branch()) == []
    rows = [r for r in reestr.read() if r["team"] == "T4" and r["cycle"] == "C1"]
    reg = {(r["id"], r["h"]): datetime.fromisoformat(r["time"]) for r in rows if r["kind"] == "reg"}
    res = [(r["id"], r["h"], datetime.fromisoformat(r["time"])) for r in rows if r["kind"] == "res"]
    assert res and all(t >= reg[(i, h)] for i, h, t in res), "результат раньше регистрации по времени"


# ---------- порядок в _unit и run ----------
def _stubbed_unit(mp, calls):
    fr = pd.DataFrame({"date": pd.to_datetime(["2018-01-02", "2018-01-03"]), "ticker": "A", "y": [1.0, 2.0], "tp": pd.to_datetime(["2018-01-03", "2018-01-04"])})
    a = np.zeros(2)
    chans = {"geo": {k: a for k in "HXL"}, "s42": {k: a for k in "HXL"}}
    rec = lambda name, ret: (lambda *x, **k: (calls.append(name), ret)[1])  # noqa: E731
    mp.setattr(LD, "make_frame", lambda *x: fr)
    mp.setattr(LD, "make_channels", lambda *x: chans)
    mp.setattr(LD, "ladder", rec("ladder", dict(b0="H", chain=["D1"], rows=[], logs={}, final={"geo": a}, res={"geo": dict(chans["geo"])}, d1_ch={})))
    mp.setattr(RUN.S, "steps_of", lambda f: [])
    mp.setattr(RUN.S, "top_tercile", lambda *x: np.array([True, False]))
    mp.setattr(RUN.M, "rvc_map", lambda m: {})
    mp.setattr(D, "d1_of", lambda *x, **k: 0.3)
    mp.setattr(FIN, "v1c", lambda *x: (a, []))
    mp.setattr(FIN, "c1_control", lambda *x: a)
    mp.setattr(FIN, "c2_control", rec("c2_control", dict(d1_perm=[0.3], n_le=0, p=0.05)))
    mp.setattr(FIN, "ablations", rec("ablations", []))
    mp.setattr(O, "register_abl", rec("register_abl", [("D1", "T4.Fabl-D1.C")]))
    mp.setattr(RUN.evalq, "align", lambda *x: {})
    mp.setattr(RUN.evalq, "d1", lambda *x, **k: pd.Series({"s": 0.3}))
    return pd.DataFrame({"ticker": ["A", "A"], "date": fr["date"], "rvc": [1e-4, 2e-4]})


def _unit_order(R, mp):
    calls = []
    m10 = _stubbed_unit(mp, calls)
    R._unit(1, "C", "fail", m10)
    assert "register_abl" in calls and "ablations" in calls
    assert calls.index("register_abl") < calls.index("ablations"), "регистрация абляций раньше их расчёта"


def test_unit_registers_ablations_before_computing_them(monkeypatch):
    _unit_order(RUN, monkeypatch)
    old = ('    abl_ids = [] if SMOKE or not chain else O.register_abl(chain, h, scale, br)  # регистрация до расчёта абляций\n'
           '    abl = FIN.ablations(fr, steps, ch["geo"], b0, chain, top, d1_f) if chain else []\n')
    new = ('    abl = FIN.ablations(fr, steps, ch["geo"], b0, chain, top, d1_f) if chain else []\n'
           '    abl_ids = [] if SMOKE or not chain else O.register_abl(chain, h, scale, br)\n')
    assert caught(_unit_order, mutant("c1_run", (old, new), tag="abl_after_calc"), monkeypatch)


@pytest.mark.xfail(strict=True, reason="`c1_run.run` не проверяет регистрацию до расчёта единицы: `_unit` (часы счёта) и запись рядов/pkl идут "
                                       "раньше первого `reestr.record`; при незарегистрированной паре record падает ПОСЛЕ записи pkl, а повторный запуск "
                                       "пропускает единицу («пропуск (есть)») — результат уже не попадёт в реестр")
def test_run_refuses_before_computing_when_unregistered(monkeypatch, tmp_path):
    calls = []
    m10 = _stubbed_unit(monkeypatch, [])
    monkeypatch.setattr(RUN, "branch", lambda: "fail")
    monkeypatch.setattr(RUN, "m10", lambda: m10)
    monkeypatch.setattr(O, "DATA", tmp_path)
    monkeypatch.setattr(reestr, "read", lambda path=None: [])      # реестр пуст: ничего не зарегистрировано

    def unit(h, sc, br, m):
        calls.append((h, sc))
        fr = pd.DataFrame({"date": pd.to_datetime(["2018-01-02"]), "ticker": "A", "y": [1.0], "tp": pd.to_datetime(["2018-01-03"])})
        from collections import defaultdict
        return dict(key=fr, series={"F": np.zeros(1)}, d1=defaultdict(lambda: 0.3), c2=None, abl_ids=[], abl=[])
    monkeypatch.setattr(RUN, "_unit", unit)
    with pytest.raises(Exception):
        RUN.run(only_h=[1])
    assert calls == [] and not list(tmp_path.iterdir()), "расчёт и запись произошли до проверки регистрации"
