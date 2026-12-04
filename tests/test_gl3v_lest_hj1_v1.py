"""LEST HJ1, В1-Ж348: правило выбора на синтетической таблице с известным ответом и мутанты (подмена исходника `v1.py`): «недопущенная ступень (без m) выбрана», «выбор по минимуму М17 вместо первой»,
«порог устойчивости отсекает», «ворота по dev», «допущена ступень с одной оценкой / переоценкой реже 2 лет»; sha карточки до раздела 11 (регистрация 03.12) не ломается дописанным разделом."""
from __future__ import annotations

import inspect
import types

import pytest

from models_v2.gl3v.lest_hj1 import spec as S, v1

GATE = 0.4656
OLD_CARD_SHA = "5159d720eea21f19"


def mutate(module, *pairs):
    src = inspect.getsource(module)
    for old, new in pairs:
        assert src.count(old) == 1, f"в исходнике {src.count(old)} вхождений {old!r}"
        src = src.replace(old, new)
    mod = types.ModuleType(module.__name__ + "_mut")
    mod.__package__, mod.__file__ = module.__package__, module.__file__
    exec(compile(src, module.__file__, "exec"), mod.__dict__)
    return mod


def row(n, name, full, *, dev=0.30, d=True, w=True, m=True, J=True, reest=2, stable=True) -> dict:
    return {"n": n, "name": name, "d": d, "w": w, "m": m, "J": J, "reest_years": reest, "m17_dev": dev, "m17_full": full, "stable": stable}


def table(full_b=0.50) -> list:
    """Лестница: R9-подобная (одна оценка, раньше всех) · A без w, m (проходит ворота) · B (ворота не проходит) · C (первая допущенная, проходящая; нестабильна) · D (минимум М17, стабильна) · R3-подобная (реже 2 лет)."""
    return [row(0, "R9like", 0.37, reest=None), row(1, "A", 0.40, w=False, m=False), row(2, "B", full_b), row(3, "C", 0.45, stable=False), row(4, "D", 0.30), row(5, "R3like", 0.31, reest=3)]


def known(m) -> list:
    bad = []

    def chk(cond, msg):
        if not cond:
            bad.append(msg)
    chk(m.choose(table(), GATE) == "C", "выбрана первая допущенная, проходящая ворота (не A без w, m; не R9-подобная; не минимум D)")
    chk(m.choose(table(0.4656), GATE) == "B", "граница: М17 full ровно 0,4656 проходит")
    chk(m.choose(table(0.4657), GATE) == "C", "0,4657 не проходит ворота")
    chk(m.choose([row(1, "B", 0.50), row(2, "C", 0.49)], GATE) is None, "нет проходящей — None")
    chk(m.choose([row(1, "B", 0.50, dev=0.30), row(2, "C", 0.40, dev=0.50)], GATE) == "C", "ворота — по full, а не по dev")
    chk(m.choose([row(1, "R3like", 0.30, reest=3), row(2, "E", 0.40)], GATE) == "E", "переоценка реже 2 лет не допущена (даже если она первая и проходит)")
    chk(m.choose(table()[::-1], GATE) == "C", "порядок — по номеру ступени, а не по расположению строк")
    chk(not m.admitted(row(1, "x", 0.3, m=False)) and not m.admitted(row(1, "x", 0.3, J=False)) and not m.admitted(row(1, "x", 0.3, reest=3)) and not m.admitted(row(1, "x", 0.3, reest=None)), "допуск: нужны d, w, m, J и переоценка ≤ 2 лет")
    chk(m.admitted(row(1, "x", 0.3, reest=1)) and m.admitted(row(1, "x", 0.3, reest=2)), "допуск: раз в год и раз в 2 года проходят")
    return bad


def test_rule_known_answers_honest():
    assert known(v1) == []


MUTANTS = {
    "недопущенная_ступень_без_m_выбрана": (('if admitted(r) and r["m17_full"] <= gate:', 'if r["m17_full"] <= gate:'),),
    "выбор_по_минимуму_М17_вместо_первой": (('    for r in sorted(rows, key=lambda r: r["n"]):\n        if admitted(r) and r["m17_full"] <= gate:\n            return r["name"]\n    return None',
                                            '    c = [r for r in rows if admitted(r) and r["m17_full"] <= gate]\n    return min(c, key=lambda r: r["m17_full"])["name"] if c else None'),),
    "порог_устойчивости_отсекает": (('if admitted(r) and r["m17_full"] <= gate:', 'if admitted(r) and r["m17_full"] <= gate and r["stable"]:'),),
    "ворота_по_dev": (('r["m17_full"] <= gate:', 'r["m17_dev"] <= gate:'),),
    "одна_оценка_допущена": (('r["reest_years"] is not None and r["reest_years"] <= REEST_MAX', "True"),),
    "переоценка_реже_2_лет_допущена": (('r["reest_years"] <= REEST_MAX', 'r["reest_years"] <= 3'),),
    "порядок_по_расположению_строк": (('sorted(rows, key=lambda r: r["n"])', "rows"),),
    "граница_строго_меньше": (('r["m17_full"] <= gate', 'r["m17_full"] < gate'),),
}


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_is_caught(name):
    assert known(mutate(v1, *MUTANTS[name])), f"мутант {name} не пойман"


def test_card_sha_before_section_11_is_registration_sha():
    assert S.card_sha()[:16] == OLD_CARD_SHA  # карточка с разделом 11 даёт sha регистрации 03.12


def test_card_sha_changes_with_text_before_section_11_but_not_after(tmp_path, monkeypatch):
    text = S.CARD.read_text(encoding="utf-8")
    head, tail = text.split(S.CARD_TAIL)[0], text.split(S.CARD_TAIL)[1]
    p = tmp_path / "L.md"
    p.write_text(head + S.CARD_TAIL + tail, encoding="utf-8")
    monkeypatch.setattr(S, "CARD", p)
    base = S.card_sha()
    p.write_text(head + S.CARD_TAIL + tail + "ещё строка в разделе 11\n", encoding="utf-8")
    assert S.card_sha() == base  # правка раздела 11 sha до счёта не меняет
    p.write_text(head.replace("0,4656", "0,4657", 1) + S.CARD_TAIL + tail, encoding="utf-8")
    assert S.card_sha() != base  # правка порога до раздела 11 — меняет
    p.write_text(head + "\n", encoding="utf-8")
    assert S.card_sha() == base  # файл без раздела — sha всего файла (прежнее определение)


def test_ladder_admission_is_e2_and_k1e1_only_and_all_reestimate_every_two_years():
    adm = [s.name for s in S.ALL if v1.admitted({"d": s.flags["d"], "w": s.flags["w"], "m": s.flags["m"], "J": s.flags["J"], "reest_years": v1.meta(s.name)["reest_years"]})]
    assert adm == ["E2", "K1E1"]
    assert v1.meta("R9")["reest_years"] is None and not v1.admitted({**{c: True for c in "dwmJ"}, "reest_years": None})  # R9 — одна оценка: не ступень
    assert v1.meta("FINAL")["reest_years"] == 1 and (v1.meta("FINAL")["est_dev"], v1.meta("FINAL")["est_full"]) == (130, 234)


def test_estimates_are_params_times_anchors():
    for s in S.ALL:
        m = v1.meta(s.name)
        assert (m["est_dev"], m["est_full"]) == (s.params * 3, s.params * 5)  # якоря dev 2017, 2019, 2021; full — ещё 2023, 2025
    assert (v1.meta("R9")["est_dev"], v1.meta("R9")["est_full"], v1.meta("R9")["params"]) == (5, 5, 5)


def test_v1_modules_never_touch_2026_or_forward_data():
    for mod in (v1, __import__("models_v2.gl3v.lest_hj1.v1_out", fromlist=["x"])):  # v1_text только упоминает «не открывались» в отчёте
        src = inspect.getsource(mod)
        assert "data/fwd" not in src and "OTL" not in src and "test_locked" not in src, mod.__name__
