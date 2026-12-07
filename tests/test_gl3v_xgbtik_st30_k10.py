"""К10-Л3: правило выбора круга 10 параметром — одна опора o* на три горизонта (карточка круга 10, п. 4): h5 и h22 — `T12_27o*v100`; h1 — лучшая по dev из `12` и `v100`, ничья 0,1 % — `v100`;
`st` и опоры-справки в выбор не входят. Файл `OPORY_K10_dev.csv` называет o* строкой «для деревьев выбрана: <имя>».
Известный ответ — синтетика: у o* на h1 `12` лучше `v100` на 0,05 % (ничья), на других опорах и на `st` dev лучше, но выбирать их нельзя.
Мутанты (каждый пойман): выбор попал на `st`; опора на h1 не та, что на h5 / h22; ничья решена в пользу `12`."""
from __future__ import annotations

import pytest
from test_gl3v_xgbtik_st30_pravilo import GOALS, REF, row

from models_v2.gl3v.xgbtik import st29_forms, st30_kandidaty as K, st30_pravilo as R

OS, OTHER = "lp62g", "l062g"


def world() -> list:
    """Строки пар ролей `vybor` (файл кандидатов запрещает `st` в выборе — здесь он подложен, чтобы правило само его не выбрало)."""
    v = lambda h, o, konstr, dev, **kw: row(h, f"T12_27{o}{konstr}", "T2a", o, konstr, dev, **{"full_a": {1: 0.3, 5: 0.6, 22: 0.8}[h], "t19": {1: 0.2, 5: 0.3, 22: 0.4}[h], **kw})  # noqa: E731
    return [v(1, OS, "12", 0.3000), v(1, OS, "v100", 0.30015), v(1, OTHER, "v100", 0.2900), v(1, "st", "v100", 0.2800),
            v(5, OS, "v100", 0.40), v(5, OTHER, "v100", 0.38), v(5, "st", "v100", 0.36),
            v(22, OS, "v100", 0.60), v(22, OTHER, "v100", 0.58), v(22, "st", "v100", 0.50)]


def picked(rows=None, opora=OS) -> dict:
    out = R.choose(rows or world(), 10, GOALS, REF, opora=opora)
    return {h: (v["row"]["stupen"], v["status"]) for h, v in out.items()}


def test_one_opora_on_three_horizons_and_tie_goes_to_v100():
    got = picked()
    assert got == {1: (f"T12_27{OS}v100", "допущена"), 5: (f"T12_27{OS}v100", "допущена"), 22: (f"T12_27{OS}v100", "допущена")}  # st и OTHER лучше по dev — не выбираются; ничья 0,05 % — v100


def test_h1_not_a_tie_takes_better_dev_even_if_it_is_12():
    rows = [r for r in world() if r["h"] != 1] + [row(1, f"T12_27{OS}12", "T2a", OS, "12", 0.2990, 0.3, 0.2), row(1, f"T12_27{OS}v100", "T2a", OS, "v100", 0.3000, 0.3, 0.2)]
    assert picked(rows)[1][0] == f"T12_27{OS}12"  # 0,33 % лучше — не ничья


def test_opora_is_required_and_candidates_file_cannot_put_st_in_choice():
    with pytest.raises(ValueError, match="опора o\\* не названа"):
        R.choose(world(), 10, GOALS, REF)
    with pytest.raises(K.Refusal, match="не опоры lp62g"):
        K.check_fixed_opora([{"h": 5, "stupen": "T12_27stv100", "rol": "vybor", "gruppa": "st"}], OS)
    K.check_fixed_opora([{"h": 5, "stupen": "T12_27stv100", "rol": "ryadom", "gruppa": "st"}, {"h": 5, "stupen": "x", "rol": "vybor", "gruppa": OS}], OS)


def test_mutant_choice_landed_on_st_is_caught(monkeypatch):
    monkeypatch.setattr(R, "only_opora", lambda rows, o: rows)  # выбор по всем опорам подряд: лучшая по dev — st
    got = picked()
    assert got[5][0] == "T12_27stv100" and got != {h: (f"T12_27{OS}v100", "допущена") for h in (1, 5, 22)}


def test_mutant_h1_opora_differs_from_h5_h22_is_caught(monkeypatch):
    monkeypatch.setattr(R, "only_opora", lambda rows, o: [r for r in rows if r["h"] == 1 or r["gruppa"] == o])
    got = picked()
    assert got[5][0] == f"T12_27{OS}v100" and got[1][0] != f"T12_27{OS}v100"  # опора на h1 уже не та


def test_mutant_tie_decided_for_12_is_caught(monkeypatch):
    monkeypatch.setitem(R.RULES[10], "h1_tie_to_g", False)
    assert picked()[1][0] == f"T12_27{OS}12"  # правильное правило даёт v100 (первый тест)


def test_opora_choice_file_parsing(tmp_path):
    f = tmp_path / "OPORY_K10_dev.csv"
    for text in (f'opora;M17_h1\nlp62g;0.29\n"для деревьев выбрана: lp62g"\n', "для деревьев выбрана;lp62g\n", "для деревьев выбрана: lp62g,,,\n"):
        f.write_text(text, encoding="utf-8")
        assert K.read_opora_choice(f) == OS
    for bad in ("для деревьев выбрана: st\n", "для деревьев выбрана: lpeg\n", "нет строки\n", "для деревьев выбрана: lp62g_x\n"):
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(K.Refusal):
            K.read_opora_choice(f)
    with pytest.raises(K.Refusal, match="нет файла"):
        K.read_opora_choice(tmp_path / "net.csv")
    assert K.opora_of_circle(tmp_path, 9) is None  # круг 9 опору из файла не берёт


def test_candidates_k10_known_answer():
    c = K.candidates_k10(OS)
    by = {(r["h"], r["stupen"]): r for r in c}
    assert [r["rol"] for r in c].count("vybor") == 4 and {r["stupen"] for r in c if r["rol"] == "vybor"} == {f"T12_27{OS}v100", f"T12_27{OS}12"}
    assert by[("1", f"T12_27{OS}12")]["rol"] == "vybor" and by[("5", f"T12_27{OS}12")]["rol"] == "ryadom" and by[("5", "T12_27stv100")]["rol"] == "ryadom"
    assert ("1", f"T27{OS}u25") not in by and ("5", f"T27{OS}u25") in by and ("5", "T27stu25") in by
    assert sum(r["rol"] == "spravka" for r in c) == 3 * 13 and {r["gruppa"] for r in c if r["rol"] == "spravka"} == set(K.OPORY_K10) and len(K.OPORY_K10) == 13
    with pytest.raises(K.Refusal):
        K.candidates_k10("st")  # st в выбор не входит
    with pytest.raises(K.Refusal):
        K.candidates_k10("lpeg")


def test_candidates_k9_known_answer():
    c = K.candidates_k9()
    assert len(c) == 41 and len({r["stupen"] for r in c}) == 15
    vy = [(r["h"], r["stupen"]) for r in c if r["rol"] == "vybor"]
    assert sorted(int(h) for h, s in vy if "v100" in s) == [1] * 4 + [5] * 4 + [22] * 4 and sorted(int(h) for h, s in vy if s.endswith("12")) == [1] * 4  # на h5 и h22 — одна конструкция
    assert {(r["gruppa"]) for r in c if r["rol"] == "spravka"} == {"k", "g", "m"} and {r["stupen"] for r in c if r["konstr"] == "u25"} == {f"T26{s}{z}u25" for s in "kg" for z in "qc"}
    forms = {r["stupen"]: len(st29_forms.stage_forms(r["stupen"])) for r in c}
    assert sum(forms.values()) == 105 and forms["T12_26kqv100"] == 1 and forms["T12_26gcv100"] == 11 and forms["T26m_0"] == 11  # попыток открытия: 105
