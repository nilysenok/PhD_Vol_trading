"""К11-Л3: файл кандидатов круга 11 — известный ответ по карточке К11 (п. 3–4) и по реестру листа К11-Л2 (`st35_stages.ST35`).
192 строки, 64 ступени: выбор — T28ov{u}, T28ob{u} шести опор (144); рядом — те же на `st` (24); справка — T28o_0 восьми опор (24; в том числе `lpceg` и `st`).
Мутанты: `st` / `lpceg` в выборе; в выборе пара без деревьев — отказ до записи (Refusal)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.xgbtik import st30_kandidaty as K, st30_pravilo as R, st30_reestr as RE, st35_stages as S35, st36_kandidaty as K36, st36_pravilo as Q


def test_candidates_known_answer():
    c = K36.candidates_k11()
    assert len(c) == 192 and len({r["stupen"] for r in c}) == 64 and len({(r["h"], r["stupen"]) for r in c}) == 192
    by_role = {role: [r for r in c if r["rol"] == role] for role in K.ROLES}
    assert len(by_role["vybor"]) == 144 and len(by_role["ryadom"]) == 24 and len(by_role["spravka"]) == 24
    assert {r["gruppa"] for r in by_role["vybor"]} == set(Q.SIX) and {r["gruppa"] for r in by_role["ryadom"]} == {"st"}
    assert {r["gruppa"] for r in by_role["spravka"]} == set(Q.OPORY_K11) and {r["konstr"] for r in by_role["spravka"]} == {"0"}
    assert {r["konstr"] for r in by_role["vybor"]} == {f"{f}{u}" for f in "vb" for u in (25, 50, 75, 100)}
    one = next(r for r in c if r["h"] == "5" and r["gruppa"] == "lpc62g" and r["konstr"] == "b25")
    assert one["stupen"] == "T28lpc62gb25" and next(r for r in c if r["gruppa"] == "lpceg" and r["h"] == "1")["stupen"] == "T28lpceg_0"  # у lpceg деревьев нет


def test_all_stages_exist_in_l2_registry_with_all_horizons():
    for r in K36.candidates_k11():
        sp = S35.ST35[r["stupen"]]
        assert int(r["h"]) in sp["hs"] and sp["o"] == r["gruppa"], r
        if r["konstr"] != "0":
            assert sp["kind"] == "d" and sp["fam"] == r["konstr"][0] and f"{sp['u']}" == r["konstr"][1:]
    stages = RE.default_st35().stages
    assert {r["stupen"] for r in K36.candidates_k11()} <= set(stages)


def test_validate_accepts_file_and_rule_exists():
    c = [{**r, "h": int(r["h"])} for r in K36.candidates_k11()]
    stages = {s: {"hs": (1, 5, 22)} for s in {r["stupen"] for r in c}}
    K.validate(c, 11, stages)
    K36.check_vybor(c)
    assert R.RULES[11]["k11"]


@pytest.mark.parametrize("o,konstr", [("st", "v50"), ("lpceg", "v50"), ("lpc62g", "0")])
def test_choice_must_be_six_oporas_with_trees(o, konstr):
    bad = [{"h": 5, "stupen": f"T28{o}{konstr}", "rol": "vybor", "gruppa": o, "konstr": konstr}]
    with pytest.raises(K.Refusal, match="пары не шести опор"):
        K36.check_vybor(bad)
    K36.check_vybor([{**bad[0], "rol": "ryadom"}])  # «рядом» — можно


def test_csv_round_trip_and_commands(tmp_path, monkeypatch):
    from models_v2.gl3v.xgbtik import otchet_popytki as P, st30_run as RUN
    ctx = P.Ctx(doc=tmp_path)
    assert RUN.kandidaty(ctx, 11, False, log=lambda *_: None) == 0 and RUN.kandidaty(ctx, 11, True, log=lambda *_: None) == 0
    path = tmp_path / "krug_11" / "KANDIDATY.csv"
    assert path.read_text(encoding="utf-8") == K.csv_text(K36.candidates_k11()) and len(path.read_text(encoding="utf-8").splitlines()) == 193
    path.write_text(path.read_text(encoding="utf-8") + "1;x;vybor;st;v50\n", encoding="utf-8")
    assert RUN.kandidaty(ctx, 11, True, log=lambda *_: None) == 1  # сверка видит расхождение
