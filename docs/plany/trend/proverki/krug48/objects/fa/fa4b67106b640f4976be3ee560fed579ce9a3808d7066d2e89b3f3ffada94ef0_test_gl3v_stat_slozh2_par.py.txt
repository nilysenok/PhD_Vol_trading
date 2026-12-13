"""Р5-SLOZH: граница Парето — известный ответ на синтетике и мутант «доминируемая точка на границе»; тесты в сеть не ходят."""
import pytest

from models_v2.gl3v.stat import slozhnost2_par as P


def pt(h, model, dev, params, version="v"):
    return {"h": h, "model": model, "version": version, "m17_dev": dev, "params": params, "status": "рекомендована"}


def rows():
    return [pt(1, "A", 0.30, 10, "a1"), pt(1, "A", 0.29, 100, "a2"), pt(1, "A", 0.31, 100, "a3_dom"), pt(1, "A", 0.30, 10, "a4_tie"),
            pt(1, "B", 0.28, 1000, "b1"), pt(1, "B", 0.40, 5, "b2"), pt(1, "B", None, 3, "b3_nodev"), pt(1, "B", 0.20, None, "b4_noparams"),
            pt(5, "A", 0.50, 10, "a5")]


def test_known_answer_front_and_marks():
    r = rows()
    P.mark(r)
    got = {x["version"]: (x["pareto_model"], x["pareto_all"]) for x in r}
    assert got["a1"] == ("да", "да") and got["a4_tie"] == ("да", "да")  # равные точки не доминируют друг друга
    assert got["a2"] == ("да", "да") and got["b1"] == ("да", "да") and got["b2"] == ("да", "да")
    assert got["a3_dom"] == ("нет", "нет")  # a2 лучше по обеим осям
    assert got["a5"] == ("да", "да")  # другой h не мешает
    assert got["b3_nodev"][0] == "нет М17 dev" and got["b4_noparams"][0] == "нет числа параметров"


def test_front_excludes_dominated_and_missing():
    ids = {x["version"] for x in P.front(rows())}
    assert "a3_dom" not in ids and "b3_nodev" not in ids and "b4_noparams" not in ids


def test_mutant_dominated_point_on_front_is_caught(monkeypatch):
    """Мутант: `dominated` всегда False — доминируемая точка попадает на границу; тест обязан это увидеть."""
    monkeypatch.setattr(P, "dominated", lambda r, pool: False)
    r = rows()
    P.mark(r)
    got = {x["version"]: x["pareto_model"] for x in r}
    with pytest.raises(AssertionError):
        assert got["a3_dom"] == "нет"


def test_mutant_strictness_ties_both_strict():
    """Мутант «строго лучше по обеим осям» оставил бы на границе точку с равным параметром и худшим dev: известный ответ — она доминируется."""
    a, b = pt(1, "A", 0.30, 10), pt(1, "A", 0.31, 10)
    assert P.dominated(b, [a]) and not P.dominated(a, [b])


def test_all_front_points_are_not_dominated_by_any_point():
    r = [x for x in rows() if P.has_point(x)]
    for f in P.front(r):
        assert not any(o["m17_dev"] <= f["m17_dev"] and o["params"] <= f["params"] and (o["m17_dev"], o["params"]) != (f["m17_dev"], f["params"]) for o in r)
