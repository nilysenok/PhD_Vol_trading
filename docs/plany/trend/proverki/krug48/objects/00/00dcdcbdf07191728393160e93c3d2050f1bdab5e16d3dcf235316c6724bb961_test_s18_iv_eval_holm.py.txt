"""S-IV-EVAL, тестировщик: Холм с N своей регистрации (`S.IV.registered`: 873 / 3451), m = 10 (IV-M8, № 103, № 178). Через боевой путь `load_inputs → compute` на синтетическом мире (tests/iv_eval_world.py);
мутанты: N = числу строк / m, максимум по `S.*.registered`, m ≠ 10. Боевые файлы не читаются и не пишутся."""
import json

import numpy as np
import pandas as pd
import pytest

import iv_eval_world as W
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import iv_eval as IE
from models_v2.s18 import iv_eval_cfg as C
from models_v2.s18 import iv_eval_tab as T


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("iv_world")
    cp, ivd = W.build(tmp, mp)
    inp = IE.load_inputs(cp, ivd)
    yield dict(cp=cp, ivd=ivd, inp=inp, ls=T.losses(inp["rv"], inp["F"]))
    mp.undo()


def holm_problems(st: pd.DataFrame, n=873, nw=3451, m=10) -> list:
    main = st[st["kind"] == "main"]
    p = main["p_dm"].to_numpy()
    bad = []
    if len(main) != m:
        bad.append("строк основной семьи %d ≠ %d" % (len(main), m))
    if set(main["n_holm"]) != {n} or set(main["n_holm_wide"]) != {nw}:
        bad.append("N / N_wide в таблице: %s / %s вместо %d / %d" % (set(main["n_holm"]), set(main["n_holm_wide"]), n, nw))
    for col, N in (("p_holm_N", n), ("p_holm_Nwide", nw), ("p_holm_m", m)):
        if not np.array_equal(main[col].to_numpy(), S.holm_n(p, N), equal_nan=True):
            bad.append("%s ≠ Холм(N = %d) от p DM NW-8" % (col, N))
    if set(main["m_family"]) != {float(m)}:
        bad.append("m_family = %s" % set(main["m_family"]))
    return bad


def stats(world, N, Nw):
    inp, ls = world["inp"], world["ls"]
    return T.stats(inp["rv"], inp["tp"], ls, T.spa_blocks(ls), N, Nw, IE.act_mask(inp))


@pytest.fixture(scope="module")
def honest(world):
    return stats(world, world["inp"]["N"], world["inp"]["N_wide"])


def test_n_comes_from_own_registered_key_not_from_maximum(world):     # № 178
    assert (world["inp"]["N"], world["inp"]["N_wide"]) == (873, 3451)
    assert C.registered_n(world["cp"]) == (873, 3451, 868)
    k = json.loads(world["cp"].read_text(encoding="utf-8"))
    assert max(v["n"] for n, v in k.items() if n.endswith(".registered")) == 900     # чужой ключ больше: максимум дал бы 900


def test_registered_n_later_stage_does_not_change_it(tmp_path):     # № 178: регистрация следующего листа не ломает закрытую оценку
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"S.IV.registered": dict(n=873, n_wide=3451, n_base=868), "S.G1.registered": dict(n=1500, n_wide=9000, n_base=873)}), encoding="utf-8")
    assert C.registered_n(p) == (873, 3451, 868)


def test_registered_n_refuses_without_own_key_or_fields(tmp_path):
    for k in ({"S.Z.registered": dict(n=900, n_wide=3500, n_base=890)}, {"S.IV.registered": dict(n=873, n_wide=3451)}, {"S.IV.registered": dict(n="873", n_wide=3451, n_base=868)}):
        p = tmp_path / "c.json"
        p.write_text(json.dumps(k), encoding="utf-8")
        with pytest.raises(SystemExit):
            C.registered_n(p)


def test_honest_stats_holm_n_873_3451_m10(honest):
    assert holm_problems(honest) == []
    main = honest[honest["kind"] == "main"]
    assert list(main["base"]) == list(C.FAM) and set(main["series"]) == {"S-IV"}
    p = main["p_dm"].to_numpy()
    assert main["p_holm_N"].min() == pytest.approx(min(1.0, p.min() * 873), rel=1e-12)     # шаг 1 Холма: N·p_min
    assert (main["p_holm_N"].to_numpy() >= main["p_holm_m"].to_numpy() - 1e-15).all()


@pytest.mark.parametrize("name,N,Nw", [("N = числу строк", 10, 10), ("N = строкам таблицы", None, None), ("максимум по S.*.registered", 900, 3500), ("N без своих +5", 868, 3441), ("N_wide подменён N", 873, 873)])
def test_mut_holm_n_is_caught(world, name, N, Nw):     # IV-M8, № 103, № 178
    if N is None:
        N = Nw = len(stats(world, 10, 10))
    assert holm_problems(stats(world, N, Nw)) != []


def test_mut_m_family_not_10_is_caught(world, monkeypatch):     # m = 10
    monkeypatch.setattr(C, "M_FAMILY", 12)
    assert holm_problems(stats(world, 873, 3451)) != []


def test_compute_passes_registered_n_to_stats_on_real_path(world):
    t = IE.compute(world["inp"])
    assert holm_problems(t["stats"]) == [] and set(t["dec"][t["dec"]["id"].str.startswith("подтверждение")]["condition"].str.contains("N = 873")) == {True}


def test_mut_compute_with_max_n_is_caught_on_real_path(world, monkeypatch):     # № 178 боевым путём: load_inputs берёт максимум
    k = json.loads(world["cp"].read_text(encoding="utf-8"))
    mx = lambda ckpt: (max(v["n"] for v in k.values()), max(v["n_wide"] for v in k.values()), 868)
    monkeypatch.setattr(C, "registered_n", mx)
    inp = C.load_inputs(world["cp"], world["ivd"])
    assert holm_problems(IE.compute(inp)["stats"]) != []
