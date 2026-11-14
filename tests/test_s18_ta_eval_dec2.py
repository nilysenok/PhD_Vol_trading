"""S-TA-EVAL, тестировщик: формулировки разд. 6.5 — «подтверждено» только при Δ < 0, p Холма (N из ключа S.TA.registered) < 0,05 И p SPA своей строки < 0,05; «лучше / хуже» и знак Δ (№ 125, № 158).
Мир с известным ответом — tests/ta_eval_world.py; свой счёт Холма — W.holm. Мутанты `verdict` — копия `ta_eval_tab` в tmp (или TA_MUT_DIR), подключена monkeypatch."""
import pytest

import ta_eval_world as W
from models_v2.s18 import ta_eval as E
from models_v2.s18 import ta_eval_tab as T

BIG = 10 ** 300         # p_dm S-TA к базам — 1e-85…1e-265: N = 10^120 их не обнуляет, 10^300 — делает p Холма = 1


def _verdict_bad(st, N) -> list:
    m = st[st["kind"] == "main"]
    bad = []
    for (_, r), p in zip(m.iterrows(), W.holm(m["p_dm"].to_numpy(), N)):
        want = "численно не лучше" if not r["delta_pct"] < 0 else "лучше" if (p < .05 and r["p_spa_c"] < .05) else "численно лучше"
        bad += [(r["base"], r["verdict"][:30], want)] * (not r["verdict"].startswith(want))
    return bad


@pytest.fixture(scope="module")
def si(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = W.build(tmp_path_factory.mktemp("ta_verdict"), mp)
    W.activate(w, mp)
    inp = E.load_inputs(**W.kw(w))
    ls = T.losses(inp["rv"], inp["F"])
    yield inp, ls, T.spa_blocks(ls)
    mp.undo()


def _st(si, N=877, Nw=3459, spa=None):
    inp, ls, spa0 = si
    return T.stats(inp["rv"], inp["tp"], ls, spa or spa0, N, Nw)


def _spa_fail(si):
    spa = {k: dict(v) for k, v in si[2].items()}
    spa["a"]["p_c"] = spa["b"]["p_c"] = 0.5                 # H-TA1, H-TA2: p SPA ≥ 0,05 при крошечном p Холма
    return spa


def test_confirmed_needs_holm_and_spa_both(si):
    st = _st(si)
    m = st[st["kind"] == "main"].set_index("base")
    assert _verdict_bad(st, 877) == [] and m.at["S-RCK", "verdict"].startswith("лучше S-RCK; подтверждено")
    s2 = _st(si, spa=_spa_fail(si)).query("kind == 'main'").set_index("base")
    assert s2.at["S-RCK", "p_spa_c"] == 0.5 and s2.at["S-RCK", "verdict"].startswith("численно лучше S-RCK; не подтверждено") and s2.at["S-TAX", "verdict"].startswith("лучше S-TAX; подтверждено")
    big = _st(si, N=BIG, Nw=BIG).query("kind == 'main'")           # N огромен: p Холма = 1 при крошечном p SPA
    assert (big["p_holm_N"] == 1.0).all() and big["verdict"].str.startswith("численно лучше").all() and big["verdict"].str.contains("не подтверждено").all()


def test_verdict_signs_and_thresholds_known_answer():     # разд. 6.5: Δ ≥ 0 — «численно не лучше …; не подтверждено» даже при p = 0 (№ 125); граница 0,05 нестрогая у «подтверждено» нет
    assert T.verdict(+0.3, 0.0, 0.0, "S-RCK") == "численно не лучше S-RCK; не подтверждено" and T.verdict(0.0, 0.0, 0.0, "S-RCK").startswith("численно не лучше")
    assert T.verdict(-0.3, 0.0, 0.0, "S-RCK").startswith("лучше S-RCK; подтверждено") and T.verdict(-0.3, 0.049, 0.049, "X").startswith("лучше X; подтверждено")
    assert T.verdict(-0.3, 0.05, 0.0, "X").startswith("численно лучше X; не подтверждено") and T.verdict(-0.3, 0.0, 0.05, "X").startswith("численно лучше X; не подтверждено")


@pytest.mark.parametrize("nm,pairs", [("or", [("p_holm < S.ALPHA and p_spa < S.ALPHA", "p_holm < S.ALPHA or p_spa < S.ALPHA")]), ("no_spa", [("p_holm < S.ALPHA and p_spa < S.ALPHA", "p_holm < S.ALPHA")]),
                                       ("no_holm", [("p_holm < S.ALPHA and p_spa < S.ALPHA", "p_spa < S.ALPHA")]), ("flip_sign", [("    if not delta < 0:", "    if not delta > 0:")])])
def test_verdict_mutation_caught(si, monkeypatch, tmp_path, nm, pairs):
    assert _verdict_bad(_st(si), 877) == []                         # честный код — чисто; мутант обязан дать расхождение хотя бы в одном из трёх случаев
    W.mutate(monkeypatch, "ta_eval_tab", pairs, tmp_path)
    cases = [(_st(si), 877), (_st(si, spa=_spa_fail(si)), 877), (_st(si, N=BIG, Nw=BIG), BIG)]
    assert any(_verdict_bad(st, N) for st, N in cases)
