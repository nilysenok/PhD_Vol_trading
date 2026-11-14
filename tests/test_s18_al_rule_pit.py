"""AL-CORE-T, тестировщик: PIT общего прохода (S_AL_SPEC разд. 4; GATES_AL C.G4; мутации AL-M6, AL-M14).
Порча Y на парах с t⁺ > D месяца не меняет λ*, w, G, c, m, n_train, θ, C новой и старой процедур этого месяца — только через боевой `al_rule.walk2` (не через `month2` и внутренние функции: № 182 в, AL-M14).
Контроль силы (№ 184): порча с первого активного месяца меняет результат последнего месяца — значит, различимо, когда пары закрыты. Мир — `al_world`, S-mem, сид r = 0.
Реальная RV t⁺ не читается; ничего не пишется (класс № 145)."""
import numpy as np
import pandas as pd
import pytest

import test_s18_al_h as H

FACTOR = 5.0


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def keys() -> list:
    from models_v2.s18 import cm_model as CM
    from models_v2.s18 import r_walk as RW
    return ["lam", "c", "m", "n_train", "C"] + ["w_" + k for k in RW.LK] + ["G_%s_b%d" % (k, b) for k in RW.LK for b in (1, 2, 3)] + list(CM.NAMES["CK"])


def active_months() -> list:
    from models_v2.s18 import r_walk as RW
    w = H.real("world").world()
    return [a for a, _ in RW.month_bounds(w["cs"]["AM"]) if w["n_pool"][a] >= RW.MIN_POOL]


def run_pair(a: int, a_corrupt: int, kind: str = "AM") -> list:
    """Колонки, различающиеся между чистым и испорченным Y в месяце a (порча — пары с t⁺ > D месяца a_corrupt); проход — боевой `walk2`."""
    W, R = H.real("world"), H.real("rule")
    x = W.window()[0]
    y = W.y_of("mem", "tune", 0)
    y2 = np.where(pd.DatetimeIndex(x["t_plus"]) > x["d"].iloc[a_corrupt], y * FACTOR, y)
    assert not np.array_equal(y, y2)
    res = [R.walk2(W.ctx(kind, yy), [a]) for yy in (y, y2)]
    return sorted({k for p in ("old", "new") for k in keys() if not np.array_equal(res[0][p][k].to_numpy(), res[1][p][k].to_numpy(), equal_nan=True)})


@pytest.mark.parametrize("pos", ["mid", "last"])
def test_corrupting_pairs_with_t_plus_after_D_changes_nothing_in_the_month(pos):
    am = active_months()
    a = am[len(am) // 2] if pos == "mid" else am[-1]
    assert run_pair(a, a) == []


def test_control_of_strength_corruption_is_visible_once_pairs_are_closed():
    am = active_months()
    diff = run_pair(am[-1], am[0])                                  # пары с t⁺ > D первого активного месяца к последнему месяцу уже закрыты
    assert any(k.startswith("G_") for k in diff) and "C" in diff
