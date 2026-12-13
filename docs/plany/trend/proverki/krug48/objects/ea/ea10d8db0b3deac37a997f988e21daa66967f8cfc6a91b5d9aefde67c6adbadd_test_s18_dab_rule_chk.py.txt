"""AB, Т-А2: d / t⁺ / rv рядов = rck (`series_bad`, отказы `build`), CLI `dab_rule` под `__main__` (№ 187) (CARD разд. 9 «процесс», GATES_KA2 G4, G9). `check` — `test_s18_dab_rule_read.py`.
Игрушка (MIN_POOL = 20); реальная RV не читается; запись — только на временной копии корня в scratchpad."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_rule as R

guard = X.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
SLOW = X.H.SLOW


def scen_rck(mod) -> None:
    """d, t⁺, rv рядов = rck побитно: `series_bad` ловит подмену каждой колонки; `build` отказывает при чужих d, t⁺, длине и при F(0, 0) ≠ RG / W9 / DRe."""
    W = X.world()
    D, Ms, d, tp, Y = W["D"], W["Ms"], W["d"], W["tp"], W["Y"]
    with X.mp():
        fr = mod.build(d, tp, Y, Ms, ref=D)
        assert mod.series_bad(fr, D) == [], "честные ряды"
        for c in ("d", "t_plus", "rv", "RG", "W9", "DRe", "F", "F_A", "n_pool", "top", "src"):
            f = {i: v.copy() for i, v in fr.items()}
            v = f["AB-b"][c]
            j = int(np.flatnonzero(f["AB-b"]["src"] == "RG")[7]) if c in ("F", "src") else 7
            if v.dtype.kind == "M":
                f["AB-b"][c] = v + pd.Timedelta(days=1)
            elif v.dtype == bool:
                f["AB-b"][c] = ~v
            elif v.dtype.kind == "i":
                f["AB-b"][c] = v + 1
            elif c == "src":
                f["AB-b"].loc[j, c] = "AB"
            else:
                f["AB-b"][c] = np.where(np.arange(len(v)) == j, v * 1.000001, v)
            assert mod.series_bad(f, D) != [], "подмена колонки %s не замечена" % c
        jab = int(np.flatnonzero(fr["AB-j"]["src"] == "AB")[3])
        for nm, col, val in (("F ≤ 0 на строке AB", "F", -1.0), ("F = NaN на строке AB", "F", np.nan), ("src вне {RG, AB}", "src", "ZZ")):
            f = {i: v.copy() for i, v in fr.items()}
            f["AB-j"][col] = f["AB-j"][col].astype(object if col == "src" else float)
            f["AB-j"].loc[jab, col] = val
            assert mod.series_bad(f, D) != [], "%s не замечено" % nm
        short = {i: v.copy() for i, v in fr.items()}
        short["AB-a"] = short["AB-a"].iloc[:-1]
        assert mod.series_bad(short, D) != [] and mod.series_bad({k: v for k, v in fr.items() if k != "AB-c"}, D) != [], "нет ряда / длина"
        X.refuses(lambda: mod.build(d + np.timedelta64(1, "D"), tp, Y, Ms), "чужие d")
        X.refuses(lambda: mod.build(d, tp + np.timedelta64(1, "D"), Y, Ms), "чужие t⁺")
        X.refuses(lambda: mod.build(d, tp, Y[:-1], Ms), "чужая длина rv")
        for k in ("RG", "W9", "DRe"):
            X.refuses(lambda: mod.build(d, tp, Y, Ms, ref=dict(D, **{k: D[k] * np.where(np.arange(len(Y)) == 5, 1.0000001, 1.0)})), "ref.%s ≠ F(0, 0)" % k)


def scen_cli(mod) -> None:
    """Точка входа под `if __name__ == "__main__"`: исполнение под другим именем ничего не печатает и не выходит; как `__main__` без аргументов и с чужим — код 2."""
    rc, out = X.cli(mod.__file__, ["--zzz"], as_main=False)
    assert rc == 0 and out == "", "import исполнил main (rc %s): %r" % (rc, out[:80])
    for a in ([], ["--zzz"]):
        rc, out = X.cli(mod.__file__, a, as_main=True)
        assert rc == 2 and "использование" in out, "аргументы %s: rc %s" % (a, rc)


def test_rck_honest():
    scen_rck(R)


def test_cli_honest():
    scen_cli(R)


@pytest.mark.skipif(not SLOW, reason="DAB_SLOW=1: `--check` на реальных состояниях, синтетика W0 (≈ 75 с)")
def test_cli_check_real_frames_slow():
    r = X.mkroot()
    t0, live = X.tree(r), X.H.guard_snapshot()
    rc, out = X.cli(R.__file__, ["--check"], root=r, as_main=True)
    assert rc == 0 and out.startswith("OK"), out[-400:]
    assert X.tree(r) == t0 and X.H.guard_snapshot() == live and not (X.ROOT / "data/regen/harj_struct/DRE/AB").exists(), "--check ничего не пишет"


RCK = [
    ("rck_rv_not_compared", scen_rck, [('("rv", ref["rv"]), ', "")]),
    ("rck_build_d_not_checked", scen_rck, [('if not (_beq(d, _ns(c["d"])) and _beq(tp, _ns(c["tp"])) and len(rv) == c["n"]):', "if False:")]),
    ("rck_rv_scaled_in_output", scen_rck, [('fr["d"], fr["t_plus"], fr["rv"] = d, tp, rv', 'fr["d"], fr["t_plus"], fr["rv"] = d, tp, rv * 1.0000000000000002')]),
    ("rck_ref_W_not_checked", scen_rck, [('("W", "W9-U1n", "W", "W9"), ', "")]),
    ("rck_src_not_checked", scen_rck, [('if not set(s) <= {"RG", "AB"} or not (np.isfinite(F).all() and (F > 0).all()):', "if False:")]),
    ("cli_no_main_guard", scen_cli, [('if __name__ == "__main__":\n    sys.exit(main(sys.argv[1:]))\n', "sys.exit(main(sys.argv[1:]))\n")]),
]


@pytest.mark.parametrize("tag,scen,pairs", RCK, ids=[m[0] for m in RCK])
def test_mutant_caught(tag, scen, pairs):
    X.caught(scen, pairs, tag)
