"""AB, Т-А2: `models_v2/s18/dab_rule.py` — ветки копий RG, нейтральная точка (a = b = 0), известный ответ против независимого `Ref`, охрана `assemble` (CARD разд. 3, 9 «нейтральная точка», GATES_KA2 G1).
Игрушечный мир (172 строки, 8 месяцев, MIN_POOL = 20); реальная RV не читается. Мутанты — копии `dab_rule.py` в scratchpad `ta2/mut/`; на честном модуле сценарий проходит, на мутанте падает."""
from __future__ import annotations

import numpy as np
import pytest
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_core as C
from models_v2.s18 import dab_rule as R

guard = X.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def eq(a, b) -> bool:
    return np.asarray(a, np.float64).tobytes() == np.asarray(b, np.float64).tobytes()


def scen_copies(mod) -> None:
    """x_of ≡ 0 → все четыре ряда = RG побитно, src = RG; пустой пул → RG; (0, 0) в чётных месяцах → RG копией, нечётные — src = AB только на S."""
    W = X.world()
    Ms, d, tp, Y, RG = W["Ms"], W["d"], W["tp"], W["Y"], W["D"]["RG"]
    with X.mp():
        z = mod.build(d, tp, Y, Ms, x_of=X.zero_x)
        e = mod.build(d, tp, Y, Ms, pool=lambda k: np.array([], int))
        mix = mod.build(d, tp, Y, Ms, x_of=lambda kind, pr: X.zero_x(kind, pr) if pr["k"] % 2 == 0 else C.fit(kind, pr)["x"])
    for nm, fr in (("x_of ≡ 0", z), ("пустой пул", e)):
        for i in R.IDS:
            assert eq(fr[i]["F"], RG), "%s: %s ≠ RG побитно" % (nm, i)
            assert (fr[i]["src"] == "RG").all() and not fr[i][["a_hat", "b_hat", "c_hat"]].to_numpy().any(), "%s: %s src / оценки" % (nm, i)
    inf, mon = W["Ref"].inf, Ms[0]["ctx"]["mon"]
    for i in R.IDS:
        f = mix[i]
        odd = f["active"].to_numpy(bool) & (mon % 2 == 1)
        ab = (f["src"] == "AB").to_numpy()
        assert (ab <= (odd & inf)).all() and ab.sum() > 0, "%s: src = AB только на S нечётных месяцев" % i
        assert eq(f["F"].to_numpy()[~ab], RG[~ab]), "%s: вне src = AB F = RG копией" % i
        assert not eq(f["F"].to_numpy()[ab], RG[ab]), "%s: оценка в S ничего не меняет — игрушка вырождена" % i


def scen_known(mod) -> None:
    """F каждого ряда = независимый `Ref.F` при месячных (â, b̂) ряда; src = AB ⇔ S и ненулевая оценка; AB-c — RG·e^{ĉ} на src = AB."""
    W = X.world()
    Ms, Ref = W["Ms"], W["Ref"]
    with X.mp():
        fr = mod.build(W["d"], W["tp"], W["Y"], Ms)
    RG0, act = Ref.F()["F"], [m for m in Ms if m["act"]]
    assert [m["k"] for m in act] == [3, 4, 5, 6, 7]
    for i in R.IDS:
        f = fr[i]
        est = {m["k"]: tuple(float(f[c].iloc[m["a0"]]) for c in ("a_hat", "b_hat", "c_hat")) for m in act}
        inf = f["active"].to_numpy(bool) & Ref.inf
        if i == "AB-c":
            c = f["c_hat"].to_numpy(float)
            want_ab, exp = inf & (c != 0), None
            exp = np.where(want_ab, RG0 * np.exp(c), RG0)
        else:
            nz = (f["a_hat"].to_numpy() != 0) | (f["b_hat"].to_numpy() != 0)
            want_ab, exp = inf & nz, Ref.F({k: (v[0], v[1]) for k, v in est.items()})["F"]
        assert ((f["src"] == "AB").to_numpy() == want_ab).all(), "%s: src = AB ≠ S и ненулевая оценка" % i
        assert X.H.close(f["F"], exp, 1e-12, 1e-13), "%s: F ≠ независимый Ref" % i
        assert X.H.close(f["RG"], RG0, 1e-12, 1e-13) and want_ab.sum() > 0, "%s: RG или игрушка вырождена" % i
    assert (fr["AB-j"]["b_hat"] != 0).any() and (fr["AB-j"]["a_hat"] != 0).any(), "игрушка: обе оценки AB-j нулевые"


def scen_assemble_guard(mod) -> None:
    """`assemble`: месяцы обязаны покрывать строки подряд; месяц активен в проходе, но не в ядре — отказ."""
    W = X.world()
    Ms, top = W["Ms"], W["top"]
    with X.mp():
        parts = mod.walk(Ms, W["Y"], top, "j")
        ok = mod.assemble(Ms, parts, top, "j")
        assert len(ok) == len(W["d"])
        X.refuses(lambda: mod.assemble(Ms, parts[:-1], top, "j"), "не хватает месяца")
        gap = list(parts)
        gap[2] = (gap[2][0] + 1, gap[2][1], gap[2][2])
        X.refuses(lambda: mod.assemble(Ms, gap, top, "j"), "дыра в строках")
        bad = list(parts)
        bad[2] = (bad[2][0], bad[2][1], dict(bad[2][2], active=True))
        X.refuses(lambda: mod.assemble(Ms, bad, top, "j"), "активен в проходе, но не в ядре")
        X.refuses(lambda: mod.walk(Ms, W["Y"], top, "j", pool=lambda k: np.arange(len(W["d"]))), "пул «закрыто + 1»")


def test_copies_honest():
    scen_copies(R)


def test_known_answer_honest():
    scen_known(R)


def test_assemble_guard_honest():
    scen_assemble_guard(R)


def test_known_answer_contrasts_with_neutral():
    """Оценки не нулевые, F в S отличается от RG, вне S — равна (игрушка несёт эффект и не вырождена)."""
    W = X.world()
    f = W["fr"]["AB-j"]
    S = f["src"].to_numpy() == "AB"
    assert S.sum() == 104 and not eq(f["F"].to_numpy()[S], W["D"]["RG"][S]) and eq(f["F"].to_numpy()[~S], W["D"]["RG"][~S])
    assert ((f["src"] == "AB") <= (f["active"] & W["Ref"].inf)).all()


MUT = [
    ("neutral_recompute", scen_copies, [('np.where(upd, p["F"], RG)', 'c["FA"] * np.exp(p["lnW"] + top * p["lnM"])')]),
    ("zero_not_copy_label", scen_copies, [("upd = S & (cc != 0) if kind == \"c\" else S & ((a != 0) | (b != 0))", "upd = S")]),
    ("inactive_month_ab", scen_known, [("mo[\"W\"] is not None and len(P) >= C.MIN_POOL and n_inf >= C.MIN_POOL", "mo[\"W\"] is not None and len(P) >= C.MIN_POOL")]),
    ("common_norm_after_switch", scen_known, [('np.where(upd, p["F"], RG)', 'np.where(upd, p["F"] * (RG[upd].sum() / p["F"][upd].sum()), RG)')]),
    ("mask_row_in_S", scen_known, [("    S = act & c[\"inf\"]\n", "    S = act\n")]),
    ("assemble_no_cover", scen_assemble_guard, [("if not parts or parts[0][0] != 0 or parts[-1][1] != n or any(p[1] != q[0] for p, q in zip(parts, parts[1:])) or len(parts) != len(Ms):", "if False:")]),
    ("assemble_no_inactive_guard", scen_assemble_guard, [("if any(r[\"active\"] and not Ms[k][\"act\"] for k, (_, _, r) in enumerate(parts)):", "if False:")]),
]
# Эквивалентный мутант (не засчитывается): снять сторож пула в `_pool` — тот же отказ даёт `dab_core.problem` в активном месяце.


@pytest.mark.parametrize("tag,scen,pairs", MUT, ids=[m[0] for m in MUT])
def test_mutant_caught(tag, scen, pairs):
    X.caught(scen, pairs, tag)
