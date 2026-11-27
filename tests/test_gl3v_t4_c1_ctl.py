"""T4-T: контроли и абляции цикла 1 — C2 (перестановка блоками, MT4 «C2 без перестановки»), p = (1 + n_le)/20, абляции, цепочка ступеней."""
import numpy as np
import pytest

from tests.gl3v_t4_helpers import STATE, caught, mutant, real, synth_frame

FIN, LD, D = real("c1_final"), real("c1_ladder"), real("c1_data")
FR = synth_frame(0)


# ---------- block_perm ----------
def _perm_props(F):
    src = F.block_perm(FR, 7)
    assert np.array_equal(np.sort(src), np.arange(len(FR))), "не перестановка строк"
    assert not np.array_equal(src, np.arange(len(FR))), "перестановка тождественна (контроль без перестановки)"
    assert not np.array_equal(src, F.block_perm(FR, 8)) and np.array_equal(src, F.block_perm(FR, 7)), "seed: различие и детерминизм"
    for t, g in FR.groupby("ticker"):
        ix = g.sort_values("date").index.to_numpy()
        pos = {v: i for i, v in enumerate(ix)}
        q = np.array([pos[v] for v in src[ix]])           # какая позиция бумаги стоит на месте p (иначе KeyError: чужая бумага)
        n, tail = len(ix), len(ix) % 22
        full = n - tail
        for a in range(0, full, 22):                      # блок 22 внутри бумаги: подряд, порядок внутри блока сохранён
            blk = q[a:a + 22]
            assert (np.diff(blk) == 1).all() and blk[0] % 22 == 0, f"{t}: блок не целый"
        assert (q[full:] == np.arange(full, n)).all(), "неполный хвост остаётся последним на месте"


def test_block_perm_properties_and_mutants():
    _perm_props(FIN)
    assert caught(_perm_props, mutant("c1_final", ("order = rng.permutation(len(blocks))", "order = np.arange(len(blocks))"), tag="perm_identity"))
    assert caught(_perm_props, mutant("c1_final", ("tail = [blocks.pop()] if len(blocks[-1]) != BLOCK else []", "tail = []"), tag="perm_tail_shuffled"))
    assert caught(_perm_props, mutant("c1_final", ("BLOCK, N_PERM = 22, 19", "BLOCK, N_PERM = 5, 19"), tag="perm_block5"))


# ---------- c2_control ----------
def _c2(F, mp, d1_seq, d1_f=0.30):
    cap, it = [], iter(d1_seq)
    top = np.random.default_rng(2).uniform(size=len(FR)) < 0.3
    mp.setattr(LD, "chain_run", lambda fp, steps, ch, b0, chain, tp, drop=None: (cap.append((fp, tp)), np.zeros(len(fp)))[1])
    mp.setattr(D, "d1_of", lambda fr, lf, years=None: next(it))
    return F.c2_control(FR, [], {}, "H", ["D1"], top, d1_f), cap, top


def _c2_check(F, mp):
    seq = [0.30] * 5 + [0.20] * 4 + [0.40] * 10      # n_le = 9 (равенство входит) → p = 10/20
    res, cap, top = _c2(F, mp, seq)
    assert len(cap) == 19 and res["n_le"] == 9 and res["p"] == pytest.approx(0.5)
    real_fin = FIN
    for i, (fp, tp) in enumerate(cap, start=1):
        src = real_fin.block_perm(FR, i)
        for c in [c for c in STATE + ["rvc", "lg"] if c in FR.columns]:
            assert np.array_equal(fp[c].to_numpy(), FR[c].to_numpy()[src]), f"seed {i}: столбец {c} не переставлен единым индексом"
        for c in ("y", "tp", "lh", "date", "ticker"):
            assert fp[c].equals(FR[c]), f"seed {i}: переставлен столбец {c}, которого нет среди состояний"
        assert np.array_equal(tp, top[src]), f"seed {i}: терциль G1 не переставлен вместе с состояниями"
    assert not np.array_equal(cap[0][0]["xD"].to_numpy(), cap[1][0]["xD"].to_numpy())
    res2, _, _ = _c2(F, mp, [0.5] * 19)
    assert res2["p"] == pytest.approx(0.05), "минимум p при 19 перестановках = 0,05"


def test_c2_control_known_answers(monkeypatch):
    _c2_check(FIN, monkeypatch)


@pytest.mark.parametrize("tag,old,new", [
    ("no_permutation", "fp[c] = fr[c].to_numpy()[src]", "fp[c] = fr[c].to_numpy()"),
    ("top_not_permuted", "None if top is None else top[src]", "top"),
    ("strict_less", "d <= d1_f for d in d1s", "d < d1_f for d in d1s"),
    ("p_no_plus_one", "p=(1 + n_le) / (N_PERM + 1)", "p=n_le / (N_PERM + 1)"),
    ("y_in_permuted_cols", 'cols = [c for c in LD.STATE_COLS if c in fr.columns] + ["rvc", "lg"]', 'cols = [c for c in LD.STATE_COLS if c in fr.columns] + ["rvc", "lg", "y"]'),
    ("only_18_perms", "BLOCK, N_PERM = 22, 19", "BLOCK, N_PERM = 22, 18"),
])
def test_c2_control_mutants_caught(monkeypatch, tag, old, new):
    assert caught(_c2_check, mutant("c1_final", (old, new), tag="c2_" + tag), monkeypatch), tag


# ---------- цепочка и абляции ----------
def _chain_check(L, mp):
    mp.setattr(L, "build", lambda name, fr, steps, ch, base, top=None, lf_d=None: (base + 1.0, []))
    ch = {"H": np.zeros(2)}
    assert L.chain_run(None, None, ch, "H", ["P1", "L1", "D1"], None).tolist() == [3.0, 3.0]
    assert L.chain_run(None, None, ch, "H", ["P1", "L1", "D1"], None, drop="L1").tolist() == [2.0, 2.0], "абляция выбрасывает ступень"
    top = np.array([True, False])
    # G1 = D1 в верхнем терциле, иначе база до D1: D1 → [1, 1]; до D1 = [0, 0]
    assert L.chain_run(None, None, ch, "H", ["D1", "G1"], top).tolist() == [1.0, 0.0]


def test_chain_run_drop_and_g1(monkeypatch):
    _chain_check(LD, monkeypatch)
    assert caught(_chain_check, mutant("c1_ladder", ("        if nm == drop:\n            continue\n", ""), tag="drop_ignored"), monkeypatch)
    assert caught(_chain_check, mutant("c1_ladder", ("base = np.where(top, base, pre_d)", "base = np.where(top, pre_d, base)"), tag="g1_swapped"), monkeypatch)


def _abl_check(F, mp):
    calls = []
    mp.setattr(LD, "chain_run", lambda fr, steps, ch, b0, chain, top, drop=None: (calls.append(drop), np.zeros(1))[1])
    mp.setattr(D, "d1_of", lambda fr, lf, years=None: 0.33)
    chain = ["P1", "X1", "L1", "W1", "U1", "D1", "G1"]
    rows = F.ablations(None, [], {}, "H", chain, None, 0.30)
    assert calls == chain[:6] and [r["dropped"] for r in rows] == chain[:6], "≤ 6 абляций по порядку цепочки"
    assert rows[0]["delta_pct"] == pytest.approx(10.0), "Δ = 100·(D1 без ступени / D1 F − 1): положительно, если ступень помогала"


def test_ablations_known_and_sign_mutant(monkeypatch):
    _abl_check(FIN, monkeypatch)
    assert caught(_abl_check, mutant("c1_final", ("100 * (d / d1_f - 1)", "100 * (1 - d / d1_f)"), tag="abl_sign"), monkeypatch)
    assert caught(_abl_check, mutant("c1_final", ("for nm in chain[:6]:\n        lf", "for nm in chain[:7]:\n        lf"), tag="abl_7"), monkeypatch)
