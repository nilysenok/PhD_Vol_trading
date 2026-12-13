"""W15-HW, склад энергий групп Хаара (`whw_data`): известный ответ на синтетических барах (в т. ч. с отсутствующими слотами), тождества (E_S + E_L = RV, Σ уровней = RV,
E_L = ¼·RV₄₀), перестановка баров HWp (набор r, RV, нули, ключ по дате), вход φ только по сессии d, PIT, запись. Мутанты HW-D* — копии в tmp.
Контроль стенда: неизменённая копия проходит все проверки. Реальные данные не читаются (синтетические бары, index_days=None); склад scratchpad — только тождества."""
from __future__ import annotations

import numpy as np
import pytest
import s18_whw_helpers as H

BARS = H.synth_bars()
BARS_DROP = H.synth_bars(drop=True, seed=H.SEEDS["drop"])
E_COLS = ["rv", "es", "el", "e0", "e1", "e2", "e3", "e4", "e5", "e6", "rv40", "phi"]


def a_known(W):
    for bars in (BARS, BARS_DROP):
        got = W.from_bars(bars, None).set_index("date")
        ref = H.oracle_energies(bars)
        assert list(got.index) == list(ref.index)
        for c in E_COLS:
            assert np.allclose(got[c].to_numpy(), ref[c].to_numpy(), rtol=1e-11, atol=1e-12), c
        assert (got["n_bars"].to_numpy() == ref["n_bars"].to_numpy()).all()
    assert (BARS_DROP.groupby(BARS_DROP["begin"].dt.normalize()).size() < 53).any()        # проверка не слепа к отсутствующим слотам
    assert (W.from_bars(BARS, None)["e0"] > 0).all() and (W.from_bars(BARS, None)["es"] > 0).all()


def a_identity(W):
    for bars in (BARS, BARS_DROP):
        df = W.from_bars(bars, None)
        assert not W.identity_bad(df)
        rv = df["rv"].to_numpy()
        assert (np.abs(df["es"] + df["el"] - rv) <= 1e-12 * rv).all()                                        # E_S + E_L = RV
        assert (np.abs(df[["e%d" % j for j in range(7)]].sum(1) - rv) <= 1e-12 * rv).all()                  # Σ энергий уровней = RV
        assert (np.abs(4.0 * df["el"] - df["rv40"]) <= 1e-12 * rv).all()                                    # E_L = ¼·RV₄₀ (независимая сумма блоков)
        assert (np.abs(df["esp"] + df["elp"] - rv) <= 1e-12 * rv).all()                                      # перестановка сохраняет RV


def a_identity_detector(W):
    """Детектор тождеств не слеп: подпорченный склад отказан (каждое из четырёх тождеств и диапазон phi)."""
    df = W.from_bars(BARS, None)
    for col, k in (("es", 1.001), ("el", 0.999), ("e0", 1.002), ("e3", 1.01), ("rv40", 1.001), ("esp", 1.01), ("elp", 0.99)):
        d2 = df.copy()
        d2[col] = d2[col] * k
        assert W.identity_bad(d2), col
    d3 = df.copy()
    d3.loc[0, "phi"] = 1.5
    assert W.identity_bad(d3), "phi вне [0; 1]"
    d4 = df.copy()
    d4.loc[0, "e1"] = np.nan
    assert W.identity_bad(d4), "NaN"


def a_perm(W):
    """Перестановка HWp: отсортированный набор r присутствующих слотов побитно, отсутствующие слоты и дополнение — 0, E_S,π/E_L,π — независимый Хаар переставленного вектора,
    перестановка действует (не тождественна) и зависит от даты (ключ [PERM_SEED, ГГГГММДД]), повторяема."""
    g = W.grid(BARS_DROP, None)
    G, pr, days = g["G"], g["pr"], g["days"]
    P = W.perm_grid(G, pr, days)
    assert np.array_equal(np.sort(np.where(pr, G, np.inf), 1), np.sort(np.where(pr, P, np.inf), 1))     # набор r побитно
    assert not np.any(P[~pr]) and not np.any(G[~pr])                                                     # нули на месте
    assert (pr.sum(1) < 53).any() and not np.array_equal(P, G)
    assert np.mean([not np.array_equal(P[s], G[s]) for s in range(len(days))]) > 0.9
    assert np.array_equal(P, W.perm_grid(G, pr, days))                                                   # детерминировано
    df = W.from_bars(BARS_DROP, None)
    for s in (0, 3, 7):
        e = H.vec_energies(P[s])
        assert abs(df["esp"][s] - e["es"]) <= 1e-11 * df["rv"][s] and abs(df["elp"][s] - e["el"]) <= 1e-11 * df["rv"][s], s
    assert (np.abs(df["elp"] - df["el"]) > 1e-9).mean() > 0.8
    Gs, ps = np.tile(np.arange(1.0, 65.0), (3, 1)), np.ones((3, 64), bool)
    idx = W.perm_grid(Gs, ps, days[:3])
    assert not (np.array_equal(idx[0], idx[1]) or np.array_equal(idx[1], idx[2]))                       # ключ зависит от даты


def a_pit(W):
    """Порча баров сессий > s* не меняет строк ≤ s* ни в одной колонке (в т. ч. phi, esp, elp); строку s* + 1 меняет."""
    base = W.from_bars(BARS, None).set_index("date")
    s = base.index[6]
    b = BARS.copy()
    late = (b["begin"].dt.normalize() > s).to_numpy()
    for c in ("open", "high", "low", "close"):
        b.loc[late, c] = b.loc[late, c].to_numpy() * np.linspace(0.9, 1.3, int(late.sum()))
    c2 = W.from_bars(b, None).set_index("date")
    up = base.index <= s
    for col in W.COLS[1:]:
        assert np.array_equal(base[col][up].to_numpy(), c2[col].reindex(base.index[up]).to_numpy()), col
    nxt = base.index[~up][0]
    assert not np.array_equal(base.loc[nxt, ["phi", "el", "rv"]].to_numpy(float), c2.loc[nxt, ["phi", "el", "rv"]].to_numpy(float))


def a_write(W, tmp):
    days = W.from_bars(BARS, None)
    p = tmp / "s" / "whw_days.parquet"
    assert W.write(p, (days, "sha1")) is True
    assert W.write(p, (days, "sha1")) is False                          # то же содержимое — файл не тронут
    d2 = days.copy()
    d2.loc[0, "n_bars"] = d2.loc[0, "n_bars"] + 1                       # тождества целы, содержимое иное
    assert H.caught(W.write, p, (d2, "sha1")), "перезапись иного содержимого не отказана (№ 174)"
    bad = days.copy()
    bad["es"] = bad["es"] * 1.5
    q = tmp / "b" / "whw_days.parquet"
    assert H.caught(W.write, q, (bad, "sha1")), "тождества нарушены, запись не отказана"
    assert not q.exists()


CHECKS = (a_known, a_identity, a_identity_detector, a_perm, a_pit)
PRM = 'out[s, k] = G[s, k][np.random.default_rng([PERM_SEED, int(day.strftime("%Y%m%d"))]).permutation(len(k))]'
SLOTS = 'G[i, t["slot"].to_numpy()], pr[i, t["slot"].to_numpy()] = t["r"].to_numpy(float), True'
EL = 'e["el"] = sum(e["e%d" % j] for j in range(1, J + 1) if j not in SHORT) + e["e0"]'
MUTS = {
    "HW-D1_el_bez_e0": ([(EL, EL.replace(' + e["e0"]', ""))], (a_known, a_identity)),
    "HW-D2_korotkaya_gruppa_tolko_uroven_1": ([("N, J, SHORT = 64, 6, (1, 2)", "N, J, SHORT = 64, 6, (1,)")], (a_known, a_identity)),
    "HW-D3_haar_bez_sqrt2": ([("    ds.append((ev - od) / np.sqrt(2.0))", "    ds.append((ev - od) / 2.0)")], (a_known, a_identity)),
    "HW-D4_e0_bez_masshtaba": ([('e["e0"] = a ** 2 * DY.SCALE', 'e["e0"] = a ** 2')], (a_known, a_identity)),
    "HW-D5_perm_po_vsem_slotam": ([("k = np.flatnonzero(pr[s])", "k = np.arange(G.shape[1])")], (a_perm,)),
    "HW-D6_perm_tozhdestvennaya": ([(PRM, "out[s, k] = G[s, k]")], (a_perm,)),
    "HW-D7_klyuch_perm_bez_daty": ([('int(day.strftime("%Y%m%d"))', "0")], (a_perm,)),
    "HW-D8_phi_po_sessii_d_plus_1": ([('out["phi"] = out["el"] / out["rv"]', 'out["phi"] = (out["el"] / out["rv"]).shift(-1).fillna(0.5)')], (a_known, a_pit)),
    "HW-D9_phi_iz_es": ([('out["phi"] = out["el"] / out["rv"]', 'out["phi"] = out["es"] / out["rv"]')], (a_known,)),
    "HW-D10_sloty_szhaty_bez_propuskov": ([(SLOTS, 'sl = t.groupby("date").cumcount().to_numpy()\n    G[i, sl], pr[i, sl] = t["r"].to_numpy(float), True')], (a_known,)),
    "HW-D11_perm_menyaet_RV": ([(".permutation(len(k))]", ".permutation(len(k))] * 1.01")], (a_identity, a_perm)),
    "HW-D12_rv40_bloki_po_2": ([("b40 = G.reshape(len(days), N // 4, 4).sum(2)", "b40 = G.reshape(len(days), N // 2, 2).sum(2)")], (a_known, a_identity)),
    "HW-D13_vybroshen_pervyj_bar": ([("t = WA.bars_table(bars, dd)", "t = WA.bars_table(bars, dd).iloc[1:]")], (a_known,)),
    "HW-D14_esp_elp_pereputany": ([('out["esp"], out["elp"] = ep["es"], ep["el"]', 'out["esp"], out["elp"] = ep["el"], ep["es"]')], (a_perm,)),
    "HW-D15_perm_mezhdu_sessiyami": ([(PRM, "out[s, k] = G[(s + 1) % len(days), :][k]")], (a_perm,)),
    "HW-D16_dopusk_tozhdestv_1e2": ([("TOL_ID = 1e-12", "TOL_ID = 1e-2")], (a_identity_detector,)),
    "HW-D17_es_x2": ([('e["es"] = sum(e["e%d" % j] for j in SHORT)', 'e["es"] = 2 * sum(e["e%d" % j] for j in SHORT)')], (a_known, a_identity)),
}


def test_control_copy_is_clean(tmp_path):
    W = H.load_copy(tmp_path, "whw_data", [(SLOTS, SLOTS)], "ctl")
    for c in CHECKS:
        c(W)
    a_write(W, tmp_path)


def test_real_module_passes(tmp_path):
    for c in CHECKS:
        c(H.WD)
    a_write(H.WD, tmp_path)


@pytest.mark.parametrize("mid", sorted(MUTS))
def test_mutant_is_caught(mid, tmp_path):
    pairs, checks = MUTS[mid]
    W = H.load_copy(tmp_path, "whw_data", pairs, "m")
    assert any(H.caught(c, W) for c in checks), mid


def test_mutant_write_overwrite_allowed_is_caught(tmp_path):
    W = H.load_copy(tmp_path, "whw_data", [('        if not same:\n            raise SystemExit("склад HW существует с иным содержимым — перезапись запрещена")', "        same = True")], "w")
    assert H.caught(a_write, W, tmp_path / "m1")


def test_mutant_write_without_identity_guard_is_caught(tmp_path):
    W = H.load_copy(tmp_path, "whw_data", [('    if bad:\n        raise SystemExit("склад HW: %s — запись отказана" % "; ".join(bad))', "    pass")], "w2")
    assert H.caught(a_write, W, tmp_path / "m2")


def test_write_is_atomic_no_tmp_left(tmp_path):
    days = H.WD.from_bars(BARS, None)
    p = tmp_path / "x" / "whw_days.parquet"
    H.WD.write(p, (days, "s"))
    assert [f.name for f in p.parent.iterdir()] == ["whw_days.parquet"]
    assert H.WD.read_meta(p)["v"] == H.WD.VERSION
    assert H.WD.load(p).equals(days)


def test_load_refuses_wrong_version(tmp_path):
    days = H.WD.from_bars(BARS, None)
    p = tmp_path / "v" / "whw_days.parquet"
    H.WD.write(p, (days, "s"))
    import pyarrow.parquet as pq
    t = pq.read_table(p)
    pq.write_table(t.replace_schema_metadata({b"v": b"whw-days-0"}), p)
    with pytest.raises(SystemExit):
        H.WD.load(p)


def test_write_boevoj_requires_registry_before_write(tmp_path, monkeypatch):
    """`--write` (боевой склад) — только после регистрации: `w1_reg.require` до записи (№ 164, 174); `--write-scratch` реестра не требует. Пути — tmp, вызов `write` — заглушка."""
    from models_v2.s18 import w1_reg as REG

    def boom(team, cfg, *a, **k):
        raise SystemExit("нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогона)")

    def stub(W, calls):
        W.STORE, W.SCR_STORE = tmp_path / "boev" / "s.parquet", tmp_path / "scr" / "s.parquet"
        W.write = lambda p, built=None: calls.append(p) or True

    monkeypatch.setattr(REG, "require", boom)
    for tag, pairs in (("ok", [(PRM, PRM)]), ("mut", [('            REG.require("HW", "W15-HW1")        # боевой склад — только после регистрации\n', "            pass\n")])):
        calls = []
        W = H.load_copy(tmp_path, "whw_data", pairs, "rq" + tag)
        stub(W, calls)
        try:
            W.main(["--write"])
            refused = False
        except SystemExit:
            refused = True
        assert refused == (tag == "ok") and bool(calls) == (tag == "mut"), (tag, refused, calls)
    calls = []
    W = H.load_copy(tmp_path, "whw_data", [(PRM, PRM)], "rqs")
    stub(W, calls)
    assert W.main(["--write-scratch"]) == 0 and calls == [W.SCR_STORE]


@pytest.mark.skipif(not H.HAS_STORE, reason="нет склада scratchpad автора")
def test_scratch_store_identities():
    st = H.WD.load(H.WD.SCR_STORE)
    assert not H.WD.identity_bad(st)
    assert len(st) == 3124 and st["date"].is_monotonic_increasing and st["date"].is_unique
    assert np.allclose(st["phi"], st["el"] / st["rv"], rtol=1e-14, atol=0)
