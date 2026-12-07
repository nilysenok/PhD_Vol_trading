"""В27-SLOJ: слой S (смесь с HAR-J, вес PIT). Синтетика, в сеть и к настоящим данным не ходит. Известный ответ, PIT, мутанты, порог пар, ворота."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_nhs import forms, gate, layer, source, spec


def panel(n=160, tickers=("A", "B", "C"), seed=0):
    """Три бумаги, h = 1: цель строки — RV следующей сессии. Столбцы date, ticker, rv (цель строки), tp."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-03", periods=n + 1)
    rows = []
    for t in tickers:
        rv = np.exp(rng.normal(-7, 0.4, n + 1))
        rows.append(pd.DataFrame({"date": d[:-1], "ticker": t, "rv": rv[1:], "tp": d[1:]}))
    return pd.concat(rows, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)


def weights_of(df, F, f, **kw):
    return layer.weights(df["date"], df["tp"], df["rv"], F, f, **kw)


# --- известный ответ ---------------------------------------------------------------------------------------------------------------------------------------
def test_znat_w0_ryad_ne_menyaetsya_pobitno():
    df = panel()
    F, f = df["rv"].to_numpy() * 1.3, df["rv"].to_numpy() * 0.7
    assert np.array_equal(layer.mix(F, f, 0.0), F)
    assert np.array_equal(layer.mix(F, np.full(len(F), np.nan), 0.7), F)  # нет опоры — F побитно


def test_synth_ves_1_kogda_opora_tochna():
    df = panel()
    F, f = df["rv"].to_numpy() * 2.0, df["rv"].to_numpy()
    w, n = weights_of(df, F, f)
    assert (w[n >= layer.MINP] == 1.0).all() and (w[n < layer.MINP] == 0.0).all()
    assert (w == 1.0).any()


def test_synth_ves_0_kogda_ryad_tochen():
    df = panel()
    w, _ = weights_of(df, df["rv"].to_numpy(), df["rv"].to_numpy() * 2.0)
    assert (w == 0.0).all()


def test_synth_ves_polovina_kogda_oshibki_simmetrichny():
    df = panel()
    a, r = 0.4, df["rv"].to_numpy()
    w, n = weights_of(df, r * np.exp(a), r * np.exp(-a))
    assert (w[n >= layer.MINP] == 0.5).all()
    Fp = layer.mix(r * np.exp(a), r * np.exp(-a), 0.5)
    assert np.allclose(Fp, r, rtol=1e-12)


def test_porog_par():
    df = panel(n=400, tickers=("A",))
    F, f = df["rv"].to_numpy() * 2.0, df["rv"].to_numpy()
    w, n = weights_of(df, F, f)
    assert layer.MINP == Ly.MINP == 60
    first = int(np.argmax(n >= 60))
    assert n[first - 1] == 59 and w[first - 1] == 0.0 and n[first] == 60 and w[first] == 1.0


def test_rv_nol_ne_vhodit_v_pul():
    df = panel(n=200, tickers=("A",))
    r = df["rv"].to_numpy().copy()
    r[:10] = 0.0
    w, n = layer.weights(df["date"], df["tp"], r, r * 2.0, r.copy() + 1e-9)
    _, n0 = weights_of(df, df["rv"].to_numpy() * 2.0, df["rv"].to_numpy())
    assert n0.max() - n.max() == 10


# --- PIT и мутанты ------------------------------------------------------------------------------------------------------------------------------------------
def spoil(df, d0):
    r = df["rv"].to_numpy().copy()
    r[(df["tp"] > d0).to_numpy()] *= 50.0  # цели, закрывающиеся строго после d0
    return r


def test_pit_ves_daty_ne_zavisit_ot_budushchih_celei():
    df = panel(n=200)
    rng = np.random.default_rng(1)
    F, f = df["rv"].to_numpy() * np.exp(rng.normal(0, 0.3, len(df))), df["rv"].to_numpy() * np.exp(rng.normal(0, 0.3, len(df)))
    d0 = df["date"].iloc[120 * 3]
    w1, _ = layer.weights(df["date"], df["tp"], df["rv"], F, f)
    w2, _ = layer.weights(df["date"], df["tp"], spoil(df, d0), F, f)
    m = (df["date"] <= d0).to_numpy()
    assert np.array_equal(w1[m], w2[m])
    assert not np.array_equal(w1[~m], w2[~m])  # порча видна позже: проверка не пустая


def test_mutant_nezakrytaya_para_lovitsya(monkeypatch):
    df = panel(n=200)
    rng = np.random.default_rng(2)
    F, f = df["rv"].to_numpy() * np.exp(rng.normal(0, 0.3, len(df))), df["rv"].to_numpy() * np.exp(rng.normal(0, 0.3, len(df)))
    d0 = df["date"].iloc[120 * 3]
    m = (df["date"] <= d0).to_numpy()
    monkeypatch.setattr(layer, "make_pairs", lambda date, tp, y, frozen=False: Ly.Pairs(np.asarray(date, "datetime64[ns]") + np.timedelta64(7, "D"), tp, y))
    w1, _ = layer.weights(df["date"], df["tp"], df["rv"], F, f)
    w2, _ = layer.weights(df["date"], df["tp"], spoil(df, d0), F, f)
    assert not np.array_equal(w1[m], w2[m])  # тест PIT на мутанте падает


def op_of(df, h=1):
    return df[["ticker", "date", "tp"]].assign(f=np.arange(len(df), dtype=float) + 1.0)


def test_opora_beretsya_iz_toi_zhe_stroki():
    df = panel(n=30)
    op = op_of(df)
    fr = source.attach(df.assign(F=1.0)[["date", "ticker", "rv", "tp", "F"]], op, False)
    exp = df.merge(op, on=["date", "ticker"])["f"].to_numpy()
    assert np.array_equal(fr["f"].to_numpy(), exp)


def test_mutant_opora_sdvinuta_na_stroku_lovitsya():
    df = panel(n=30)
    op = op_of(df)
    sh = op.assign(f=op.groupby("ticker")["f"].shift(-1))  # опора сдвинута на строку вперёд
    exp = df.merge(op, on=["date", "ticker"])["f"].to_numpy()
    got = df.assign(F=1.0).merge(sh, on=["date", "ticker"], how="left")["f"].to_numpy()
    assert not np.array_equal(got, exp)
    with pytest.raises(source.Refusal):  # хвост без опоры — отказ, а не протяжка
        source.attach(df.assign(F=1.0)[["date", "ticker", "rv", "tp", "F"]], sh, False)


def test_otkaz_bez_opory_i_pozzhe_predela():
    df = panel(n=30)
    with pytest.raises(source.Refusal):
        source.attach(df.assign(F=1.0)[["date", "ticker", "rv", "tp", "F"]], op_of(df).iloc[:-3], False)
    with pytest.raises(source.Refusal):
        source.read_opora(1, pd.Timestamp("2026-03-02"))


# --- формы: слой на кадре, K1 заново -----------------------------------------------------------------------------------------------------------------------
def test_slay_i_k1():
    df = panel()
    fr = df.assign(F=df["rv"] * 2.0, f=df["rv"])[["date", "ticker", "rv", "tp", "F", "f"]]
    g2 = np.where(np.arange(len(df)) % 5 == 0, 1e-5, 0.0)
    base = source.Base(22, [fr], g2=g2)
    out, ws = forms.slay(base)
    k = forms.with_k1(out, g2)[0]["F"].to_numpy()
    assert np.array_equal(k[g2 == 0], out[0]["F"].to_numpy()[g2 == 0])
    assert np.allclose(k[g2 > 0], out[0]["F"].to_numpy()[g2 > 0] + 1e-5)
    assert ws[0].max() == 1.0


# --- ворота ------------------------------------------------------------------------------------------------------------------------------------------------
def setup_gate(tmp_path, sha="s", status="разрешено", mode="full", form="DS"):
    df = panel(n=130, tickers=tuple(f"T{i}" for i in range(17)))  # М17 требует 17 бумаг
    F = df["rv"].to_numpy() * 2.0
    inp = tmp_path / "in.parquet"
    df.assign(f=F)[["date", "ticker", "rv", "f", "tp"]].to_parquet(inp)
    op = tmp_path / "op.parquet"
    df.assign(f=df["rv"].to_numpy())[["ticker", "date", "tp", "f"]].to_parquet(op)
    vor = tmp_path / "V.csv"
    vor.write_text(f"candidate,status,code_sha256,date,note\n{spec.gate_name(1, form, mode)},{status},{sha},2026-12-07,t\n", encoding="utf-8")
    return inp, op, vor


def run_gate(tmp_path, monkeypatch, **kw):
    inp, op, vor = setup_gate(tmp_path, **{k: v for k, v in kw.items() if k in ("sha", "status", "form")})
    monkeypatch.setattr(source, "read_opora", lambda h, upto, path=None: pd.read_parquet(op))
    return gate.run(1, kw.get("form", "DS"), "full", inp=inp, vorota=vor, out=tmp_path / "o", doc=tmp_path / "d", sha=kw.get("run_sha", "s"))


def test_vorota_otkaz_bez_razresheniya(tmp_path, monkeypatch):
    with pytest.raises(gate.Refusal):
        run_gate(tmp_path, monkeypatch, status="запрещено")
    assert not (tmp_path / "o").exists()  # ни замка, ни ряда


def test_vorota_otkaz_pri_drugom_sha(tmp_path, monkeypatch):
    with pytest.raises(gate.Refusal):
        run_gate(tmp_path, monkeypatch, run_sha="drugoi")
    assert not (tmp_path / "o").exists()


def test_vorota_forma_P_ili_net_vhoda_otkaz(tmp_path):
    inp, op, vor = setup_gate(tmp_path, form="P")
    with pytest.raises(gate.Refusal):
        gate.run(1, "P", "full", inp=inp, vorota=vor, out=tmp_path / "o", doc=tmp_path / "d", sha="s")
    with pytest.raises(gate.Refusal):
        gate.run(1, "DS", "full", inp=tmp_path / "net.parquet", vorota=vor, out=tmp_path / "o", doc=tmp_path / "d", sha="s")


def test_vorota_full_na_sinteticheskom_ryade_i_zamok(tmp_path, monkeypatch):
    r = run_gate(tmp_path, monkeypatch)
    # опора точная: слой берёт её после 60 закрытых пар; потеря ряда без слоя (F = 2·RV) = 0,5 − ln 0,5 − 1 ≈ 0,193
    assert r["w_mean"] > 0.9 and r["m17"] < 0.02 and r["passed"] == "да"
    assert (tmp_path / "o" / f"GATE_STARTED.{spec.gate_name(1, 'DS', 'full')}.lock").exists()
    with pytest.raises(gate.Refusal):  # одноразовость: повтор отказан
        run_gate(tmp_path, monkeypatch)


def test_dev_check_lovit_rashozhdenie():
    df = panel(n=40)
    a = df.assign(F=1.0, f=1.0)
    gate.dev_check([a], [a])
    with pytest.raises(RuntimeError):
        gate.dev_check([a], [a.assign(F=1.1)])


def test_t19_otkaz_bez_strok_2018(tmp_path):
    df = panel(n=60).assign(F=1.0)
    p = tmp_path / "t.parquet"
    df.to_parquet(p)
    with pytest.raises(gate.Refusal):
        gate.base_t19(1, "DS", p)


def test_t19_zamorozhennyi_ves_2019(tmp_path):
    """Вес 2019 года замороженный: порча целей 2019 года не меняет вес (пары t⁺ ≤ 31.12.2018)."""
    d = pd.bdate_range("2018-01-02", "2019-12-30")
    rng = np.random.default_rng(3)
    rv = np.exp(rng.normal(-7, 0.3, len(d) + 1))
    df = pd.DataFrame({"date": d, "ticker": "A", "rv": rv[1:], "tp": d.shift(1, freq="B")})
    F = df["rv"].to_numpy() * np.exp(rng.normal(0, 0.3, len(df)))
    f = df["rv"].to_numpy() * np.exp(rng.normal(0, 0.3, len(df)))
    w1, _ = layer.weights(df["date"], df["tp"], df["rv"], F, f, frozen=True)
    r2 = df["rv"].to_numpy().copy()
    r2[(df["tp"] > "2018-12-31").to_numpy()] *= 50
    w2, _ = layer.weights(df["date"], df["tp"], r2, F, f, frozen=True)
    m19 = (df["date"].dt.year == 2019).to_numpy()
    assert np.array_equal(w1[m19], w2[m19]) and len(set(w1[m19])) == 1


def test_t19_vorota_na_sinteticheskom_ryade(tmp_path, monkeypatch):
    d = pd.bdate_range("2018-01-02", "2019-12-30")
    rng = np.random.default_rng(4)
    rows = []
    for t in range(17):
        rv = np.exp(rng.normal(-7, 0.3, len(d) + 1))
        rows.append(pd.DataFrame({"date": d, "ticker": f"T{t}", "rv": rv[1:], "tp": d.shift(1, freq="B")}))
    df = pd.concat(rows, ignore_index=True)
    inp, op, vor = tmp_path / "in.parquet", tmp_path / "op.parquet", tmp_path / "V.csv"
    df.assign(F=df["rv"] * 2.0).to_parquet(inp)
    df.assign(f=df["rv"])[["ticker", "date", "tp", "f"]].to_parquet(op)
    vor.write_text(f"candidate,status,code_sha256,date,note\n{spec.gate_name(1, 'DS', 't19')},разрешено,s,2026-12-07,t\n", encoding="utf-8")
    monkeypatch.setattr(source, "read_opora", lambda h, upto, path=None: pd.read_parquet(op))
    r = gate.run(1, "DS", "t19", inp=inp, vorota=vor, out=tmp_path / "o", doc=tmp_path / "d", sha="s")
    assert r["n"] > 0
    assert r["m17"] < 1e-9  # вес замороженный на 31.12.2018 = 1 (опора точна), строки 2019 года


def test_sha_koda_est():
    assert len(gate.code_sha()) == 64
