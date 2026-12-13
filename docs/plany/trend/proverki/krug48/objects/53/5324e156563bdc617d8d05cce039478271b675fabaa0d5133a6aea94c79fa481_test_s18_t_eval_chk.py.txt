"""S-T-EVAL (Ж-262, Ж-263; E.G1), тестировщик: `t_eval_chk.problems`, `t_eval.write/check` на синтетическом мире (2198 дат D_M, B = 200); всё пишется только в tmp.
Выходы оценки — `S_TL_*` (дирижёр 12.11: `S_T_*` принадлежат Ж-256 и не читаются, не пишутся). Мутации: Холм N = строки / максимум по ключам (№ 103, № 178, T-M10), знак Δ / «лучше–хуже» (№ 125), «подтверждено» при p ≥ 0,05 (№ 158),
подменённое число, база не S-RCK / не А1, T-DEC без условия, Σ вкладов ≠ Δ, ключ `S.T.eval` позже таблиц, `--check` пишет (№ 123, T-M11). Мутант портит таблицу t (или подменяет настоящую функцию); настоящий проверяющий обязан вернуть непустой список."""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import pytest

import test_s18_t_eval_fx as FX
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import t_eval as E
from models_v2.s18 import t_eval_chk as K
from models_v2.s18 import t_eval_cfg as C
from models_v2.s18 import t_eval_gd as GD
from models_v2.s18 import t_eval_par as PAR
from models_v2.s18 import t_eval_tab as T

GAIN = {"S-RCKT": 0.05, "S-RCKTp": 0.01, "S-RCKTs": 0.015, "S-RCKT0": 0.02, "S-RCDT": 0.01}


def stub_params():
    r = [dict(variant="S-RCKT", kind="months", item="share_theta_nonzero", key="", value=0.4), dict(variant="S-RCKT", kind="note", item="w_g6", key=PAR.NOTE, value=0.0)]
    r += [dict(variant="S-RCKT", kind="lnratio", item="q", key=k, value=v) for k, v in (("q01", -0.1), ("q50", 0.0), ("q99", 0.1))]
    r += [dict(variant="S-RCKT", kind="decomp_vs_rck", item=i, key="", value=v) for i, v in (("frozen_pi", -0.3), ("layer_reaction", -0.2), ("total", -0.5))]
    return pd.DataFrame(r)


def synth_t(inp: dict) -> dict:
    """Те же функции, что `E.compute`, кроме тяжёлых (чтение parquet): params / sel — заглушки."""
    rv, tp, F = inp["rv"], inp["tp"], inp["F"]
    ls = T.losses(rv, F)
    spa = T.spa_blocks(ls)
    act = np.asarray(inp["d"] >= pd.Timestamp(C.ACTIVE_FROM))
    tb, st = T.table(rv, tp, F, ls), T.stats(tp, ls, spa, inp["N"], inp["N_wide"], act)
    yrs, cnc, par = GD.years(tp, ls), GD.conc(tp, ls), stub_params()
    g = GD.guard(yrs, cnc)
    return dict(table=tb, stats=st, guard=g, conc=cnc, years=yrs, spa=T.spa_table(spa), mcs=pd.DataFrame({"a": [1.0]}), power=T.power_table(tp, ls), params=par, sel=pd.DataFrame({"a": [1.0]}), dec=GD.dec_rows(tb, g, st, par), identity=GD.identity_gap(yrs))


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(p, d):
    p.write_text(json.dumps(d, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("w")
    with pytest.MonkeyPatch.context() as mp:
        FX.patch_boot(mp)
        rv, tp, d, F = FX.world(gain=GAIN)
        inp = dict(rv=rv, tp=tp, d=d, F=F, N=868, N_wide=3441)
        t = synth_t(inp)
        rep = tmp / "rep"
        rep.mkdir()
        write_json(tmp / "CHECKPOINT.json", {"S.T.registered": dict(n=868, n_wide=3441, c0=True, registered_at="12.11.2026 22:30:00")})
        pd.DataFrame(dict(series=list(K.SAVED), qlike=[t["table"].set_index("series").at[k, "qlike"] for k in K.SAVED])).to_csv(rep / "S_RCD_TABLE.csv", index=False)
        mp.setattr(C, "CKPT", tmp / "CHECKPOINT.json")
        yield inp, t, rep
    S.idx_for.cache_clear()


@pytest.fixture
def boot(monkeypatch, world):
    FX.patch_boot(monkeypatch)
    monkeypatch.setattr(C, "CKPT", world[2].parent / "CHECKPOINT.json")
    yield
    monkeypatch.undo()
    S.idx_for.cache_clear()


def copy_t(t):
    return {k: (v.copy() if isinstance(v, pd.DataFrame) else v) for k, v in t.items()}


def all_p(t, inp, rep):
    return K.p_const(inp) + K.p_qlike(t, inp) + K.p_saved(t, rep) + K.p_stats(t, inp) + K.p_dec(t, inp) + K.p_params(t) + K.p_slices(t, inp)


def test_outputs_are_s_tl_and_disjoint_from_zh256():
    assert E.OUTS == tuple("S_TL_%s.csv" % k.upper() for k in E.KEYS) and len(E.OUTS) == 11
    assert not set(E.OUTS) & {"S_T_TABLE.csv", "S_T_YEARS.csv", "S_T_SLICES.csv", "S_T_TRIMSETS.csv", "S_T_REPORT.md"} and E.REPORT == "S_TL_REPORT.md" and E.REPORT != "S_T_REPORT.md"


def test_good_world_has_no_problems_and_decision_derived(boot, world):
    inp, t, rep = world
    assert all_p(t, inp, rep) == []
    d = t["dec"].set_index("id")
    assert str(d.loc["T-DEC", "value"]) in "1234" and list(d.index[:2]) == ["H-T1", "H-T2"] and t["identity"] <= 1e-12


def test_mut_holm_n_rows_or_max_over_keys_caught_t_m10(boot, world, tmp_path):
    inp, t, rep = world
    t2, m = copy_t(t), t["stats"]["kind"] == "main"
    p = t2["stats"].loc[m, "p_dm"].to_numpy()
    t2["stats"].loc[m, "p_holm_N"] = S.holm_n(p, len(p))
    assert any("p_holm_N" in b for b in K.p_stats(t2, inp))
    t3 = copy_t(t)
    t3["stats"]["n_holm"], t3["stats"]["n_holm_wide"] = 900, 3500                      # максимум по всем S.*.registered (№ 178)
    assert any("N Холма" in b for b in K.p_stats(t3, inp))
    assert any("№ 178" in b for b in K.p_const(dict(inp, N=900, N_wide=3500)))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(C, "N_HOLM", 7)
        assert K.p_const(inp)


def test_mut_sign_words_and_confirmed_at_p_ge_005_caught_n125_n158(boot, world):
    inp, t, rep = world
    t2 = copy_t(t)
    t2["stats"]["delta_pct"] = -t2["stats"]["delta_pct"]
    assert any("знак или база" in b for b in K.p_stats(t2, inp))
    t3, m = copy_t(t), t["stats"]["kind"] == "main"
    t3["stats"].loc[m, "p_holm_N"] = 0.2
    t3["stats"].loc[m, "verdict"] = "лучше B; подтверждено (p Холма N < 0,05 и p SPA < 0,05)"
    assert any("подтверждено" in b for b in K.p_stats(t3, inp))
    t4 = copy_t(t)
    t4["stats"].loc[m, "delta_pct"] = 0.1
    t4["stats"].loc[m, "verdict"] = "лучше B; подтверждено (p Холма N < 0,05 и p SPA < 0,05)"
    assert any("№ 125" in b or "№ 158" in b for b in K.p_stats(t4, inp))
    assert not t["stats"][m]["verdict"].str.contains("эквивал").any()


def test_mut_substituted_number_and_wrong_base_caught(boot, world):
    inp, t, rep = world
    for col, f in (("qlike", lambda v: v * 1.0001), ("d_S-RCK_pct", lambda v: v + 1e-6), ("d_S-RCKTp_pct", lambda v: -v)):
        t2 = copy_t(t)
        i = t2["table"].index[t2["table"]["series"] == "S-RCKT"][0]
        t2["table"].loc[i, col] = f(t2["table"].loc[i, col])
        assert K.p_qlike(t2, inp), col
    t3 = copy_t(t)
    t3["table"]["d_S-RCK_pct"] = t3["table"]["d_S-RCKTp_pct"]
    assert K.p_qlike(t3, inp)
    t4 = copy_t(t)
    j = t4["stats"].index[(t4["stats"]["hypothesis"] == "S-RCKT|K2") & (t4["stats"]["kind"] == "main")][0]
    t4["stats"].loc[j, "lo90"] += 1e-6
    assert any("интервал" in b for b in K.p_stats(t4, inp))
    t5 = copy_t(t)
    t5["table"]["n"] = C.N_D - 44
    assert K.p_qlike(t5, inp)


def test_mut_tdec_conditions_and_deltas_caught(boot, world):
    inp, t, rep = world
    for i in ("H-T1", "H-T2", "T против А1b", "T против А2", "У к W5-G", "У к S-RCK", "подтверждение H-T1", "подтверждение H-T2"):
        t2 = copy_t(t)
        d = t2["dec"]
        d.loc[d["id"] == i, "passed"] = not bool(d.loc[d["id"] == i, "passed"].iloc[0])
        assert K.p_dec(t2, inp), i
    t3 = copy_t(t)
    d = t3["dec"]
    d.loc[d["id"] == "T-DEC", "value"] = "1" if str(d.loc[d["id"] == "T-DEC", "value"].iloc[0]) != "1" else "4"
    assert any("T-DEC" in b for b in K.p_dec(t3, inp))
    t4 = copy_t(t)
    t4["dec"].loc[t4["dec"]["id"] == "H-T1", "value"] += 0.01      # Δ подменено
    assert any("H-T1" in b for b in K.p_dec(t4, inp))
    t5 = copy_t(t)
    y = t5["years"]
    y.loc[y.index[(y["series"] == "S-RCKT") & (y["base"] == "S-RCK") & (y["period"] == "2020")][0], "contrib_pct"] += 1e-9
    assert any("Σ вкладов" in b for b in K.p_dec(t5, inp))
    t6 = copy_t(t)
    t6["dec"].loc[t6["dec"]["id"] == "T-DEC", "text"] = "без отметки"
    assert any("W.G6" in b for b in K.p_dec(t6, inp))


def test_mut_slice_and_constants_caught(boot, world, monkeypatch):
    inp, t, rep = world
    t2 = copy_t(t)
    c = t2["conc"]
    c.loc[c.index[(c["series"] == "S-RCKT") & (c["base"] == "S-RCK") & (c["item"] == "no_day")][0], "value"] += 1e-6
    assert any("2022-02-24" in b for b in K.p_slices(t2, inp))
    for name, val in (("KTRIM", 21), ("N_WIDE", 6), ("M_FAMILY", 5)):
        monkeypatch.setattr(C, name, val)
        assert K.p_const(inp), name
        monkeypatch.undo()
        monkeypatch.setattr(C, "CKPT", world[2].parent / "CHECKPOINT.json")
    monkeypatch.setitem(C.THR, "У2-S", 0.6)
    assert K.p_const(inp)
    monkeypatch.undo()
    monkeypatch.setattr(C, "CKPT", world[2].parent / "CHECKPOINT.json")
    assert K.p_const(inp) == []


def key_setup(tmp_path, written="12.11.2026 23:47:00", registered="12.11.2026 22:30:00", mtime="12.11.2026 23:48:00"):
    rep, ckpt = tmp_path / "rep", tmp_path / "CHECKPOINT.json"
    rep.mkdir(parents=True)
    tx = {n: "# " + K.MARK[2:] + "\nx\n1\n" for n in E.OUTS}
    for n, v in tx.items():
        (rep / n).write_text(v, encoding="utf-8")
        ts = time.mktime(time.strptime(mtime, "%d.%m.%Y %H:%M:%S"))
        os.utime(rep / n, (ts, ts))
    write_json(ckpt, {"S.T.registered": dict(registered_at=registered), C.KEY: dict(written_at=written, outputs={n: sha(v.encode("utf-8")) for n, v in tx.items()})})
    return rep, ckpt, tx


def test_p_key_order_known_answers_and_mutations(tmp_path):
    rep, ckpt, tx = key_setup(tmp_path)
    assert K.p_key({}, rep, ckpt, tx) == []
    r2, c2, tx2 = key_setup(tmp_path / "late", written="12.11.2026 23:49:00")          # ключ после таблиц с p
    assert any("позже самой ранней таблицы" in b for b in K.p_key({}, r2, c2, tx2))
    r3, c3, tx3 = key_setup(tmp_path / "pre", registered="12.11.2026 23:50:00")
    assert any("регистрации" in b for b in K.p_key({}, r3, c3, tx3))
    r4, c4, tx4 = key_setup(tmp_path / "hash")
    tx4[E.OUTS[0]] += "2\n"                                                              # число подменено, хэш ключа прежний
    assert any("хэш таблицы" in b for b in K.p_key({}, r4, c4, tx4))
    r5, c5, tx5 = key_setup(tmp_path / "mark")
    tx5[E.OUTS[10]] = "без пометки\n"
    assert any("пометка" in b for b in K.p_key({}, r5, c5, tx5))
    c6 = tmp_path / "nokey.json"
    write_json(c6, {"S.T.registered": {}})
    assert K.p_key({}, rep, c6, tx) == ["ключа S.T.eval нет"]


def test_write_puts_key_before_tables_check_read_only_and_never_touches_zh256_files(tmp_path, boot, monkeypatch):
    rep, ckpt = tmp_path / "rep", tmp_path / "CHECKPOINT.json"
    rep.mkdir()
    write_json(ckpt, {"S.T.registered": dict(registered_at="01.01.2026 00:00:00", n=868, n_wide=3441, c0=True)})
    old = {n: "чужое Ж-256 %s\n" % n for n in ("S_T_TABLE.csv", "S_T_YEARS.csv", "S_T_SLICES.csv", "S_T_TRIMSETS.csv", "S_T_REPORT.md")}
    for n, v in old.items():
        (rep / n).write_text(v, encoding="utf-8")
    pd.DataFrame(dict(series=list(K.SAVED), qlike=[1.0] * len(K.SAVED))).to_csv(rep / "S_RCD_TABLE.csv", index=False)
    rv, tp, d, F = FX.world(gain=GAIN)
    inp = dict(rv=rv, tp=tp, d=d, F=F, N=868, N_wide=3441)
    series = tmp_path / "ser.parquet"
    series.write_bytes(b"x")
    monkeypatch.setattr(C, "CKPT", ckpt)
    monkeypatch.setattr(C, "SERIES", {"S-RCKT": (series, "F", "X1_R")})
    monkeypatch.setattr(C, "load_inputs", lambda c=None: inp)
    monkeypatch.setattr(E, "compute", synth_t)
    monkeypatch.setattr(E, "inputs_sha", lambda: {"x": "0"})
    log, orig = [], type(rep).write_text
    monkeypatch.setattr(type(rep), "write_text", lambda self, *a, **k: (log.append(self.name), orig(self, *a, **k))[1])
    E.write(rep, ckpt)
    monkeypatch.setattr(type(rep), "write_text", orig)
    assert log[0] == "CHECKPOINT.json" and sorted(log[1:]) == sorted(E.OUTS) and not set(log) & set(old)
    assert all((rep / n).read_text(encoding="utf-8") == v for n, v in old.items())
    k = json.loads(ckpt.read_text(encoding="utf-8"))[E.KEY]
    assert (k["n_holm"], k["n_holm_wide"], k["m_family"], k["boot"], k["lag_main"], k["ktrim"]) == (868, 3441, 7, 10000, 8, 22) and set(k["outputs"]) == set(E.OUTS)
    h0 = E.tree_hash(rep, ckpt)
    assert E.OUTS[0] in "".join(h0) and not any("S_T_TABLE" in x for x in h0)       # выходы Ж-256 не в хэше `--check`
    E.check(rep, ckpt)
    assert E.tree_hash(rep, ckpt) == h0 and all((rep / n).read_text(encoding="utf-8") == v for n, v in old.items())
    def writing_compute(i):                                                           # мутант T-M11: `--check` пишет таблицу
        (rep / E.OUTS[10]).write_text((rep / E.OUTS[10]).read_text(encoding="utf-8") + "x\n", encoding="utf-8")
        return synth_t(i)
    monkeypatch.setattr(E, "compute", writing_compute)
    assert any("изменил" in b or "≠" in b for b in E.check(rep, ckpt))
