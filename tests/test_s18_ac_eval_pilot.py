"""S-AC-EVAL, ветка «допуск пройден» на синтетических рядах (гейты E.G1, E.G2; AC-M11, AC-M12, № 30, № 178), тестировщик: `write` пишет ключ `S.AC.eval` ПЕРВЫМ, затем 10 таблиц; N Холма и N_wide — из ключа `S.AC.registered` (881 / 3467; не максимум по ключам 900,
не число строк, не 13); перезапись отказана; честный `check` пуст и ничего не меняет; подмена таблицы / p Холма / вердикта при согласованном sha ловится независимым пересчётом; Холм независимый = `a_eval_stat.holm_n`; `known_answer_2x2` (E.G2) чист.
`load_inputs` подменён синтетическим входом (реальная RV, боевой CHECKPOINT и `AC/` не читаются и не пишутся); всё в tmp."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import s18_ac_eval_helpers as H
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import ac_eval as E
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_chk as K
from models_v2.s18 import ac_eval_chk2 as K2
from models_v2.s18 import ac_eval_tab as T


def fake_inputs(c):
    r = np.random.default_rng(11)
    d = H.dates()
    tp = pd.DatetimeIndex(list(d[:-1]) + [pd.Timestamp(C.LAST)])
    tp = tp.sort_values()
    rv = np.exp(r.normal(0, 0.3, H.N))
    mult = dict(zip(("S-AC", "S-ACT", "S-ACP", "S-ACO", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3"), (0.97, 1.0, 1.01, 0.995, 1.0, 1.005, 1.02, 1.0, 1.03, 1.01, 1.02)))
    F = {k: rv * np.exp(-r.normal(0, 0.2 + 0.0045 * j, H.N)) for j, k in enumerate(mult)}                   # ступенчатая точность: p семейства умеренные, Холм не насыщается
    F["X1_R(S-AC)"], F["X1_R(S-RCK)"] = F["S-AC"] * 1.001, F["S-RCK"] * 1.001
    F[C.LVL] = C.lvl_series(d, F["S-AC"], F["S-ACT"])
    act = np.asarray(d >= pd.Timestamp(C.ACTIVE_FROM))
    frames = {}
    for k in ("S-AC", "S-ACT", "S-ACP", "S-ACO", "S-RCK", "S-RCD"):
        frames[k] = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=F[k], pi=0.5 + 0.01 * (k == "S-AC"), tie=r.random(H.N) < 0.2, active=act, lam=np.where(act, 0.01, 0.0), lam_other=np.where(act, 0.01, 0.0)))
    reg = json.loads(Path(c).read_text(encoding="utf-8"))[C.REG]
    return dict(x=None, rv=rv, tp=tp, d=pd.DatetimeIndex(d), F=F, frames=frames, feat=pd.DataFrame(dict(trunc22=r.random(H.N) < 0.02)), N=reg["n"], N_wide=reg["n_wide"], n_base=reg["n_base"], n_wide_base=reg["n_wide_base"])


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    tp = tmp_path_factory.mktemp("pilot")
    c, rep = H.checkpoint(tp, "ok")
    inp = fake_inputs(c)
    orig, E.load_inputs = E.load_inputs, (lambda *a, **k: inp)
    seen = []
    put = E._put
    E._put = lambda ck, cp: seen.append(sorted(p.name for p in rep.glob("S_AC_*.csv") if p.name in E.OUTS)) or put(ck, cp)
    try:
        t = E.write(rep, c)
        yield dict(c=c, rep=rep, inp=inp, t=t, seen=seen, tp=tp)
    finally:
        E.load_inputs, E._put = orig, put


def test_key_written_first_then_ten_tables_with_n_from_own_key(pilot):                       # № 30: на момент записи ключа таблиц с p ещё нет
    assert pilot["seen"] == [[]]
    k = json.loads(Path(pilot["c"]).read_text(encoding="utf-8"))[C.KEY]
    assert sorted(p.name for p in pilot["rep"].glob("S_AC_*.csv") if p.name in E.OUTS) == sorted(E.OUTS) and len(E.OUTS) == 10
    assert (k["n_holm"], k["n_holm_wide"], k["m_family"], k["branch"], k["n"]) == (881, 3467, 13, "ok", 2198) and set(k["outputs"]) == set(E.OUTS)
    assert k["outputs"] == {n: E._sha_text((pilot["rep"] / n).read_text(encoding="utf-8")) for n in E.OUTS}
    assert k["answer"] in ("да", "численно да, не подтверждено", "нет") and k["decision"].startswith("AC-DEC-") and set(k["two_by_two"]) == {"(i)", "(ii)", "(iii-о)", "(iii-н)", "I"}


def test_holm_uses_n_of_own_registration_and_independent_holm_equals_a_eval_stat(pilot):    # AC-M11 / № 178 / № 103
    st = pilot["t"]["stats"]
    m = st[st["kind"] == "main"]
    assert len(m) == 13 and set(m["n_holm"]) == {881} and set(m["n_holm_wide"]) == {3467} and set(m["m_family"]) == {13}
    p = m["p_dm"].to_numpy()
    assert np.allclose(m["p_holm_N"], K2.holm_indep(p, 881), rtol=1e-12, atol=0) and np.allclose(K2.holm_indep(p, 881), S.holm_n(p, 881)) and np.allclose(m["p_holm_N"], S.holm_n(p, 881))
    assert (m["p_holm_N"] < 1).any() and not np.allclose(m["p_holm_N"], S.holm_n(p, 900), rtol=1e-9, atol=0) and not np.allclose(m["p_holm_N"], S.holm_n(p, 13), rtol=1e-9, atol=0)      # N = максимум по ключам (900) / число строк / m дали бы другие p


def test_overwrite_refused(pilot):
    before = H.sha(pilot["c"])
    with pytest.raises(SystemExit, match="перезапись отказана"):
        E.write(pilot["rep"], pilot["c"])
    assert H.sha(pilot["c"]) == before


@pytest.fixture()
def patched(pilot):
    orig, E.load_inputs = E.load_inputs, (lambda *a, **k: pilot["inp"])
    yield
    E.load_inputs = orig


def test_honest_check_is_clean_and_reads_only(pilot, patched):
    files = [pilot["c"], *[pilot["rep"] / n for n in E.OUTS]]
    before = [H.sha(p) for p in files]
    assert E.check(pilot["rep"], pilot["c"]) == [] and [H.sha(p) for p in files] == before


def test_check_catches_substituted_p_holm_with_consistent_sha(pilot, patched):              # № 182 б: таблица и sha в ключе согласованно подменены — независимый пересчёт видит
    rep, c = pilot["rep"], pilot["c"]
    p = rep / "S_AC_STATS.csv"
    t0, k0 = p.read_text(encoding="utf-8"), Path(c).read_text(encoding="utf-8")
    try:
        st = pilot["t"]["stats"].copy()
        i = st.index[st["kind"] == "main"][0]
        st.loc[i, "p_holm_N"] = 0.0001                                                        # p Холма подменён; текст таблицы — тем же форматом, что у писателя
        new = E.head(pilot["inp"]["tp"]) + st.to_csv(index=False, lineterminator="\n", float_format="%.12g")
        assert new != t0
        p.write_text(new, encoding="utf-8")
        k = json.loads(k0)
        k[C.KEY]["outputs"]["S_AC_STATS.csv"] = E._sha_text(new)
        H.dump(c, k)
        assert E.check(rep, c) != []
    finally:
        p.write_text(t0, encoding="utf-8")
        Path(c).write_text(k0, encoding="utf-8")
    assert E.check(rep, c) == []


def test_check_catches_n_of_key_not_equal_to_registration(pilot, patched):
    c = pilot["c"]
    k0 = Path(c).read_text(encoding="utf-8")
    try:
        k = json.loads(k0)
        k[C.KEY]["n_holm"] = 13
        H.dump(c, k)
        assert E.check(pilot["rep"], c) != []
    finally:
        Path(c).write_text(k0, encoding="utf-8")


def test_decision_answer_yes_only_at_code_1_in_written_table(pilot):
    d = pilot["t"]["dec"].set_index("id")
    code = str(d.loc["AC-DEC", "value"])
    assert (d.loc["ответ Ж-271", "value"] == "да") == (code == "AC-DEC-1") and "Следующий шаг: " in d.loc["AC-DEC", "text"] and "не заменяется без решения владельца" in d.loc["AC-DEC", "text"]
    assert (d.loc["фраза Ж-272", "value"] == "есть") == bool(d.loc["фраза Ж-272", "passed"])


def test_known_answer_2x2_gate_e_g2_is_clean():                                             # E.G2: известный ответ + мутанты AC-M22 / AC-M31 пойманы самой проверкой
    assert K2.known_answer_2x2() == []


def test_mutation_n_from_max_over_keys_in_loader_is_caught(tmp_path):                       # № 178: load_inputs берёт N максимумом по `S.*.registered`
    c, rep = H.checkpoint(tmp_path, "ok")
    assert C.registered_n(c)[:2] == (881, 3467)
    m = H.mutant(C, tmp_path / "m", ("    own = _cp(ckpt).get(REG)\n    ks = (\"n\", \"n_wide\", \"n_base\", \"n_wide_base\")\n    if not (isinstance(own, dict) and all(isinstance(own.get(k), int) for k in ks)):\n        raise SystemExit(\"нет S.AC.registered с N — оценка отказана\")\n    return tuple(own[k] for k in ks)",
                                    "    cp = _cp(ckpt)\n    ks = (\"n\", \"n_wide\", \"n_base\", \"n_wide_base\")\n    return tuple(max(v[k] for n, v in cp.items() if n.endswith(\".registered\") and isinstance(v, dict) and k in v) for k in ks)"))
    assert m.registered_n(c)[:2] == (900, 3500) != C.registered_n(c)[:2]
