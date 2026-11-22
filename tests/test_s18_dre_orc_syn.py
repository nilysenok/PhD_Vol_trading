"""Тестировщик OR (Ж-306): известный ответ на синтетике + мутанты (копии в scratchpad/ort). Выходов и data/* не трогает."""
import pytest

from models_v2.s18 import dre_orc as M
from models_v2.s18 import dre_orc_md as MDH
from tests import s18_dre_orc_helpers as H
from tests import s18_dre_orc_real_helpers as R

STAGES = (("bounds", H.syn_bounds), ("refusals", H.syn_refusals), ("thresholds", H.syn_thresholds), ("zapas", H.syn_zapas), ("table", H.syn_table))


def first_failure(Mod, md=None):
    """Имя первого сработавшего этапа проверки или None (мутант не пойман)."""
    for name, f in STAGES:
        try:
            f(Mod)
        except (AssertionError, SystemExit):
            return name
    try:
        res = Mod.compute()
        R.real_checks(res)
        tx = Mod.texts(res)
        R.sign_checks(res, tx)
        numbers_in_report(res, tx, md or MDH)
    except (AssertionError, SystemExit):
        return "real"
    return None


def numbers_in_report(res, tx, md):
    rep = tx["OR_REPORT.md"]
    for o in res["table"].itertuples():
        assert md.n(o.q) in rep and md.n(o.A_K2, 4) in rep and md.n(o.dist_q_3) in rep, "число таблицы не в отчёте: " + o.series
    z = res["zapas"]
    for o in z[z.part == "need"].itertuples():
        assert md.n(o.share_need, 4) in rep


def test_chestnyj_kod_prohodit_vse_etapy():
    for name, f in STAGES:
        f(M)
    assert first_failure(M) is None


MUTANTS = [
    ("max_vmesto_min", "dre_orc.py", "lc=np.minimum(l0, le)", "lc=np.maximum(l0, le)", ("bounds",)),
    ("clip_po_F", "dre_orc.py", "fs = np.clip(rv, np.minimum(F0, Fe), np.maximum(F0, Fe))", "fs = np.clip(F0, np.minimum(F0, Fe), np.maximum(F0, Fe))", ("bounds",)),
    # clip(F0 в [rv; Fe]) = медиана трёх, равен честному clip(rv в [F0; Fe]) — эквивалентный мутант, в список не берём
    ("porog_po_menshemu_Q", "dre_orc.py", "max(float(ls[b].mean()) for b in B.BENCH)", "min(float(ls[b].mean()) for b in B.BENCH)", ("thresholds",)),
    ("dolya_obratnaya", "dre_orc.py", "(q_rg - thr[k]) / total if total > 0 else np.inf", "(thr[k] - q_rg) / total if total > 0 else np.inf", ("zapas",)),
    ("top22_naimenshie", "dre_orc.py", 'np.argsort(-z, kind="stable")[:TOPK]', 'np.argsort(z, kind="stable")[:TOPK]', ("zapas",)),
    ("podpis_ubrana_v_tablice", "dre_orc.py", 'o["note"] = SIGN if nm in (ORC, ORI) else ""', 'o["note"] = ""', ("table",)),
    ("gody_po_d_vmesto_tplus", "dre_orc.py", "zt, top, z = _zapas(lrg, lx, tp, nm, thr)", "zt, top, z = _zapas(lrg, lx, d, nm, thr)", ("real",)),
]


@pytest.mark.parametrize("name,src,old,new,stages", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_lovitsya(name, src, old, new, stages):
    Mod = H.load_mut(name, src, old, new)
    got = first_failure(Mod)
    assert got is not None, "мутант %s не пойман" % name
    assert got in stages, "мутант %s пойман не тем этапом: %s (ждали %s)" % (name, got, stages)


def test_mutant_podmena_chisla_v_otchete(monkeypatch):
    bad = H.load_mut("chislo_v_otchete", "dre_orc_md.py", "n(o.q), n(o.A_K2, 4)", "n(o.q + 1e-3), n(o.A_K2, 4)")
    monkeypatch.setattr(M, "MD", bad)
    res = M.compute()
    with pytest.raises(AssertionError):
        numbers_in_report(res, M.texts(res), MDH)


def test_mutant_podpis_ubrana_v_otchete(monkeypatch):
    bad = H.load_mut("podpis_md", "dre_orc_md.py", 'SIGN = "расчёт задним числом (по фактической RV), не правило"', 'SIGN = ""')
    monkeypatch.setattr(M, "MD", bad)
    res = M.compute()
    with pytest.raises(AssertionError):
        R.sign_checks(res, M.texts(res))
    # и боевая проверка файлов на диске видит расхождение с отчётом
    assert M.check(), "check не видит отчёт без подписи"


def test_mutant_podpis_ubrana_check_vidit_na_diske():
    Mod = H.load_mut("podpis_check", "dre_orc.py", 'o["note"] = SIGN if nm in (ORC, ORI) else ""', 'o["note"] = ""')
    assert Mod.check(), "check не видит таблицу без подписи (файлы на диске подписаны)"


def test_otkaz_pri_plokhom_vhode_i_net_tihoi_podstanovki():
    H.syn_refusals(M)
