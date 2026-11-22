"""RG, T1: мутанты K1 `drg_rule` (CARD разд. 7) — копии модуля в scratchpad `rgt1/`; каждый обязан падать на проверке, честный модуль — проходить."""
from __future__ import annotations

import pytest
import s18_drg_checks as C
import s18_drg_helpers as H

from models_v2.s18 import drg_rule as R

CONST = "MINH, QP, SHIFT, N_D = 60, 2 / 3, 252, 2198"
QL = "np.quantile(rv[: kk[i]], QP)"


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


def labels_chk(M):
    C.check_known(M)
    C.check_oracle(M)


def _c(a, b):
    return [(CONST, CONST.replace(a, b))]


LABEL = {
    "ge_vmesto_gt": [("rv_d[i] > q[i]", "rv_d[i] >= q[i]")],
    "istoriya_s_dnyom_d": [(QL, "np.quantile(rv[: kk[i] + 1], QP)")],
    "po_vsej_vyborke": [(QL, "np.quantile(rv, QP)")],
    "minh_59": _c("60,", "59,"),
    "minh_61": _c("60,", "61,"),
    "kvantil_1_2": _c("2 / 3", "1 / 2"),
    "kvantil_1_3": _c("2 / 3", "1 / 3"),
    "metod_higher": [(QL, 'np.quantile(rv[: kk[i]], QP, method="higher")')],
    "metod_nearest": [(QL, 'np.quantile(rv[: kk[i]], QP, method="nearest")')],
    "metod_lower": [(QL, 'np.quantile(rv[: kk[i]], QP, method="lower")')],
    "rv_d_svoej_pary": [("rv_d = np.where(has & np.isfinite(rv[kc]), rv[kc], np.nan)", "rv_d = np.where(np.isfinite(rv), rv, np.nan)")],
    "data_bez_pary_zapolnena": [("has = (kk < idx) & (tp[kc] == d)", "has = kk < idx")],
    "propusk_kak_verh": [("lab[i] = NORV", "lab[i] = TOP")],
    "istoriya_do_t_plus_ne_strogo": [("kk, idx = np.searchsorted(tp, d, side=\"left\"), np.arange(n)", "kk, idx = np.searchsorted(tp, d, side=\"right\"), np.arange(n)")],
}


@pytest.mark.parametrize("name", sorted(LABEL))
def test_label_mutant_caught(name):
    M = H.mutant("drg_rule", LABEL[name], name)
    with pytest.raises(H.CAUGHT):
        labels_chk(M)


def test_honest_passes_all_checks():
    labels_chk(R)
    C.check_build(R)
    C.check_shift(R)


SWITCH = "return np.where(top, a, b),"
BUILD = {
    # пересчёт W9·e^{ln A}: log(a / b) без округления даёт побитно то же (exp(log) точен на таких данных) — мутанты с lnA из ряда (разность логарифмов; 12 знаков, как в CSV)
    "pereschet_w9_exp_lnA_raznost_log": [(SWITCH, "return np.where(top, b * np.exp(np.log(a) - np.log(b)), b),")],
    "pereschet_w9_exp_lnA_12_znakov": [(SWITCH, "return np.where(top, b * np.exp(np.round(np.log(a / b), 12)), b),")],
    "smeshivanie": [(SWITCH, "return np.where(top, (a + b) / 2, b),")],
    "drr_v_rg_e": [('fe, se = switch(L["top"], F["DRe"], F["W9"], "DRe")', 'fe, se = switch(L["top"], F["DRr"], F["W9"], "DRe")')],
    "dre_v_rg_r": [('fr, sr = switch(L["top"], F["DRr"], F["W9"], "DRr")', 'fr, sr = switch(L["top"], F["DRe"], F["W9"], "DRr")')],
    "drr_v_rg_s": [('fs, ss = switch(top_s, F["DRe"], F["W9"], "DRe")', 'fs, ss = switch(top_s, F["DRr"], F["W9"], "DRe")')],
    "kolonka_d_ne_rck": [('"d": d,', '"d": tp,')],
    "kolonka_t_plus_ne_rck": [('"t_plus": tp,', '"t_plus": d,')],
    "kolonka_rv_ne_rck": [('"rv": rv,', '"rv": rv * 1.0000001,')],
    "pervye_252_dre": [('top_s, isrc = shift(L["top"])', 'top_s, isrc = shift(L["top"]); top_s[:SHIFT] = True')],
    "pervye_252_metka_chuzhaya": [('top_s, isrc = shift(L["top"])', 'top_s, isrc = shift(L["top"]); top_s[:SHIFT] = L["top"][300]')],
}


@pytest.mark.parametrize("name", sorted(BUILD))
def test_series_mutant_caught(name):
    M = H.mutant("drg_rule", BUILD[name], name)
    with pytest.raises(H.CAUGHT):
        C.check_build(M)


SH = "out[k:], src[k:] = top[: n - k], np.arange(n - k)"
SHIFT = {
    "np_roll": [(SH, "out, src = np.roll(top, k), np.roll(np.arange(n), k)")],
    "k_251": _c("252,", "251,"),
    "k_253": _c("252,", "253,"),
    "sdvig_vperyod": [(SH, "out[: n - k], src[: n - k] = top[k:], np.arange(k, n)")],
    "perenos_budushchego_v_nachalo": [(SH, "out[k:], src[k:] = top[: n - k], np.arange(n - k); out[:k] = top[n - k:] if n > k else out[:k]")],
}


@pytest.mark.parametrize("name", sorted(SHIFT))
def test_shift_mutant_caught(name):
    M = H.mutant("drg_rule", SHIFT[name], name)
    with pytest.raises(H.CAUGHT):
        C.check_shift(M)


@pytest.mark.parametrize("name", ["istoriya_s_dnyom_d", "po_vsej_vyborke", "kvantil_1_2", "kvantil_1_3", "metod_higher", "rv_d_svoej_pary", "minh_61"])
def test_label_mutant_differs_from_feature_f_on_real_dates(name):
    """Сверка с признаком f Ж-304 на 2198 реальных датах ловит те же мутанты (проверка метки реальными данными, не только синтетикой)."""
    from models_v2.s18 import dre_dx_feat as FE
    D = R.load()
    import numpy as np
    f = FE.features(dict(d=D["d"], tp=D["tp"], rv=D["rv"], F0=D["W9"], Fe=D["DRe"], Fr=D["DRr"], x=np.ones(len(D["d"]))))["lab"]["f"]
    assert C.vs_f(R, D, f)
    assert not C.vs_f(H.mutant("drg_rule", LABEL[name], name + "_real"), D, f)
