"""W15-LB, тестировщик: `wlb_pre` (проверки до фиксации и их сила), `wlb_data` (кадр над W9: sha, даты, F > 0, маска = маске W9, rv W9 не читается), CLI всех модулей (`__main__`, rc 2; № 187).
Мутанты — копии в tmp_path; проверки `--pre` на мутантах прохода обязаны краснеть. Seeds 85600…85699 (через `s18_wlb_helpers`); реальная RV не читается."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_wlb_helpers as H
from models_v2.s18 import wlb_data as LD0
from models_v2.s18 import wlb_pre as P0

guard = H.guard
MODS = ("wlb_data", "wlb_walk", "wlb_syn", "wlb_pre", "wlb_chk")
_OOS = "        XT, XV = M.std(Z[Tk], Z[Vk])\n"
_STD = ("XT, XR = M.std(Z[T], Z[Rr])", "_A = Z[np.isfinite(Z[:, 0])]\n    XT, XR = M.std(_A, Z[T])[1], M.std(_A, Z[Rr])[1]")
_GUARD = ('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:")
_SYN = 'return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), nan)'


def _pre_with(tmp_path, pairs, tag="w"):
    P = H.mutant(tmp_path, "wlb_pre", [])
    P.WW = H.mutant(tmp_path, "wlb_walk", pairs, tag)
    P._C.clear()
    return P


def test_pre_checks_honest_on_real_path():
    """Все проверки `--pre` на рабочем пути (синтетика над W9, rv = NaN): пусты."""
    out = P0.run_pre()
    assert set(out) == {"inputs", "known", "nest", "oos", "pit", "reg", "scan"} and all(not v for v in out.values()), {k: v for k, v in out.items() if v}


@pytest.mark.parametrize("name,check,pairs", [
    ("standartizaciya_po_vsej_vyborke", "k_pit", [_STD]),
    ("storozh_pula_snyat", "k_pit", [_GUARD]),
    ("zakryto_plus1_bez_storozha", "k_pit", [(_GUARD[0], "if False:"), ('pool = pool or (lambda a: RL.pool_of("CK", None, x, a))', 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')]),
    ("blok_V_v_obuchenii_centra_99", "k_oos", [(_OOS, "        Tk = np.concatenate([Tk, Vk])\n" + _OOS)]),
    ("LB1_drugoj_centr", "k_nest", [("bh = QM.fit_ln(XT, e[T], LAM)", 'bh = QM.fit_ln(XT, e[T], LAM * (2.0 if v["mult"] == "cond" else 1.0))')]),
    ("J_ne_nulevoj_naklon", "k_nest", [("cj[okR] = XRJ @ g", "cj[okR] = XRJ @ g * 0.999")]),
    ("pustoj_pul_aktiven", "k_nest", [("active=len(P) >= RW.MIN_POOL", "active=True")]),
    ("rv_kadra_ne_NaN", "k_inputs", [(_SYN, "return KS.with_rv(D, nan)")]),
], ids=lambda x: x if isinstance(x, str) and not x.startswith("k_") else None)
def test_pre_power(tmp_path, name, check, pairs):
    """`--pre` обязан краснеть на мутанте прохода: утечка z, снятый сторож, блок в центре, расхождение LB1 с LB0, rv кадра."""
    P = _pre_with(tmp_path, pairs)
    try:
        red = getattr(P, check)()
    except SystemExit:                       # мутант, ломающий проверку отказом, тоже «красный»
        red = ["отказ"]
    assert red, "wlb_pre.%s не заметил мутанта «%s»" % (check, name)


def test_pre_blind_spots(tmp_path):
    """Фиксируем: маска, подмененная в `walk` (не в данных), `k_inputs` не видит — её проверяет walk-тест TW-m19 и тест данных ниже (не слепое место набора)."""
    P = _pre_with(tmp_path, [('mask, Z = D["mask_lb"], D["Z"]["main"][:, ZCOL]', 'mask, Z = np.zeros_like(D["mask_lb"]), D["Z"]["main"][:, ZCOL]')], "mk")
    assert P.k_inputs() == [], "k_inputs внезапно видит маску прохода — обновить тест"


def test_pre_known_power(tmp_path):
    """Известный ответ exp(a)·J = mean(Y/W9 | z) на игрушке: мутант «логнормальная» J (exp mean r) обязан краснеть."""
    assert P0.k_known() == [], "честный известный ответ отказан"
    P = H.mutant(tmp_path, "wlb_pre", [("lnJ = X @ QM.fit_point(X, np.exp(r), lam0)", "lnJ = X @ QM.fit_ln(X, r, lam0)")])
    assert P.k_known(), "k_known не заметил J = exp(mean r) вместо mean e^{r}"
    # штраф в центре игрушки — эквивалентный мутант: J подгоняется по остаткам и компенсирует любой центр (exp(a)·J = mean(Y/W9) остаётся); не фиксируется


def test_pre_reg_and_roles_power(tmp_path):
    p = H.mutant(tmp_path, "wlb_pre", [('"W15-LB0": "abl"', '"W15-LB0": "ctrl"')])
    assert p.k_reg() != [], "k_reg не заметил, что ROLES ≠ REG.json (LB0 должен быть abl)"
    assert P0.k_reg() == [], "честный REG.json отказан"
    r = json.loads((H.LBD / "REG.json").read_text(encoding="utf-8"))
    assert {x["id"]: (x.get("role", "main"), x.get("kind")) for x in r["rows"]}["W15-LB0"] == ("abl", "retrain"), "REG.json: LB0 — abl, kind retrain"


# ---------------------------------------------------------------- wlb_data
def test_data_frame_honest():
    D = H.frame()
    assert D["mask_lb"].tobytes() == np.asarray(D["masks"]["main"], bool).tobytes() and int(D["mask_lb"].sum()) == 1, "маска LB ≠ маске W9 (1 строка)"
    w = pd.read_parquet(LD0.W9_PATH, columns=["d", "t_plus", "F"])
    assert np.array_equal(D["F0"], w["F"].to_numpy(float)) and (D["F0"] > 0).all() and len(D["F0"]) == 2198, "F0 ≠ W9-U1n"
    assert D["F0"] is not D["FR"] and np.isfinite(D["FR"]).all(), "справочный FR (S-RCK) не отделён от F0"


def _record_reads(mp, W):
    seen = []
    orig = pd.read_parquet

    def rec(path, *a, **k):
        seen.append((str(path), k.get("columns")))
        return orig(path, *a, **k)
    mp.setattr(W.pd, "read_parquet", rec)
    return seen


def a_no_rv_read(W, mp, tmp):
    seen = _record_reads(mp, W)
    W.load_w9(H.frame())
    w9 = [c for p, c in seen if p.endswith("W9-U1n.parquet")]
    assert w9 and all(c is not None and "rv" not in c for c in w9), "колонка rv W9-U1n читается: %s" % w9


def a_refuse_sha(W, mp, tmp):
    mp.setattr(W, "W9_SHA", "0" * 64)
    H.expect_refuse(lambda: W.load_w9(H.frame()), "чужой sha W9-U1n")


def _fake(mp, W, fn):
    orig = pd.read_parquet
    mp.setattr(W.pd, "read_parquet", lambda path, *a, **k: fn(orig(path, *a, **k)))


def a_refuse_dates(W, mp, tmp):
    def tamper(w):
        w = w.copy()
        w.loc[5, "t_plus"] = w.loc[5, "t_plus"] + pd.Timedelta(days=1)
        return w
    _fake(mp, W, tamper)
    H.expect_refuse(lambda: W.load_w9(H.frame(), check=False), "t_plus ≠ rck")


def a_refuse_f(W, mp, tmp):
    for bad in (-1.0, 0.0, np.nan):
        def tamper(w, bad=bad):
            w = w.copy()
            w.loc[7, "F"] = bad
            return w
        with mp.context() as m2:
            _fake(m2, W, tamper)
            H.expect_refuse(lambda: W.load_w9(H.frame(), check=False), "F = %r" % bad)


DATA = [a_no_rv_read, a_refuse_sha, a_refuse_dates, a_refuse_f]
DATA_MUT = {
    "TD-m01_chitaetsya_rv_W9": ([('columns=["d", "t_plus", "F"]', 'columns=["d", "t_plus", "F", "rv"]')], a_no_rv_read),
    "TD-m02_sha_W9_ne_proveryaetsya": ([("if check and WFD.sha_file(W9_PATH) != W9_SHA:", "if False:")], a_refuse_sha),
    "TD-m03_daty_ne_sverya_s_rck": ([("return len(f) == len(D[\"d\"]) and", "return True or len(f) == len(D[\"d\"]) and")], a_refuse_dates),
    "TD-m04_F_nepolozhitelnoe_dopushcheno": ([("if not (np.isfinite(F).all() and (F > 0).all()):", "if not np.isfinite(F).all():")], a_refuse_f),
}   # «только F > 0» без isfinite — эквивалентный мутант (NaN > 0 ложно)


@pytest.mark.parametrize("c", DATA, ids=lambda f: f.__name__)
def test_honest_data(monkeypatch, tmp_path, c):
    c(LD0, monkeypatch, tmp_path)


@pytest.mark.parametrize("k", list(DATA_MUT), ids=list(DATA_MUT))
def test_data_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = DATA_MUT[k]
    W = H.mutant(tmp_path, "wlb_data", pairs)
    with pytest.raises(H.CAUGHT + (KeyError, ValueError)):
        check(W, monkeypatch, tmp_path)


def test_data_mask_mutant_caught(tmp_path):
    W = H.mutant(tmp_path, "wlb_data", [('mask_lb=D["masks"]["main"].copy()', 'mask_lb=np.zeros(len(D["d"]), bool)')])
    D = W.load()
    assert int(D["mask_lb"].sum()) == 0, "мутант не сработал"
    assert int(H.frame()["mask_lb"].sum()) == 1 and D["mask_lb"].tobytes() != np.asarray(D["masks"]["main"], bool).tobytes(), "маска LB обязана совпадать с маской W9"


# ---------------------------------------------------------------- CLI (№ 187)
def _run_cli(path):
    env = dict(os.environ, PYTHONPATH=str(H.ROOT), OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, "-W", "ignore", str(path)], cwd=str(H.ROOT), env=env, capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("mod", ("wlb_data", "wlb_syn", "wlb_pre"))
def test_cli_refuses_without_args(mod):
    assert _run_cli(H.S18 / (mod + ".py")).returncode == 2, "%s: запуск без CLI вернул не 2" % mod


@pytest.mark.parametrize("mod", ("wlb_walk", "wlb_chk"))
def test_cli_no_args_rc2(mod):
    assert _run_cli(H.S18 / (mod + ".py")).returncode == 2, "%s: запуск без аргументов вернул не 2" % mod


@pytest.mark.parametrize("mod", MODS)
def test_every_module_has_one_main_guard(mod):
    assert (H.S18 / (mod + ".py")).read_text(encoding="utf-8").count('__name__ == "__main__"') == 1, "%s: нет ровно одной точки входа" % mod


@pytest.mark.parametrize("mod,guard_text", [("wlb_data", 'if __name__ == "__main__":'), ("wlb_syn", 'if __name__ == "__main__":'), ("wlb_pre", 'if __name__ == "__main__":')])
def test_cli_mutant_without_main_guard_is_caught(tmp_path, mod, guard_text):
    """Мутант: блок `if __name__ == "__main__"` снят — запуск rc 0 молча (№ 187) — проверка rc 2 это ловит."""
    src = (H.S18 / (mod + ".py")).read_text(encoding="utf-8")
    assert guard_text in src
    f = tmp_path / (mod + "_nomain.py")
    f.write_text(src.split(guard_text)[0], encoding="utf-8")
    assert _run_cli(f).returncode != 2, "мутант без точки входа дал rc 2 — проверка слепа"


def test_no_real_rv_columns_in_data_module():
    src = (H.S18 / "wlb_data.py").read_text(encoding="utf-8")
    assert 'columns=["d", "t_plus", "F"]' in src and '"rv"' not in src.replace('rv W9', ""), "wlb_data читает rv"
