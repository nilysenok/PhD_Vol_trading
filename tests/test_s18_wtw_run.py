"""W15-TW, тестировщик: `wtw_walk` — склад DR (sha, meta, выравнивание, маска), запись рядов `run` (реестр до чтения, отказы до записи № 174, повтор), `check` только чтение (№ 123),
`main` / CLI (№ 187), сверка длинного окна с сохранённым DRr, синтетические миры `g_eff` / `eff` / `oracle`. Мутанты — копии в tmp_path.
Пути выходов — tmp_path; `load`, `WFD.RCK`, реестр заменены стендами (реальная RV не читается и не считается). Seeds 85902 (мир), 85900 (склад). Допуск 95900…95999 не вызывается."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest

import s18_wtw_helpers as H
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wtw_walk as BW

guard = H.guard
CAUGHT = H.CAUGHT
ARR = ("dates", "rv", "K", "D", "E", "se", "u", "dr", "er")


def Dw():
    return H.world(BW)


def Dse():
    k = "e"
    if k not in H._W:
        H._W[k] = KS.with_rv(Dw(), BW.eff(Dw(), 85902, "shift"))
    return H._W[k]


def _save(path, arrs, meta):
    np.savez(path, meta=np.array(json.dumps(meta)), **arrs)
    return path


def real_store():
    z = np.load(BW.STORE_PATH, allow_pickle=False)
    return {k: z[k] for k in ARR}, json.loads(str(z["meta"]))


def a_store(W, mp, tmp):
    arrs, meta = real_store()
    h = hashlib.sha256()
    for k in ARR:
        h.update(np.ascontiguousarray(arrs[k]).tobytes())
    assert h.hexdigest().startswith("7da7cd8273062a0814a9") and W.store_sha(arrs) == h.hexdigest(), "sha массивов склада ≠ зафиксированному / порядку ARR"
    st = W.load_store(W.STORE_PATH)
    assert st["meta"]["v"] == "wdr-1" and len(st["dates"]) == len(arrs["dates"]) == 3124, "честный склад не читается"
    assert W.load_store(_save(tmp / "copy.npz", arrs, meta))["path"].endswith("copy.npz"), "побитная копия склада отказана"
    H.expect_refuse(lambda: W.load_store(tmp / "нет.npz"), "нет файла склада")
    for k in ARR[1:]:
        bad = {a: v.copy() for a, v in arrs.items()}
        bad[k] = bad[k].astype(float) if bad[k].dtype.kind in "if" else bad[k]
        bad[k].flat[7] = bad[k].flat[7] + 1
        H.expect_refuse(lambda: W.load_store(_save(tmp / ("t_%s.npz" % k), bad, meta)), "склад с подменой массива %s: sha не сверен" % k)
    for nm, m2 in (("sha в meta", dict(meta, store_sha256="0" * 64)), ("meta.v", dict(meta, v="wdr-2")), ("meta.tag", dict(meta, tag=1)), ("meta.R", dict(meta, R=10))):
        H.expect_refuse(lambda: W.load_store(_save(tmp / "m.npz", arrs, m2)), "склад с подменой %s" % nm)
    bad = {a: v.copy() for a, v in arrs.items()}
    bad["dr"][5] += 1.0
    H.expect_refuse(lambda: W.frame(dict(bad, dates=pd.DatetimeIndex(bad["dates"])), check=True), "frame: подмена склада без сверки sha массивов")


def a_frame(W, mp, tmp):
    st = H.syn_store()
    D = W.frame(st, check=False)
    rck = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "F"])
    w9 = pd.read_parquet(BW.W9_PATH, columns=["F"])
    anynan = ~(np.isfinite(st["u"]) & np.isfinite(st["dr"]) & np.isfinite(st["er"]))
    assert D["mask"].tolist() == anynan.tolist() and D["mask"][2000] and D["mask"][1500] and np.isfinite(st["dr"][2000]), "маска DR общая: любой из u, dr, er не конечен"
    assert D["Z"]["dr"][:, 0].tobytes() == st["dr"].tobytes() and D["F0"].tobytes() == w9["F"].to_numpy().tobytes() and D["FR"].tobytes() == rck["F"].to_numpy().tobytes(), "кадр: x / W9 / S-RCK"
    assert D["d"].tobytes() == rck["d"].to_numpy("datetime64[ns]").tobytes() and D["tp"].tobytes() == rck["t_plus"].to_numpy("datetime64[ns]").tobytes(), "кадр: d / t⁺ (rck)"
    rev = {k: (v[::-1] if k != "dates" else pd.DatetimeIndex(v[::-1])) for k, v in st.items()}
    D2 = W.frame(rev, check=False)
    assert D2["Z"]["dr"].tobytes() == D["Z"]["dr"].tobytes() and D2["mask"].tolist() == D["mask"].tolist(), "выравнивание склада по датам (не по позиции)"
    drop = {k: (v[1:] if k != "dates" else pd.DatetimeIndex(v[1:])) for k, v in st.items()}
    H.expect_refuse(lambda: W.frame(drop, check=False), "склад без одной сессии d")


def _env(W, mp, tmp, require="ok", rv_shift=0.0):
    Ds, calls = Dse(), []
    out = tmp / "out"
    mp.setattr(W, "OUT", out)
    mp.setattr(W, "load", lambda: calls.append("load") or Ds)

    def req(team, ident):
        if require != "ok":
            raise SystemExit("не зарегистрирован: %s" % ident)
        calls.append(("req", team, ident))
    mp.setattr(W.REG, "require", req)
    ref = tmp / "rck.parquet"
    pd.DataFrame({"d": Ds["d"], "t_plus": Ds["tp"], "rv": Ds["x"]["rv"].to_numpy() * (1 + rv_shift)}).to_parquet(ref)
    mp.setattr(W, "WFD", types.SimpleNamespace(RCK=ref, N_D=len(Ds["d"]), sha_file=WFD.sha_file))
    mp.setattr(W, "long_eq_drr", lambda D, pl: (len(D["d"]), len(D["d"]), True))
    return Ds, calls, out


def refuses(fn, pat):
    """Отказ SystemExit с текстом по шаблону; иначе AssertionError (внутренний `pytest.raises` дал бы Failed — не пойман мутант-тестом)."""
    try:
        fn()
    except SystemExit as e:
        assert re.search(pat, str(e)), "отказ с другим текстом: %s (ждали %r)" % (e, pat)
        return
    raise AssertionError("не отказано (ждали %r)" % pat)


def a_run_registry(W, mp, tmp):
    Ds, calls, out = _env(W, mp, tmp, require="refuse")
    refuses(lambda: W.run("tw1"), "не зарегистрирован")
    assert "load" not in calls and not out.exists(), "данные прочитаны или каталог создан до реестра"
    refuses(lambda: W.run("tw2"), "")
    assert "load" not in calls, "неизвестный вариант: данные прочитаны"


def a_run_repeat(W, mp, tmp):
    Ds, calls, out = _env(W, mp, tmp)
    out.mkdir()
    (out / "W15-TW1.parquet").write_bytes(b"x")
    refuses(lambda: W.run("tw1"), "повторная")
    assert "load" not in calls and (out / "W15-TW1.parquet").read_bytes() == b"x", "повторная запись не отказана до чтения данных"


def a_run_gates(W, mp, tmp):
    Ds, calls, out = _env(W, mp, tmp)
    mp.setattr(W, "_gates", lambda D, ps, pl: ["подложено"])
    refuses(lambda: W.run("tw1"), "свойство уровня")
    assert not out.exists(), "запись / каталог до отказа по свойству уровня (№ 174)"


def a_run_drr(W, mp, tmp):
    Ds, calls, out = _env(W, mp, tmp)
    n = len(Ds["d"])
    mp.setattr(W, "long_eq_drr", lambda D, pl: (n - 3, n, False))
    refuses(lambda: W.run("tw1"), "W15-DRr")
    assert not out.exists(), "запись при нарушении «длинное = DRr»"


def a_run_rv(W, mp, tmp):
    Ds, calls, out = _env(W, mp, tmp, rv_shift=1e-9)
    refuses(lambda: W.run("tw1"), "rv")
    assert not out.exists(), "запись при rv ≠ rck"


def a_run_ok(W, mp, tmp):
    Ds, calls, out = _env(W, mp, tmp)
    o = W.outputs(Ds, *W.both(Ds))
    df = W.run("tw1")
    f = out / "W15-TW1.parquet"
    r = pd.read_parquet(f)
    assert ("req", "TW", "W15-TW1") in calls and calls.index(("req", "TW", "W15-TW1")) < calls.index("load"), "реестр не до чтения"
    assert r["F"].to_numpy().tobytes() == o["TW1"].tobytes() and df["F"].to_numpy().tobytes() == o["TW1"].tobytes(), "W15-TW1: F ≠ ½·F_s + ½·F_l"
    assert not list((out / "_part").glob("*.tmp.parquet")), "временный файл остался"
    refuses(lambda: W.run("tw1"), "повторная")
    W.run("tws")
    assert pd.read_parquet(out / "W15-TWs.parquet")["F"].to_numpy().tobytes() == o["TWs"].tobytes(), "W15-TWs: F ≠ F_s"


def _snap(p):
    return {str(x.relative_to(p)): x.read_bytes() for x in sorted(p.rglob("*")) if x.is_file()} if p.exists() else None


def a_check(W, mp, tmp):
    Ds, calls, out = _env(W, mp, tmp)
    mp.setattr(W, "syn_frame", lambda: Dw())
    with contextlib.redirect_stdout(io.StringIO()):
        assert W.check() == [], "check до записи рядов (синтетика) не пуст"
    assert not out.exists(), "check создал каталог выходов (№ 123)"
    ps, pl = W.both(Ds)
    out.mkdir()
    for v in ("tw1", "tws"):
        W.assemble(Ds, v, ps, pl).to_parquet(out / (W.VARS[v]["id"] + ".parquet"))
    before = _snap(out)
    with contextlib.redirect_stdout(io.StringIO()):
        assert W.check() == [], "check записанных рядов: честные ряды отказаны"
    assert _snap(out) == before, "check записал в каталог выходов (№ 123)"
    f = out / "W15-TW1.parquet"
    t = pd.read_parquet(f)
    t.loc[100, "F"] = np.nextafter(t.loc[100, "F"], 10.0)
    t.to_parquet(f)
    with contextlib.redirect_stdout(io.StringIO()):
        bad = W.check()
    assert any("повторный проход" in b for b in bad), "ряд, изменённый на 1 ulp, не отказан: %s" % bad
    f.write_bytes(before["W15-TW1.parquet"])
    n = len(Ds["d"])
    mp.setattr(W, "long_eq_drr", lambda D, pl: (n - 1, n, False))
    with contextlib.redirect_stdout(io.StringIO()):
        assert any("W15-DRr" in b for b in W.check()), "check не сообщает о нарушении «длинное = DRr»"
    mp.setattr(W, "long_eq_drr", lambda D, pl: (n, n, True))
    mp.setattr(W, "_gates", lambda D, ps, pl: ["подложено"])
    with contextlib.redirect_stdout(io.StringIO()):
        assert "подложено" in W.check(), "check не сообщает о нарушении свойства уровня"


def a_main(W, mp, tmp):
    io_ = io.StringIO()
    with contextlib.redirect_stdout(io_):
        mp.setattr(W, "check", lambda: ["x"])
        assert W.main(["--check"]) == 1 and "ОТКАЗ" in io_.getvalue(), "красный check вернул rc 0"
        mp.setattr(W, "check", lambda: [])
        assert W.main(["--check"]) == 0, "честный check вернул не 0"
        assert W.main([]) == 2, "без аргументов rc ≠ 2"
        got = []
        mp.setattr(W, "run", lambda v: got.append(v))
        assert W.main(["--run", "tws"]) == 0 and got == ["tws"], "--run: вариант потерян"
        W.main(["--run"])
        assert got[-1] == "", "--run без варианта: должен уйти пустой вариант (отказ в spec)"


def a_long_eq(W, mp, tmp):
    Ds = Dse()
    pl = W.walk(Ds, "l")
    full = W.one(Ds, pl)
    def write(**ch):
        df = pd.DataFrame({"d": Ds["d"], "t_plus": Ds["tp"], "F": full["F"].to_numpy()})
        for k, v in ch.items():
            df[k] = v
        p = tmp / "drr.parquet"
        df.to_parquet(p)
        mp.setattr(W, "DRR_PATH", p)
        mp.setattr(W, "DRR_SHA", WFD.sha_file(p))
        return df
    n = len(Ds["d"])
    write()
    assert W.long_eq_drr(Ds, pl) == (n, n, True), "честный DRr: не побитно"
    F = full["F"].to_numpy().copy()
    F[900] = np.nextafter(F[900], 10.0)
    write(F=F)
    eq, nn, ok = W.long_eq_drr(Ds, pl)
    assert (eq, nn, ok) == (n - 1, n, False), "1 ulp: сверка с допуском, а не побитно: %s" % ((eq, nn, ok),)
    write(d=np.roll(Ds["d"], 1))
    assert W.long_eq_drr(Ds, pl)[2] is False and W.long_eq_drr(Ds, pl)[0] == 0, "сдвиг колонки d не замечен"
    write()
    mp.setattr(W, "DRR_SHA", "0" * 64)
    H.expect_refuse(lambda: W.long_eq_drr(Ds, pl), "sha DRr не сверен")


def my_g(D, kind, beta=0.10):
    z, ok = D["Z"]["dr"][:, 0], ~D["mask"]
    zt = np.clip((np.nan_to_num(z) - np.mean(z[ok])) / np.std(z[ok], ddof=1), -4, 4)
    d = pd.DatetimeIndex(D["d"])
    t1, t2 = pd.Timestamp("2020-08-03"), pd.Timestamp("2023-09-01")
    regs = {"stat": [(np.ones(len(z), bool), 1.0)], "shift": [(np.asarray(d >= t1), 1.0)], "flip": [(np.asarray(d < t2), 1.0), (np.asarray(d >= t2), -1.0)]}[kind]
    g = np.zeros(len(z))
    for sel, s in regs:
        m = sel & ok
        gg = s * beta * zt[m]
        g[m] = gg - np.log(np.mean(np.exp(gg)))
    return g, regs, ok


def a_geff(W, mp, tmp):
    D = Dw()
    assert (W.BETA, W.K_SHORT, W.LAM_L, W.NP, W.PRE_NULL, W.PRE_EFF) == (0.10, 250, 0.25, 2, 84900, 84901) and W.WINS == {"s": 250, "l": None}, "константы карточки"
    assert W.TAU == pd.Timestamp("2020-08-03") and W.TAU2 == pd.Timestamp("2023-09-01") and W.STORE_META == dict(v="wdr-1", tag=84199, R=1000), "TAU / TAU2 / meta склада"
    assert {k: v["id"] for k, v in W.VARS.items()} == {"tw1": "W15-TW1", "tws": "W15-TWs"} and str(W.OUT).endswith("data/regen/harj_struct/W15/TW"), "варианты / путь выходов"
    for kind in ("shift", "stat", "flip"):
        g, regs, ok = my_g(D, kind)
        assert np.allclose(W.g_eff(D, kind), g, rtol=0, atol=1e-12), "g_eff мира %s ≠ независимому" % kind
        for sel, _ in regs:
            m = sel & ok
            assert abs(float(np.mean(np.exp(W.g_eff(D, kind)[m]))) - 1.0) < 1e-12, "mean e^g ≠ 1 (мир %s)" % kind
        assert (W.g_eff(D, kind)[~ok] == 0).all(), "g в маске ≠ 0"
    d = pd.DatetimeIndex(D["d"])
    assert (W.g_eff(D, "shift")[np.asarray(d < W.TAU)] == 0).all(), "shift: g до τ ≠ 0"
    z = np.nan_to_num(D["Z"]["dr"][:, 0])
    ok2 = ~D["mask"] & np.asarray(d >= pd.Timestamp("2023-09-01")) & (np.abs(z - z[~D["mask"]].mean()) > 0)
    assert np.corrcoef(W.g_eff(D, "flip")[ok2], z[ok2])[0, 1] < -0.5 and np.corrcoef(W.g_eff(D, "stat")[~D["mask"]], z[~D["mask"]])[0, 1] > 0.5, "flip: знак после τ₂ / stat: знак"
    H.expect_refuse(lambda: W.g_eff(D, "бред"), "неизвестный мир")
    xi = np.random.default_rng(85902).standard_normal(len(D["F0"]))
    assert np.allclose(W.eff(D, 85902, "shift"), D["F0"] * np.exp(W.g_eff(D, "shift") - 0.125 + 0.5 * xi), rtol=1e-12, atol=0), "eff: W9·exp(g − σ₀²/2 + σ₀ξ), σ₀ = 0,5"
    assert np.allclose(W.oracle(D, "shift"), D["F0"] * np.exp(my_g(D, "shift")[0]), rtol=1e-12, atol=0), "оракул = W9·e^g"


HONEST = [a_store, a_frame, a_run_registry, a_run_repeat, a_run_gates, a_run_drr, a_run_rv, a_run_ok, a_check, a_main, a_long_eq, a_geff]
LP = '    if store_sha(st) != STORE_SHA or md.get("store_sha256") != STORE_SHA:'
MUT = {
    "R-m01_svoystvo_urovnya_ne_otkazyvaet": ([('    if bad:\n        raise SystemExit("свойство', '    if False:\n        raise SystemExit("свойство')], a_run_gates),
    "R-m02_dlinnoe_ne_ravno_DRr_dopuskaetsya": ([('    if not ok:\n        raise SystemExit("длинное окно ≠ W15-DRr', '    if False:\n        raise SystemExit("длинное окно ≠ W15-DRr')], a_run_drr),
    "R-m03_reestr_posle_chteniya": ([('    REG.require("TW", spec(var)["id"])', "    spec(var)"), ("    D = load()\n    ps, pl = both(D)\n    bad", '    D = load()\n    REG.require("TW", VARS[var]["id"])\n    ps, pl = both(D)\n    bad')], a_run_registry),
    "R-m04_povtor_zapisi_razreshen": ([('    if f.exists():\n        raise SystemExit("%s уже', '    if False:\n        raise SystemExit("%s уже')], a_run_repeat),
    "R-m05_rv_ne_sverena": ([('for k in ("d", "t_plus", "rv"))', 'for k in ("d", "t_plus"))')], a_run_rv),
    "R-m06_katalog_do_otkaza_174": ([("    D = load()\n    ps, pl = both(D)\n    bad", "    D = load()\n    OUT.mkdir(parents=True, exist_ok=True)\n    ps, pl = both(D)\n    bad")], a_run_gates),
    "R-m07_check_pishet_123": ([("    bad = []\n    saved = {v: OUT", '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "_chk.tmp").write_text("x")\n    bad = []\n    saved = {v: OUT')], a_check),
    "R-m08_same_vsegda_True": ([("def _same(old: pd.DataFrame, new: pd.DataFrame) -> bool:\n", "def _same(old: pd.DataFrame, new: pd.DataFrame) -> bool:\n    return True\n")], a_check),
    "R-m09_check_ne_vidit_DRr": ([('    bad += [] if ok else ["длинное окно ≠ W15-DRr побитно (%d из %d)" % (eq, n)]', "    bad += []")], a_check),
    "R-m10_main_rc_0": ([("        return 1 if bad else 0", "        return 0")], a_main),
    "R-m11_run_vsegda_tw1": ([('        i = argv.index("--run") + 1\n        run(argv[i] if i < len(argv) else "")', '        run("tw1")')], a_main),
    "R-m12_sha_massivov_ne_sveryaetsya": ([(LP, "    if False:")], a_store),
    "R-m13_sha_tolko_massivov": ([(LP, "    if store_sha(st) != STORE_SHA:")], a_store),
    "R-m14_meta_ne_sveryaetsya": ([("    if any(md.get(k) != v for k, v in STORE_META.items()):", "    if False:")], a_store),
    "R-m15_frame_sha_sklada_snyat": ([("    if check and store_sha(st) != STORE_SHA:", "    if False:")], a_store),
    "R-m16_maska_tolko_po_dr": ([("mask = ~np.isfinite(np.column_stack([Zall[k] for k in MASK_KEYS])).all(1)", 'mask = ~np.isfinite(Zall["dr"]).all(1)')], a_frame),
    "R-m17_sklad_po_pozicii": ([('pos = pd.DatetimeIndex(st["dates"]).get_indexer(pd.DatetimeIndex(x["d"]))', "pos = np.arange(len(x))")], a_frame),
    "R-m18_g_ne_normirovan": ([("g[s] = gg - (c + float(np.log(np.mean(np.exp(gg - c)))))", "g[s] = gg")], a_geff),
    "R-m19_BETA_020": ([("LAM_L, BETA, S0, NP, K_SHORT = 0.25, 0.10,", "LAM_L, BETA, S0, NP, K_SHORT = 0.25, 0.20,")], a_geff),
    "R-m20_flip_bez_smeny_znaka": ([("(np.asarray(d >= TAU2), -beta)", "(np.asarray(d >= TAU2), beta)")], a_geff),
    "R-m21_TAU_sdvinut": ([('TAU, TAU2 = pd.Timestamp("2020-08-03")', 'TAU, TAU2 = pd.Timestamp("2020-09-01")')], a_geff),
    "R-m22_ddof_0": ([("z[ok].std(ddof=1)", "z[ok].std(ddof=0)")], a_geff),
    "R-m23_eff_bez_popravki_sigma": ([("- 0.5 * S0 ** 2 + S0 * xi", "+ S0 * xi")], a_geff),
    "R-m24_orakul_ot_FR": ([('return D["F0"] * np.exp(g_eff(D, kind))', 'return D["FR"] * np.exp(g_eff(D, kind))')], a_geff),
    "R-m25_DRr_sha_ne_sveryaetsya": ([('    if WFD.sha_file(DRR_PATH) != DRR_SHA:', "    if False:")], a_long_eq),
    "R-m26_DRr_d_ne_sveryaetsya": ([("    if not same_dt:", "    if False:")], a_long_eq),
    "R-m27_DRr_dopusk_vmesto_pobitno": ([("eq == len(Fl) and Fr.tobytes() == Fl.tobytes()", "eq >= len(Fl) - 5")], a_long_eq),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_run(tmp_path, monkeypatch, c):
    c(BW, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    W = H.mutant(tmp_path, "wtw_walk", [], "ctl")
    for c in HONEST:
        (tmp_path / c.__name__).mkdir()
        with monkeypatch.context() as mp:
            c(W, mp, tmp_path / c.__name__)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_run_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    W = H.mutant(tmp_path, "wtw_walk", pairs)
    with pytest.raises(CAUGHT):
        check(W, monkeypatch, tmp_path)


def _cli(path, *args):
    return subprocess.run([sys.executable, "-W", "ignore", str(path)] + list(args), capture_output=True, text=True, cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), timeout=300)


def test_cli_main_guard_honest_and_mutant(tmp_path):
    r = _cli(H.S18 / "wtw_walk.py", "--bogus")
    assert r.returncode == 2 and "W15-TW" in r.stdout, "walk: честный CLI"
    W = H.mutant(tmp_path, "wtw_walk", [('if __name__ == "__main__":', "if False:")])
    assert _cli(W.__file_copy__, "--bogus").returncode == 0, "мутант без __main__ молча выходит с rc 0 (стенд: честный даёт 2) — № 187"


def test_guard_detects_change(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("1")
    a = H.guard_snapshot([f, tmp_path / "нет"])
    f.write_text("2")
    assert a != H.guard_snapshot([f, tmp_path / "нет"]), "сторож слеп к изменению файла"
    (tmp_path / "нет").mkdir()
    assert H.guard_snapshot([f, tmp_path / "нет"]) != a, "сторож слеп к появлению каталога"
