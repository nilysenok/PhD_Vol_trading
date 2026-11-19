"""W15-WP, тестировщик: миры и вспомогательные функции `wwp_walk` (известные ответы `rev`, `weak`, `g_het`, нормировка), склад и кадр (sha, Д5), `run` (реестр до прогона, повторная запись, отказ до записи, № 174),
`check()` только читает (№ 123), скан изоляции (№ 173/192/`w1_guard`), CLI с `__main__` (№ 187), сторож боевых FREEZE / ADMIT (№ 204 в, г).
Мутанты (RISKS.md №): 16, 17, 20, 21, 22, 24, 25, 26, 27. Реальная RV не считается: `run` проверяется с подменой `REG.require` / `load` / `OUT` (запись — только в tmp_path).
Seeds: 86010…86012."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys

import numpy as np
import pytest

import s18_wwp_helpers as H
import test_s18_wwp_walk as TW
from models_v2.s18 import w1_guard as GU
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wwp_chk as CK
from models_v2.s18 import wwp_walk as PW

guard = H.guard
ENV = dict(os.environ, PYTHONPATH=str(H.ROOT), OMP_NUM_THREADS="1")


@contextlib.contextmanager
def patched(obj, **kw):
    old = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def _refuse(msg):
    def f(*a, **k):
        raise SystemExit(msg)
    return f


def _boom(msg):
    def f(*a, **k):
        raise AssertionError(msg)
    return f


# ---------------------------------------------------------------- известные ответы: rev, weak, миры
def test_rev_known_answer_rows_252_to_377_reversed():
    r = PW.rev(1500)
    assert not r[251] and r[252] and r[377] and not r[378] and not r[629] and r[630] and r[755] and not r[756], "обращённые блоки по строке D_M (⌊i/126⌋ ≡ 2 mod 3)"
    assert int(r.sum()) == 3 * 126 + (1500 - 11 * 126), "блоки k = 2, 5, 8 по 126 и неполный k = 11 (114 строк)"


def test_mutant_25_rev_by_wrong_index_caught(tmp_path):
    for old, new in (("return (np.arange(n) // HB) % 3 == 2", "return ((np.arange(n) + 1) // HB) % 3 == 2"), ("return (np.arange(n) // HB) % 3 == 2", "return (np.arange(n) // HB) % 3 == 1")):
        W = H.mutant(tmp_path, "wwp_walk", [(old, new)], tag="r" + new[-3:-1])
        r = W.rev(1500)
        assert not (not r[251] and r[252] and r[377] and not r[378]), "мутант rev не отличается от известного ответа: тест слеп"


def test_g_het_sign_and_normalization():
    D = TW.D0()
    ok, rv = ~D["mask"], PW.rev(len(D["d"]))
    for g in (PW.g_eff(D), PW.g_het(D)):
        assert abs(np.mean(np.exp(g[ok])) - 1.0) < 1e-12 and (g[~ok] == 0).all(), "mean e^{g} = 1 по строкам вне маски; на маске g = 0"
    z, _ = PW._zgen(D)
    # в обращённых блоках знак эффекта обратный: g_het = −g_eff до нормировки → корреляция с x̃ отрицательна там и положительна в остальных
    gh = PW.g_het(D)
    sel_r, sel_n = ok & rv, ok & ~rv
    assert np.corrcoef(gh[sel_r], z[sel_r])[0, 1] < -0.99 and np.corrcoef(gh[sel_n], z[sel_n])[0, 1] > 0.99, "знак эффекта по блокам"


def test_weak_known_answer_and_mutant_24_by_main_series_caught(tmp_path):
    """Блоки по 2 даты; контроль хуже W9 в блоке 0 (F0 ≡ 1, rv ≡ 1: L(F) = rv/F − ln(rv/F) − 1), основной ряд хуже W9 в блоке 1."""
    rv, F0 = np.ones(6), np.ones(6)
    F = np.array([1.0, 1.0, 2.0, 2.0, 1.0, 1.0])
    Fc = np.array([2.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    L = lambda f: 1.0 / f + np.log(f) - 1.0  # noqa: E731
    w = PW.weak(rv, F, Fc, F0, nb=2)
    assert w["n_blocks"] == 3 and w["n_weak"] == 1, "слабые блоки — по контролю: ровно блок 0"
    assert abs(w["weak"] - 0.0) < 1e-15 and abs(w["weak_ctrl"] - L(2.0)) < 1e-15, "средние d по слабому блоку: основной 0, контроль L(2)"
    assert abs(w["max_b"] - L(2.0)) < 1e-15 and abs(w["max_b_ctrl"] - L(2.0)) < 1e-15
    assert abs(w["price_abs"] - (np.mean(L(F)) - np.mean(L(Fc)))) < 1e-15 and abs(w["price_pct"] - 100 * (np.mean(L(F)) / np.mean(L(Fc)) - 1.0)) < 1e-12
    W = H.mutant(tmp_path, "wwp_walk", [("w = np.isin(k, np.flatnonzero(bC > 0))", "w = np.isin(k, np.flatnonzero(bF > 0))")])
    wm = W.weak(rv, F, Fc, F0, nb=2)
    assert not (wm["n_weak"] == 1 and abs(wm["weak_ctrl"] - L(2.0)) < 1e-15 and abs(wm["weak"]) < 1e-15), "слабые блоки по основному ряду не отличимы от известного ответа"


# ---------------------------------------------------------------- склад и кадр: sha (Д5, № 16)
def chk_store_refuses_wrong_sha(W):
    with patched(W, STORE_FILE_SHA="0" * 64):
        H.expect_refuse(W.store, "склад: sha файла ≠ зафиксированному")
    with patched(W, STORE_SHA="0" * 64):
        H.expect_refuse(W.store, "склад: sha массивов ≠ зафиксированному")


def chk_frame_refuses_wrong_sha(W):
    st = H.syn_store(86000)
    with patched(W, W9_SHA="0" * 64):
        H.expect_refuse(lambda: W.frame(st, check=True), "кадр: sha W9 ≠ зафиксированному")
    with patched(W.WFD, SHA_T="0" * 64):
        H.expect_refuse(lambda: W.frame(st, check=True), "кадр: sha списка t⁺ ≠ пакету")


def test_honest_store_and_frame_sha_gates():
    chk_store_refuses_wrong_sha(PW)
    chk_frame_refuses_wrong_sha(PW)
    st = PW.store()
    assert st["meta"].get("v") and len(st["dates"]) > 2000, "склад читается при совпадении sha"


def test_mutant_16_store_sha_not_checked_caught(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [("    if WFD.sha_file(STORE) != STORE_FILE_SHA:", "    if False:"), ("    if h.hexdigest() != STORE_SHA:", "    if False:")])
    assert H.is_caught(chk_store_refuses_wrong_sha, W), "склад без сверки sha не пойман"
    W2 = H.mutant(tmp_path, "wwp_walk", [("    if check and (WFD.sha_file(WFD.RCK) != WFD.RCK_SHA or WFD.sha_file(W9_PATH) != W9_SHA):", "    if False:")], tag="f")
    assert H.is_caught(chk_frame_refuses_wrong_sha, W2), "кадр без сверки sha W9 не пойман"
    W3 = H.mutant(tmp_path, "wwp_walk", [("    if check and WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):", "    if False:")], tag="d")
    assert H.is_caught(chk_frame_refuses_wrong_sha, W3), "кадр без сверки дат не пойман"


# ---------------------------------------------------------------- run: реестр до прогона, повторная запись, отказ до записи (№ 174, 26)
def chk_run_requires_registry(W, tmp):
    """Не зарегистрирован: отказ до чтения данных (load не вызывается)."""
    with patched(W.REG, require=_refuse("нет в реестре")), patched(W, OUT=tmp, load=_boom("load вызван до сверки реестра")):
        H.expect_refuse(lambda: W.run("wwp1"), "run до регистрации")


def chk_run_only_wwp1(W, tmp):
    with patched(W.REG, require=lambda *a, **k: None), patched(W, OUT=tmp, load=_boom("load вызван для контроля")):
        H.expect_refuse(lambda: W.run("ctl"), "запись контроля γ = 0 (= W15-DRr)")
        H.expect_refuse(lambda: W.run("wdr1"), "неизвестный вариант")


def chk_run_no_repeat(W, tmp):
    (tmp / "W15-WP1.parquet").write_bytes(b"x")
    with patched(W.REG, require=lambda *a, **k: None), patched(W, OUT=tmp, load=_boom("load вызван при существующем ряде")):
        H.expect_refuse(lambda: W.run("wwp1"), "повторная запись")
    assert (tmp / "W15-WP1.parquet").read_bytes() == b"x", "существующий ряд перезаписан"


def _run_refused_nothing_written(W, tmp, Ds, what):
    with patched(W.REG, require=lambda *a, **k: None), patched(W, OUT=tmp, load=lambda: Ds):
        H.expect_refuse(lambda: W.run("wwp1"), what)
    assert not list(tmp.rglob("*")), "запись до отказа (%s): %s" % (what, list(tmp.rglob("*")))


def chk_run_refuses_rck_mismatch(W, tmp):
    """rv кадра ≠ rck (подмена столбца rv в x): отказ до записи, на диске ничего нет (№ 174)."""
    Ds = TW.eff_world(W)
    _run_refused_nothing_written(W, tmp, H.copy_world(Ds, x=Ds["x"].assign(rv=Ds["x"]["rv"] * 2.0)), "rv ≠ rck")


def chk_run_refuses_nonfinite_f(W, tmp):
    """W9 ≤ 0 на неактивной строке → F ≤ 0: отказ до записи."""
    Ds = TW.eff_world(W)
    C = H.copy_world(Ds)
    C["F0"][5] = -1.0
    _run_refused_nothing_written(W, tmp, C, "F ≤ 0")


def chk_run_refuses_on_level_property(W, tmp):
    Ds = TW.eff_world(W)
    with patched(W.REG, require=lambda *a, **k: None), patched(W, OUT=tmp, load=lambda: Ds), patched(W.SW, _prop_bad=lambda D, parts: ["подложено: mean_T A ≠ 1"]):
        H.expect_refuse(lambda: W.run("wwp1"), "свойство уровня нарушено")
    assert not list(tmp.rglob("*")), "запись при нарушенном свойстве уровня"


@pytest.mark.parametrize("chk", [chk_run_requires_registry, chk_run_only_wwp1, chk_run_no_repeat, chk_run_refuses_rck_mismatch, chk_run_refuses_nonfinite_f, chk_run_refuses_on_level_property])
def test_honest_run_refusals(chk, tmp_path):
    chk(PW, tmp_path)


def test_mutants_run_caught(tmp_path):
    req = "    REG.require(\"WP\", spec(var)[\"id\"])       # сторож «реестр до прогона» — до любого чтения данных\n"
    only = "    if var != \"wwp1\":\n        raise SystemExit(\"запись — только W15-WP1 (контроль γ = 0 = W15-DRr регистрирует и пишет DR)\")\n"
    rep = "    if f.exists():\n        raise SystemExit(\"%s уже есть — повторная запись отказана\" % f.name)\n"
    rv = "    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in (\"d\", \"t_plus\", \"rv\")):"
    fin = "    if not (np.isfinite(df[\"F\"]).all() and (df[\"F\"] > 0).all()):"
    lev = "    bad = SW._prop_bad(D, parts)\n    if bad:"
    cases = [("req", req, "", chk_run_requires_registry), ("only", only, "", chk_run_only_wwp1), ("rep", rep, "", chk_run_no_repeat),
             ("rv", rv, "    if False:", chk_run_refuses_rck_mismatch), ("fin", fin, "    if False:", chk_run_refuses_nonfinite_f), ("lev", lev, "    bad = []\n    if bad:", chk_run_refuses_on_level_property)]
    for tag, old, new, chk in cases:
        W = H.mutant(tmp_path, "wwp_walk", [(old, new)], tag=tag)
        sub = tmp_path / tag
        sub.mkdir()
        assert H.is_caught(chk, W, sub), "мутант run (%s) не пойман" % tag


# ---------------------------------------------------------------- check() только читает (№ 123, мутант 20)
def test_check_is_read_only_and_clean(tmp_path):
    with patched(PW, OUT=tmp_path / "out"):
        assert PW.check() == [], "честный check() на синтетике: нарушения"
        assert not (tmp_path / "out").exists(), "check() создал выходной каталог"


def test_mutant_20_check_writes_caught(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [("    bad, f = [], OUT / (VARS[\"wwp1\"][\"id\"] + \".parquet\")", "    OUT.mkdir(parents=True, exist_ok=True)\n    bad, f = [], OUT / (VARS[\"wwp1\"][\"id\"] + \".parquet\")")])
    W.OUT = tmp_path / "out"
    W.check()
    assert W.OUT.exists(), "тест не различает check(), который пишет (мутант слеп)"


# ---------------------------------------------------------------- скан изоляции (№ 173 / 27)
def scan_of(tmp, pairs):
    d = tmp / "models_v2/s18"
    d.mkdir(parents=True, exist_ok=True)
    for mod in ("wwp_model", "wwp_walk", "wwp_syn", "wwp_chk"):
        src = (H.S18 / (mod + ".py")).read_text(encoding="utf-8")
        for m, old, new in pairs:
            if m == mod:
                assert old in src, "якорь %r" % old
                src = src.replace(old, new, 1)
        (d / (mod + ".py")).write_text(src, encoding="utf-8")
    return GU.team_scan("WP", root=tmp)


def test_scan_honest_copy_and_real_modules_clean(tmp_path):
    assert GU.team_scan("WP") == [], "боевые модули WP: скан не пуст"
    assert scan_of(tmp_path, []) == [], "честная копия: скан не пуст"


def test_mutants_17_27_scan_catches(tmp_path):
    cases = {"roll": [("wwp_walk", "    pos, out = YA.month_starts(x[\"d\"]), []", "    pos, out = YA.month_starts(x[\"d\"]), []\n    _ = np.roll(U, 1)")],
             "import": [("wwp_walk", "from models_v2.s18 import wwp_model as WM  # noqa: E402", "from models_v2.s18 import wwp_model as WM  # noqa: E402\nfrom models_v2.s18 import wdr_walk as DW  # noqa: E402")],
             "write": [("wwp_chk", "    tmp = None", "")] if False else [("wwp_walk", "    pos, out = YA.month_starts(x[\"d\"]), []", "    pos, out = YA.month_starts(x[\"d\"]), []\n    open(\"/data/regen/x.txt\", \"w\")")]}
    for tag, pairs in cases.items():
        sub = tmp_path / tag
        sub.mkdir()
        assert scan_of(sub, pairs), "скан не нашёл мутанта %s" % tag


# ---------------------------------------------------------------- CLI с `__main__` (№ 187, мутант 21)
def run_py(args, cwd=None):
    r = subprocess.run([sys.executable, "-W", "ignore"] + args, capture_output=True, text=True, env=ENV, cwd=cwd or str(H.ROOT))
    return r.returncode, r.stdout


@pytest.mark.parametrize("mod", ["wwp_walk", "wwp_chk", "wwp_model"])
def test_cli_without_args_prints_doc_rc2(mod):
    rc, out = run_py(["-m", "models_v2.s18." + mod])
    assert rc == 2 and "Запуск" in out, "%s: без аргументов rc %d, документация %s" % (mod, rc, "Запуск" in out)


def test_mutant_21_cli_without_main_guard_caught(tmp_path):
    for mod, args, want in (("wwp_model", ["--selftest"], "selftest: ok"), ("wwp_walk", [], "Запуск"), ("wwp_chk", [], "Запуск")):
        src = (H.S18 / (mod + ".py")).read_text(encoding="utf-8")
        assert "if __name__ == \"__main__\":" in src
        good, bad = tmp_path / (mod + "_good.py"), tmp_path / (mod + "_bad.py")
        good.write_text(src, encoding="utf-8")
        bad.write_text(src.replace("if __name__ == \"__main__\":", "if False:"), encoding="utf-8")
        rc_g, out_g = run_py([str(good)] + args)
        rc_b, out_b = run_py([str(bad)] + args)
        assert want in out_g, "честная копия %s не печатает %r (rc %d)" % (mod, want, rc_g)
        assert want not in out_b, "CLI без `__main__` %s не отличим от честного" % mod


# ---------------------------------------------------------------- сторож боевых артефактов (№ 204 в, г)
def test_guard_detects_change_and_real_freeze_not_created_by_helpers(tmp_path):
    f = tmp_path / "FREEZE.json"
    s0 = H.guard_snapshot([f, tmp_path])
    f.write_text("{}", encoding="utf-8")
    s1 = H.guard_snapshot([f, tmp_path])
    assert s0 != s1, "сторож не видит появления FREEZE"
    f.write_text("{\"x\": 1}", encoding="utf-8")
    assert H.guard_snapshot([f, tmp_path]) != s1, "сторож не видит смены содержимого"
    before = H.guard_snapshot()
    CK.freeze(tmp_path / "F2.json", tmp_path / "A2.json", tmp_path / "A2.lock")      # пути — tmp (никаких умолчаний на боевые FREEZE / ADMIT)
    assert H.guard_snapshot() == before, "freeze() на tmp-путях тронул боевые артефакты"
    g = H._guard_gen()
    next(g)
    with pytest.raises(AssertionError):
        (tmp_path / "x").write_text("x")
        with patched(H, guard_snapshot=lambda paths=None: {"x": "после"}):
            next(g)


def test_no_residual_patches_on_real_modules():
    """Класс № 43 / 52: подмены тестов не остаются на настоящих модулях (последний тест файла; модули тестов идут по алфавиту, `world` — после chk, syn, walk)."""
    from models_v2.s18 import wwp_syn as S
    assert S._run.__code__.co_filename.endswith("wwp_syn.py") and PW.load.__code__.co_filename.endswith("wwp_walk.py"), "подмена _run / load осталась"
    assert PW.OUT == H.ROOT / "data/regen/harj_struct/W15/WP" and CK.OUTD == H.ROOT / "docs/otchety/harj_struct/W15/WP", "подмена OUT / OUTD осталась"
    assert REG.require.__code__.co_filename.endswith("w1_reg.py") and CK.connected.__code__.co_filename.endswith("wwp_chk.py") and CK._D.__code__.co_filename.endswith("wwp_chk.py"), "подмена require / connected / _D"
    assert PW.SW._prop_bad.__code__.co_filename.endswith("ws_walk.py") and CK.WS.__name__.endswith("wwp_syn"), "подмена _prop_bad / WS"
    assert PW.WM.__name__.endswith("wwp_model") and PW.WM.fit.__code__.co_filename.endswith("wwp_model.py"), "подмена WM.fit"
