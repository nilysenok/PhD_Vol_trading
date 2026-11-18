"""W12-ME, ускорение `wme_model.scales` (18.11): новая `scales` (vectorize=True + кэш по sha256 входов и функций) против `_scales`,
против прежней версии модуля (sha 8f2880b3…, копия в scratchpad), против независимого невекторного эталона; кэш (Д5: подмена входа или функции — промах);
итог подгонки побитно. Синтетика, seeds разработки 74000…74099; реальная RV не читается.
Проверки оформлены функциями `chk_*(M, OLD)` — их же вызывает `test_s18_wme_scales_mut.py` на мутантах (копиях модуля)."""
import contextlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from models_v2.s18 import wme_model as NEW  # noqa: E402

SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/me")
OLD_PATH = SCR / "v2" / "wme_model.py"
SEEDS = (74001, 74002, 74003)
INPUTS = ("rl", "ok", "jl", "lnrv", "ln1pj", "bw", "bm")
FUNCS = ("_mem", "filters", "_rms_jac")
ORIG = {f: getattr(NEW, f) for f in FUNCS + ("_scales", "scales")}


def load_module(path, name):
    """Модуль из файла под своим именем, в sys.modules не регистрируется (изоляция, классы № 43/52)."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_inp(seed: int, n: int):
    r = np.random.default_rng(seed)
    I = SimpleNamespace()
    I.rl = np.exp(r.normal(-9.0, 0.5, (n, 66)))
    I.ok = r.random((n, 3)) < 0.8
    I.ok[:, 0] = True
    I.jl = np.abs(r.normal(0.0, 0.3, (n, 5))) * (r.random((n, 5)) < 0.6)
    I.lnrv, I.ln1pj = r.normal(-9.0, 0.5, n), np.log1p(np.abs(r.normal(0, 0.3, n)))
    I.lnk1, I.w, I.bj = r.normal(-9.0, 0.3, n), r.uniform(0.3, 0.7, n), r.uniform(0, 0.2, n)
    I.bw, I.bm = r.uniform(0.1, 0.5, n), r.uniform(0.1, 0.5, n)
    I.lnc8 = r.normal(-9.0, 0.3, n)
    I.lnhc, I.lnhp = r.normal(-9.0, 0.3, n), r.normal(-9.0, 0.3, n)
    I.sc, I.sp = r.uniform(0.05, 0.3, n), r.uniform(0.05, 0.3, n)
    I.zc, I.zp = r.normal(0, 0.2, n), r.normal(0, 0.2, n)
    I.thr = r.normal(0, 0.3, (n, 6))
    I.lnc_rck, I.lnf_rck, I.pi = r.normal(-9.0, 0.3, n), r.normal(-9.0, 0.3, n), r.uniform(0.2, 0.8, n)
    Y = np.exp(r.normal(-9.0, 0.4, n))
    return I, Y


def make_view(M, seed: int, n: int, sub: bool = False):
    I, Y = make_inp(seed, n + 10)
    sel = np.arange(3, 3 + n) if sub else np.arange(n)
    return M.View(I, Y, sel)


@contextlib.contextmanager
def counting(M, name: str):
    """Счётчик вызовов функции модуля (подмена на время, восстановление в finally)."""
    orig, calls = getattr(M, name), []

    def w(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    setattr(M, name, w)
    try:
        yield calls
    finally:
        setattr(M, name, orig)


def eq(a, b) -> bool:
    return a.numpy().tobytes() == b.numpy().tobytes()


def ref_scales(M, V):
    """Независимый эталон: поэлементные (vectorize=False) якобианы, тот же математический состав."""
    z = torch.zeros(M.NP, dtype=torch.float64)
    one = torch.ones(V.n, dtype=torch.float64)
    sd = torch.stack([torch.sqrt((x ** 2).mean()) for x in (one, V.lnrv, V.mw0, V.mm0, V.ln1pj, V.jw0, V.mq0 - V.mm0)])
    put = lambda sl, x: torch.cat([z[:sl.start], x, z[sl.stop:]])

    def rms(f, k):
        J = torch.autograd.functional.jacobian(f, torch.zeros(k, dtype=torch.float64), vectorize=False)
        return torch.sqrt((J ** 2).mean(0))
    s5 = rms(lambda a: V.bw * M._mem(put(M.I_A5, a), V)[0], 5)
    s22 = rms(lambda a: V.bm * M._mem(put(M.I_A22, a), V)[1], 4)
    sc = rms(lambda c: M._mem(put(M.I_C, c), V)[2], 3)
    return torch.clamp(torch.cat([sd, s5, s22, sc]), min=1e-6).detach()


@pytest.fixture(autouse=True)
def _clean():
    NEW._S.clear()
    yield
    NEW._S.clear()


@pytest.fixture(scope="module")
def OLD():
    return load_module(OLD_PATH, "wme_model_v2_old_scales_test")


def views(M):
    return [make_view(M, SEEDS[0], 40), make_view(M, SEEDS[1], 57, sub=True), make_view(M, SEEDS[2], 90), make_view(M, 74010, 6)]


def chk_bitwise_vs_scales(M, OLD=None):
    for V in views(M):
        M._S.clear()
        assert eq(M.scales(V), M._scales(V)), "scales != _scales n=%d" % V.n
        assert eq(M._scales(V), ref_scales(M, V)), "векторные якобианы != поэлементным n=%d" % V.n


def chk_bitwise_vs_old(M, OLD):
    for seed, n, sub in ((SEEDS[0], 40, False), (SEEDS[1], 57, True), (SEEDS[2], 90, False)):
        a, b = make_view(M, seed, n, sub), make_view(OLD, seed, n, sub)
        M._S.clear()
        assert eq(M.scales(a), OLD.scales(b)), "scales != прежней версии n=%d" % n


def chk_cache_repeat(M, OLD=None):
    V = make_view(M, SEEDS[0], 40)
    M._S.clear()
    with counting(M, "_scales") as calls:
        a, b = M.scales(V), M.scales(V)
    assert len(calls) == 1 and eq(a, b) and a is not b, "повтор не из кэша или отдан тот же объект"
    a[:] = 123.0
    assert eq(M.scales(V), M._scales(V)), "возвращённый тензор разделяет память с кэшем"


def chk_other_view(M, OLD=None):
    A, B = make_view(M, SEEDS[0], 40), make_view(M, SEEDS[1], 40)
    M._S.clear()
    M.scales(A)
    assert eq(M.scales(B), M._scales(B)), "кэш вернул значение другого вида"


def chk_input_miss(M, name: str):
    V = make_view(M, SEEDS[0], 40)
    M._S.clear()
    M.scales(V)
    x = getattr(V, name)
    y = x.clone()
    if name == "ok":
        y[0, 1] = 1.0 - y[0, 1]
    else:
        y.view(-1)[0] = y.view(-1)[0] + 0.01
    assert x.numpy().tobytes() != y.numpy().tobytes()
    setattr(V, name, y)
    with counting(M, "_scales") as calls:
        r = M.scales(V)
    assert len(calls) == 1, "подмена входа %s не дала промаха кэша" % name
    assert eq(r, M._scales(V))


def chk_func_miss(M, name: str):
    V = make_view(M, SEEDS[0], 40)
    M._S.clear()
    M.scales(V)
    with counting(M, name):  # подмена функции пути
        with counting(M, "_scales") as calls:
            M.scales(V)
    assert len(calls) == 1, "подмена %s не дала промаха кэша" % name


def chk_floor(M, OLD=None):
    I, Y = make_inp(74020, 50)
    I.ln1pj = np.zeros(50)
    I.jl = np.zeros((50, 5))
    V = M.View(I, Y, np.arange(50))
    M._S.clear()
    s = M.scales(V)
    assert s[4].item() == 1e-6 and s[5].item() == 1e-6, "пол 1e-6 не применён: %r" % s[4:6].tolist()
    assert (s >= 1e-6).all()


def test_bitwise_vs_scales_and_independent_reference():
    chk_bitwise_vs_scales(NEW)


def test_bitwise_vs_old_version(OLD):
    chk_bitwise_vs_old(NEW, OLD)


def test_cache_repeat_same_values_distinct_objects():
    chk_cache_repeat(NEW)


def test_cache_does_not_return_other_view():
    chk_other_view(NEW)


@pytest.mark.parametrize("name", INPUTS)
def test_input_substitution_is_miss(name):
    chk_input_miss(NEW, name)


def test_different_n_is_miss():
    A, B = make_view(NEW, SEEDS[0], 40), make_view(NEW, SEEDS[0], 41)
    NEW._S.clear()                      # View.__init__ уже заполнил кэш
    with counting(NEW, "_scales") as calls:
        NEW.scales(A)
        NEW.scales(B)
    assert len(calls) == 2


@pytest.mark.parametrize("name", FUNCS)
def test_function_substitution_is_miss(name):
    chk_func_miss(NEW, name)


def test_floor_1e6():
    chk_floor(NEW)


def test_no_leftover_patches():
    for f in FUNCS + ("_scales", "scales"):
        assert getattr(NEW, f) is ORIG[f], "подмена %s осталась в модуле" % f


@pytest.mark.parametrize("var", ["ME1", "ME1a"])
def test_fit_and_predict_bitwise_old_vs_new(OLD, var):
    I, Y = make_inp(74030, 45)
    sel = np.arange(30)
    a, b = NEW.View(I, Y, sel), OLD.View(I, Y, sel)
    fa, fb = NEW.fit(a, var, 1e-3), OLD.fit(b, var, 1e-3)
    for x, y in zip(fa, fb):
        assert x["theta"].tobytes() == y["theta"].tobytes() and x["fun"] == y["fun"] and x["nit"] == y["nit"] and x["gnorm"] == y["gnorm"]
    t = np.arange(30, 45)
    pa, pb = NEW.predict(fa, NEW.View(I, None, t), var), OLD.predict(fb, OLD.View(I, None, t), var)
    assert pa[0].tobytes() == pb[0].tobytes() and pa[1].tobytes() == pb[1].tobytes()


def test_sys_modules_untouched():
    assert "wme_model_v2_old_scales_test" not in sys.modules
