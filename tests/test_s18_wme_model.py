"""W12-ME, `wme_model`: вложение θ = 0 ⇒ S-RCK, фильтры памяти (softmax-ограничения, окна K1, отводы квартала), независимая numpy-запись ln F,
градиент, штраф v2 λΣ(s_i θ_i)² с s_i из пула (PIT), ансамбль, границы, старты. Синтетика (мир `make_world`), реальная цель не читается; seeds 74900…74905.
Проверки — функции `chk_*(M)`; те же проверки гоняет `test_mutant_is_caught` на копиях модуля (scratchpad `w12/me/mut_code/`): мутант пойман, если любая проверка падает AssertionError.
Эквивалентные мутанты — отдельный тест в конце."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_s = importlib.util.spec_from_file_location("wme_h_model", Path(__file__).with_name("test_s18_wme_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
from models_v2.s18 import wme_model as REAL  # noqa: E402

WORLD = H.make_world()
I = WORLD.I
N = len(I.d)
Y = np.exp(np.random.default_rng(74901).normal(0.0, 0.4, N)) * np.exp(I.lnf_rck)
SEL = np.arange(500, 760)


def _view(M, sel=SEL, y=True, stats=None, inp=I):
    return M.View(inp, Y if y else None, sel, stats)


def chk_nest(M):
    V = _view(M, np.arange(N), y=False)
    z = torch.zeros(M.NP, dtype=torch.float64)
    for var in ("ME1", "ME1a"):
        assert float(torch.max(torch.abs(M.dh(z, V, var)))) == 0.0, "Δh(0) не точный ноль"
        assert M.lnf(z, V, var).numpy().tobytes() == I.lnf_rck.tobytes(), "ln F(0) ≠ ln F_RCK побитно"
    assert float(np.max(np.abs(V.mk0.numpy() - (I.lnc_rck - I.lnc8)))) <= 1e-12, "ln 𝓜_K(cfg8) ≠ ln(C_RCK/cfg8)"


def chk_filters(M):
    rng = np.random.default_rng(74902)
    for _ in range(4):
        a5, a22 = rng.normal(0, 2, 5), rng.normal(0, 2, 4)
        k5, k22 = (x.numpy() for x in M.filters(torch.as_tensor(a5), torch.as_tensor(a22)))
        r5, r22 = H.np_filters(a5, a22)
        assert np.all(k5 >= 0) and np.all(k22 >= 0), "фильтр отрицателен"
        assert abs(k5.sum() - 1) < 1e-12 and abs(k22.sum() - 1) < 1e-12, "Σ k ≠ 1: %.6f / %.6f" % (k5.sum(), k22.sum())
        assert np.allclose(k5, r5, atol=1e-13) and np.allclose(k22, r22, atol=1e-13)
    k5, k22 = (x.numpy() for x in M.filters(torch.zeros(5, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)))
    assert np.allclose(k5, 0.2, atol=1e-15) and np.allclose(k22, 1 / 22, atol=1e-15), "нулевые логиты ≠ окна K1"


def chk_zero_windows(M):
    """Нулевые логиты ⇒ M_w, M_m, M_q, J_w — средние окон K1 (независимо по `rl`, `jl`)."""
    V = _view(M, np.arange(N), y=False)
    mw, mm, mq, jw = M._mem(torch.zeros(M.NP, dtype=torch.float64), V)
    s = np.arange(N)
    assert np.allclose(mw.numpy(), np.log(I.rl[s, :5].mean(1)), atol=1e-13)
    assert np.allclose(mm.numpy(), np.log(I.rl[s, :22].mean(1)), atol=1e-13)
    assert np.allclose(jw.numpy(), np.log1p(I.jl.mean(1)), atol=1e-13)
    full = I.ok.all(1)
    assert full.any() and np.allclose(mq.numpy()[full], np.log(I.rl[full, :66].mean(1)), atol=1e-13), "M_q ≠ среднее 66 сессий"
    assert not full.all(), "в мире нет строк с неполным сегментом (тест слеп)"


def chk_indep(M):
    rng = np.random.default_rng(74903)
    sel = np.arange(0, N, 3)
    for var in ("ME1", "ME1a", "ME1u"):
        st = M.stats_of(I, np.arange(300)) if var == "ME1u" else None
        for _ in range(2):
            th = H.rand_th(rng, var)
            a = M.lnf(torch.as_tensor(th), _view(M, sel, y=False, stats=st), var).numpy()
            b = H.np_lnf(I, th, var, st, sel)
            assert np.max(np.abs(a - b)) <= 1e-10, "%s: torch ≠ numpy %.2e" % (var, np.max(np.abs(a - b)))
        if var == "ME1a":      # ME1a не читает фильтры (границы 0), даже если их подложить
            th2 = th.copy()
            a2 = M.lnf(torch.as_tensor(th2), _view(M, sel, y=False), var).numpy()
            th2[7:] = 0.0
            assert M.lnf(torch.as_tensor(th2), _view(M, sel, y=False), var).numpy().tobytes() == a2.tobytes(), "ME1a зависит от фильтров"


def _fd(fun, x, h=1e-6):
    g = np.empty(len(x))
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = h
        g[i] = (fun(x + e) - fun(x - e)) / (2 * h)
    return g


def chk_grad(M):
    V = _view(M, np.arange(300, 520))
    th = H.rand_th(np.random.default_rng(74904), "ME1")
    v = torch.as_tensor(th).clone().requires_grad_(True)
    M.loss(v, V, "ME1", 1e-2).backward()
    fd = _fd(lambda x: float(M.loss(torch.as_tensor(x), V, "ME1", 1e-2)), th)
    e = np.max(np.abs(v.grad.numpy() - fd) / np.maximum(np.abs(fd), 1e-8))
    assert e <= 1e-5, "autograd ≠ разности: %.2e" % e


def s_ref(inp, sel):
    """Масштаб штрафа аналитически (производные softmax в θ = 0), независимо от autograd."""
    rl, ok, jl = inp.rl[sel], inp.ok[sel].astype(float), inp.jl[sel]
    rms = lambda x: np.sqrt(np.mean(np.asarray(x) ** 2, axis=0))
    mw0, tap0 = rl[:, :5].mean(1), np.stack([rl[:, 22 * m: 22 * m + 22].mean(1) for m in range(3)], 1)
    mm0, v0 = tap0[:, 0], ok / ok.sum(1, keepdims=True)
    mq0 = (v0 * tap0).sum(1)
    sd = [1.0, rms(inp.lnrv[sel]), rms(np.log(mw0)), rms(np.log(mm0)), rms(inp.ln1pj[sel]), rms(np.log1p(jl.mean(1))), rms(np.log(mq0) - np.log(mm0))]
    s5 = rms(inp.bw[sel][:, None] * (rl[:, :5] - mw0[:, None]) / (5 * mw0[:, None]))
    xb = np.stack([rl[:, a:b].mean(1) for a, b in ((0, 5), (5, 10), (10, 15), (15, 22))], 1)
    om = np.array([5, 5, 5, 7]) / 22.0
    s22 = rms(inp.bm[sel][:, None] * om * (xb - mm0[:, None]) / mm0[:, None])
    sc = rms(v0 * (tap0 - mq0[:, None]) / mq0[:, None])
    return np.concatenate([sd, s5, s22, sc])


def chk_penalty(M):
    V = _view(M)
    assert np.allclose(V.s.numpy(), np.maximum(s_ref(I, SEL), 1e-6), rtol=1e-8), "s_i ≠ аналитическому масштабу пула"
    th = H.rand_th(np.random.default_rng(74905), "ME1")
    lam = 0.1
    got = float(M.penalty(torch.as_tensor(th), "ME1", lam, V.s))
    assert abs(got - lam * np.sum((V.s.numpy() * th) ** 2)) < 1e-12 * max(1, got), "штраф ≠ λΣ(sθ)²"
    base = float(M.qlike(V.Y, M.lnf(torch.as_tensor(th), V, "ME1")).mean())
    assert abs(float(M.loss(torch.as_tensor(th), V, "ME1", lam)) - base - got) < 1e-12, "loss ≠ QLIKE + штраф"
    u = H.rand_th(np.random.default_rng(1), "ME1u")
    ex = 0.01 * (np.sum(u[:216] ** 2) + np.sum(u[224:232] ** 2))
    assert abs(float(M.penalty(torch.as_tensor(u), "ME1u", 0.01)) - ex) < 1e-12, "штраф ME1u ≠ λ(‖W‖² + ‖v‖²) (b, c не штрафуются)"


def chk_s_pit(M):
    """s пула не зависит от пар вне пула (будущее / вся выборка): порча входов вне SEL не меняет s побитно."""
    other = np.setdiff1d(np.arange(N), SEL)
    I2 = SimpleNamespace(**vars(I))
    for k in ("rl", "jl", "lnrv", "ln1pj", "bw", "bm"):
        a = getattr(I, k).copy()
        a[other] = a[other] * 1.7 + 0.3
        setattr(I2, k, a)
    s0 = _view(M).s.numpy()
    s1 = _view(M, inp=I2).s.numpy()
    assert s0.tobytes() == s1.tobytes(), "s зависит от пар вне пула"
    sx = _view(M, np.arange(100, 400)).s.numpy()
    assert np.allclose(sx, np.maximum(s_ref(I, np.arange(100, 400)), 1e-6), rtol=1e-8), "s другого пула ≠ эталону (s не пересчитан на пул)"


def chk_bounds_starts_predict_qlike(M):
    b1, ba, bu = M.bounds("ME1"), M.bounds("ME1a"), M.bounds("ME1u")
    assert all(lo == hi == 0.0 for lo, hi in ba[7:]) and ba[:7] == b1[:7] and len(ba) == 19, "ME1a: фильтры не заморожены"
    assert all(abs(lo) == 1.0 for lo, hi in b1[:7]) and all(hi == 5.0 for lo, hi in b1[7:]), "границы ME1"
    assert len(bu) == 233 and all(x == (None, None) for x in bu)
    V = _view(M)
    for var in ("ME1", "ME1a"):
        assert not np.any(M.x0(var, 0, V)), "старт 0 — не точный нуль"
        assert np.any(M.x0(var, 1, V)[:7] != 0) and np.any(M.x0(var, 2, V)[:7] != 0)
    assert not np.any(M.x0("ME1a", 1, V)[7:]), "старт ME1a с ненулевыми фильтрами"
    assert np.max(np.abs(M.x0("ME1", 1, V))) < 0.3, "N(0; 0,05²)"
    fits = [dict(theta=np.zeros(19)), dict(theta=np.r_[0.4, np.zeros(18)])]
    lf, sd = M.predict(fits, _view(M), "ME1")
    l0, l1 = (M.lnf(torch.as_tensor(f["theta"]), _view(M), "ME1").numpy() for f in fits)
    assert np.allclose(lf, (l0 + l1) / 2, atol=1e-13) and np.allclose(sd, np.abs(l0 - l1) / 2, atol=1e-13), "ансамбль — не геометрическое среднее"
    f = np.exp(np.array([0.3, -0.2, 1.0]))
    assert float(np.max(np.abs(M.qlike(torch.as_tensor(f), torch.log(torch.as_tensor(f))).numpy()))) < 1e-15, "QLIKE(Y = F) ≠ 0"
    q = M.qlike(torch.as_tensor(f * 2.0), torch.log(torch.as_tensor(f))).numpy()
    assert np.allclose(q, 2.0 - np.log(2.0) - 1.0), "QLIKE: знак/формула"


CHECKS = (chk_nest, chk_filters, chk_zero_windows, chk_indep, chk_grad, chk_penalty, chk_s_pit, chk_bounds_starts_predict_qlike)


def _extra_all_s():
    return "\n_SALL = {}\n"


MUTANTS = {
    "k5_not_normalized": ("k5 = torch.softmax(a5, 0)", "k5 = torch.exp(a5) / 5.0"),
    "k22_without_ln_n": ("e = torch.as_tensor(NBLK, dtype=torch.float64) * torch.exp(a22 - a22.max())", "e = torch.exp(a22 - a22.max())"),
    "k22_not_divided_by_n": ("return k5, (om / torch.as_tensor(NBLK, dtype=torch.float64))[torch.as_tensor(BLK_OF)]", "return k5, om[torch.as_tensor(BLK_OF)]"),
    "quarter_ignores_ok_mask": ("e = torch.exp(c - c.max()) * V.ok", "e = torch.exp(c - c.max()) * torch.ones_like(V.ok)"),
    "quarter_v_not_normalized": ("mq = (e / e.sum(1, keepdim=True) * mt).sum(1)", "mq = (e / 3.0 * mt).sum(1)"),
    "jump_other_filter": ("torch.log1p(V.jl @ k5)", "torch.log1p(V.jl.mean(1))"),
    "dq_vs_mq0": ("d[6] * (mq - V.mm0)", "d[6] * (mq - V.mq0)"),
    "dd_on_ln1pj": ("d[1] * V.lnrv", "d[1] * V.ln1pj"),
    "me1a_reads_filters": ("(V.mw0, V.mm0, V.mq0, V.jw0) if var == \"ME1a\" else _mem(th, V)", "_mem(th, V)"),
    "lnf_without_pi": ("return V.lnf_rck + V.pi * lnc_dev(th, V, var)", "return V.lnf_rck + lnc_dev(th, V, var)"),
    "w_instead_of_1_minus_w": ("dc8 = (1.0 - V.w) * dh(th, V, var)", "dc8 = V.w * dh(th, V, var)"),
    "delta_k_dropped": ("return dc8 + lnmk(V.lnc8 + dc8, V) - V.mk0", "return dc8"),
    "me1u_k1_not_cancelled": ("return mlp(th, V.U) - V.lnk1", "return mlp(th, V.U)"),
    "penalty_unscaled": ("lam * (((th if s is None else s * th)) ** 2).sum()", "lam * (th ** 2).sum()"),
    "penalty_abs_not_square": ("lam * (((th if s is None else s * th)) ** 2).sum()", "lam * (s * th).abs().sum()"),
    "penalty_mean_not_sum": ("lam * (((th if s is None else s * th)) ** 2).sum()", "lam * (((th if s is None else s * th)) ** 2).mean()"),
    "penalty_me1u_with_c": ("return lam * ((th[: HID * NIN] ** 2).sum() + (th[HID * NIN + HID: HID * NIN + 2 * HID] ** 2).sum())",
                            "return lam * ((th[: HID * NIN] ** 2).sum() + (th[HID * NIN + HID: HID * NIN + 2 * HID] ** 2).sum() + (th[HID * NIN: HID * NIN + HID] ** 2).sum())"),
    "loss_without_s": ("+ penalty(th, var, lam, V.s)", "+ penalty(th, var, lam)"),
    "s_from_all_pairs_of_first_view": ("self.s = scales(self)", "self.s = _SALL.setdefault('s', scales(self))"),
    "me1a_filters_free": ("return b if var == \"ME1\" else b[:7] + [(0.0, 0.0)] * 12", "return b"),
    "start0_not_exact_zero": ("x = np.zeros(NP) if s == 0 else rng.normal(0.0, START_SD, NP)", "x = rng.normal(0.0, START_SD, NP)"),
    "ensemble_arithmetic": ("return L.mean(0), L.std(0)", "return np.log(np.exp(L).mean(0)), L.std(0)"),
    "qlike_sign": ("return Y * torch.exp(-lnF) + lnF - torch.log(Y) - 1.0", "return Y * torch.exp(-lnF) - lnF - torch.log(Y) - 1.0"),
    "k5_detached_grad": ("k5 = torch.softmax(a5, 0)", "k5 = torch.softmax(a5, 0).detach()"),
    "quarter_c_detached_grad": ("e = torch.exp(c - c.max()) * V.ok", "e = torch.exp(c.detach() - c.max()) * V.ok"),
}
# эквивалентных мутантов нет: каждый ниже обязан ловиться (проверено при написании; те, что ловит только независимая numpy-запись, ловятся chk_indep)


def _caught(M):
    failed = []
    for c in CHECKS:
        if hasattr(M, "_S"):
            M._S.clear()
        try:
            c(M)
        except AssertionError:
            failed.append(c.__name__)
    return failed


@pytest.fixture(scope="module", autouse=True)
def _clean():
    REAL._S.clear()
    yield
    REAL._S.clear()


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__)
def test_honest_passes(check):
    REAL._S.clear()
    check(REAL)


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_is_caught(name):
    old, new = MUTANTS[name]
    M = H.mutant("wme_model", old, new, name, _extra_all_s())
    failed = _caught(M)
    assert failed, "мутант %s не пойман ни одной проверкой" % name
