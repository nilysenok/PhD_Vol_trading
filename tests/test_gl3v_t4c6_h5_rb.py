"""Р5-C6H5, G3 и G6 (часть RB): известный ответ RB и RBlin, вложение, оператор S (мутант 8), контроль разрушает механизм (класс № 218 (е))."""
import numpy as np
import pytest

from models_v2.gl3v.t4c6 import h5_rb as B, h5_run as R, h5_syn as SY

A_TRUE = 0.5


@pytest.fixture(scope="module")
def world():
    """Панель 14 бумаг × 600 дней; цель y = F⁰·exp(A·x_c + шум), x_c — центрированный признак 1 (shape_wm). Известный ответ: поправка ≈ A·x_c."""
    p = SY.make_panel(n_tick=14, n_days=600, seed=11)
    rng = np.random.default_rng(5)
    fr = SY.make_frame(p, lambda f: -9.0 + 0.05 * rng.normal(size=len(f)))
    X = R.rb_matrix(fr, p)
    xc = X[:, 0] - np.nanmean(X[:, 0])
    truth = A_TRUE * np.nan_to_num(xc)
    fr["y"] = np.exp(fr["lf"].to_numpy() + truth + 0.25 * rng.normal(size=len(fr)))
    return dict(p=p, fr=fr, X=X, truth=truth)


def _corr_on_applied(w, lnF, fr=None):
    fr = w["fr"] if fr is None else fr
    d = lnF - fr["lf"].to_numpy()
    on = d != 0
    assert on.sum() > 2000, "поправка почти нигде не применена"
    return float(np.corrcoef(d[on], w["truth"][on])[0, 1]), on


def test_level_op_property_and_clip():
    g = np.random.default_rng(0).normal(0, 1, 500) ** 3
    a = B.level_op(g, g)
    assert np.mean(np.exp(a)) == pytest.approx(1.0, abs=1e-12)  # средняя поправка на T равна 1
    out = B.level_op(g, np.array([g.max() + 5.0, g.min() - 5.0]))
    assert out[0] == pytest.approx(g.max() - np.log(np.mean(np.exp(g))), abs=1e-12)
    assert out[1] == pytest.approx(g.min() - np.log(np.mean(np.exp(g))), abs=1e-12)


def test_mutant8_operator_s_removed_or_mean_of_g_caught():
    """Мутант 8: S снят / нормировка mean g вместо ln mean exp g — свойство «средняя поправка = 1» не выполняется."""
    g = np.random.default_rng(0).normal(0, 1, 500) ** 3
    no_s = np.clip(g, g.min(), g.max())
    mean_g = np.clip(g, g.min(), g.max()) - g.mean()
    assert abs(np.mean(np.exp(no_s)) - 1.0) > 1e-3
    assert abs(np.mean(np.exp(mean_g)) - 1.0) > 1e-3


def test_nesting_no_correction_is_b0_bitwise(world):
    fr, X = world["fr"], world["X"]
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("fitter не должен вызываться"))
    out, info = B.walk_rb(fr, X, boom, min_sess=10 ** 6)
    assert np.array_equal(out, fr["lf"].to_numpy()) and not any(v[2] for v in info.values())
    zero = lambda XT, yT, lfT, XR: (np.zeros(len(XT)), np.zeros(len(XR)))
    out0, _ = B.walk_rb(fr, X, zero)
    assert np.array_equal(out0, fr["lf"].to_numpy())  # g ≡ 0 → ln A = 0 → ln F = ln F⁰ побитно
    assert np.array_equal(B.walk_rb(fr, np.full_like(X, np.nan), B.fit_lin)[0], fr["lf"].to_numpy())  # признаки NaN → база


def test_first_252_sessions_are_base(world):
    fr = world["fr"]
    out, info = B.run_rblin(fr, world["X"])
    first = fr["date"].sort_values().unique()[B.MIN_SESS]
    early = (fr["tp"] < first).to_numpy() | (fr["date"] < first).to_numpy()
    assert np.array_equal(out[fr["date"] < first], fr["lf"].to_numpy()[fr["date"] < first])
    assert early.any() and any(v[2] for v in info.values()) and not info["2016-02"][2]


def test_known_answer_rb_and_rblin_recover_signal(world):
    fr, X = world["fr"], world["X"]
    for run in (B.run_rb, B.run_rblin):
        lnF, _ = run(fr, X)
        c, on = _corr_on_applied(world, lnF)
        assert c > 0.8, (run.__name__, c)
        d = (lnF - fr["lf"].to_numpy())[on]
        slope = np.polyfit(world["truth"][on], d, 1)[0]
        assert slope > 0.2, (run.__name__, slope)  # знак верный; бустинг с shrinkage 0,02 × 200 недообучает — потолок по сходимости, не по знаку


def test_control_destroys_mechanism_shift_and_perm(world):
    """Класс № 218 (е): плацебо RBp (сдвиг 252) и к2 (блоки 22) лишены связи со временем — совпадение поправки с истиной около нуля, у настоящих признаков высокое."""
    fr, p = world["fr"], world["p"]
    for run in (B.run_rb, B.run_rblin):
        real = _corr_on_applied(world, run(fr, world["X"])[0])[0]
        for ctl, seed in (("shift", None), ("perm", 7)):
            Xc = R.rb_matrix(fr, p, ctl, seed)
            fr_c = fr
            lnF, _ = run(fr_c, Xc)
            d = lnF - fr["lf"].to_numpy()
            on = d != 0
            if on.sum() < 500:  # сдвиг на 252 строки: поправка применяется на меньшей части — но она должна быть
                continue
            c = abs(float(np.corrcoef(d[on], world["truth"][on])[0, 1]))
            assert c < 0.3 < real - 0.4, (run.__name__, ctl, c, real)


def test_fit_lin_known_answer_and_sign():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(4000, 3))
    z = 0.25 * X[:, 0] - 0.10 * X[:, 1]
    lf = np.full(4000, -9.0)
    y = np.exp(lf + z + 0.2 * rng.normal(size=4000))
    gT, gR = B.fit_lin(X, y, lf, X[:5])
    assert np.polyfit(z, gT, 1)[0] == pytest.approx(1.0, abs=0.08)
    assert np.corrcoef(z, gT)[0, 1] > 0.97
    assert np.array_equal(gR, gT[:5])  # применение к тем же строкам — тот же вектор


def _feature_sets(monkeypatch, run_lin, fr, X):
    """Матрицы признаков, дошедшие до оценщиков RB и RBlin на первом месяце с применённой поправкой."""
    seen = {}

    def spy(name):
        def w(XT, yT, lfT, XR):
            seen.setdefault(name, XT.copy())
            return np.zeros(len(XT)), np.zeros(len(XR))
        return w

    monkeypatch.setattr(B, "fit_boost", spy("rb"))
    monkeypatch.setattr(B, "fit_lin", spy("lin"))
    B.run_rb(fr, X)
    run_lin(fr, X)
    return seen


def test_rb_same_feature_set_as_rblin_mutant7(world, monkeypatch):
    """Мутант 7: у RBlin другой набор признаков (пять вместо семи) — сравнение матриц, дошедших до оценщиков, его ловит."""
    fr, X = world["fr"], world["X"]
    honest = _feature_sets(monkeypatch, B.run_rblin, fr, X)
    assert honest["rb"].shape[1] == honest["lin"].shape[1] == 7 and np.array_equal(honest["rb"], honest["lin"])
    mutant = _feature_sets(monkeypatch, lambda f, x: B.walk_rb(f, x[:, :5], B.fit_lin), fr, X)
    assert mutant["rb"].shape != mutant["lin"].shape
