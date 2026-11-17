"""W12-RK, модель скрытого отклонения и измерений (карточка `docs/otchety/harj_struct/W12/RK/CARD.md`, разд. 2–4). Формат параметров `"v": "wrk-model-1"`.
Статус: DEVELOPMENT. Модуль ничего не читает и не пишет: только вычисления над переданными массивами.

Пара i (выпуск d_i, цель t⁺_i): опора f_i = ln F_A,i (сохранённый W1-A1); меры дня t⁺_i: y1 = ln RV, y2 = ln RR* (k = 2) или только y1 (k = 1).
- Скрытое отклонение u_i = x_{t⁺_i} − f_i, x — латентная лог-дисперсия дня в единицах ln RV (положение и масштаб: a₁ = 0, b₁ = 1).
- Измерения: y1_i = f_i + u_i + ε1_i; y2_i = a2 + b2·(f_i + u_i) + ε2_i; ε_i | φ_i ~ N(0, Σ_i), Σ_i = L_i L_iᵀ,
  L_i = [[e^{l11 + w1ᵀφ̃_i}, 0], [l21 + w2ᵀφ̃_i, e^{l22 + w3ᵀφ̃_i}]] — положительно определена конструктивно (диагональ — экспонента), недиагональный член свободен.
- Переход: u_{i+1} = c + α·u_i + γ·s_i + η_{i+1}, s_i = y1_i − f_i (наблюдаемая неожиданность RV дня против опоры), η ~ N(0, q); у k = 1 γ ≡ 0 (идентификация).
  На первой паре и после разрыва цепочки (d_i ≠ t⁺_{i−1}, одна пара: 2022-04-29) состояние не переносится: априор N(c, q).
- Фильтр Калмана по прошлому (точный для этой линейно-гауссовской модели); сглаживания нет.
- Прогноз пары i: h_i = f_i + m⁻_i + ½P⁻_i (E[e^{u}] при гауссовском u; точечная версия — без ½P⁻_i); ln F_i = h_i + k_T, k_T = ln mean_T(Y e^{−h}) —
  QLIKE-оптимальная постоянная на пуле (она же оценка E[e^{ε1}] и уровня), одинаковое правило у всех рядов.
- Обучение: эконометрическая часть θ_E = (c, α, γ, ln q, a2, b2, l11, l21, l22) — гауссовское правдоподобие измерений при постоянной Σ (= ряд abl; назначение — оценка модели наблюдений);
  ML-объект main — условная ковариация измерений ψ = (l11, l21, l22, w1, w2, w3), w_j ∈ R² (9 чисел), по тому же правдоподобию при замороженных (c, α, γ, q, a2, b2) + LAM_W·‖w‖².
  w = 0 и l = l_abl ⇒ Σ_i = Σ_abl ⇒ F = F_abl побитно (одна функция `sig_arrays`). k = 1 (ряд ctrl): одна мера, Σ11,i = e^{2(l11 + w1ᵀφ̃_i)}, γ ≡ 0.
  Рассмотрены и отвергнуты на разработке (`CARD.md` разд. 5): обучение w конечной QLIKE (переобучение: pos +0,31 %, stress +14,5 % к abl, seeds 75001, 75003);
  модуляция только специфичного шума RV (эффект оракула механизма −0,03…−0,15 % при sd по seeds больше среднего: ошибка RR* вложена в ошибку RV, W1-D).
API: `LAM_W`, `kf(...)`, `sig_arrays(psi, phi, k)`, `unpack_econ(th, k)`, `fit_econ(D, nP, k)`, `fit_sig(D, nP, econ, k)`, `forecast(D, n, econ, psi, k, point)`,
`k_T(h, Y)`, `std_phi(phi, T)`, `grad_cd(fun, x)`."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

VERSION = "wrk-model-1"
LAM_W, ZCLIP, PHI_P = 1e-3, 4.0, 2
LOG2PI = float(np.log(2.0 * np.pi))
H_CD = 1e-6
OPT = dict(maxiter=300, ftol=1e-10, gtol=1e-7)
B_ECON = {2: [(-3.0, 3.0), (-0.95, 0.99), (-1.5, 1.5), (np.log(1e-4), np.log(4.0)), (-5.0, 5.0), (0.2, 2.0), (np.log(0.01), np.log(2.0)), (-2.0, 2.0), (np.log(0.01), np.log(2.0))],
          1: [(-3.0, 3.0), (-0.95, 0.99), (np.log(1e-4), np.log(4.0)), (np.log(0.01), np.log(2.0))]}      # k = 1: γ ≡ 0 (с одной мерой γ не идентифицируем)
W_BOUND = (-1.0, 1.0)


@njit(cache=False)
def kf(k, f, y1, y2, brk, c, al, ga, q, a2, b2, L11, L21, L22, nlik, mp, Pp, mf, Pf):
    """Фильтр по строкам 0…len(f)−1; возвращает Σ_{i < nlik} ½(ln det S_i + v_iᵀS_i⁻¹v_i + k ln 2π). mp, Pp — априор пары i (прогнозная часть), mf, Pf — после меры дня t⁺_i.
    Первая строка и строка после разрыва цепочки: состояние не переносится — априор N(c, q) (прошлое отклонение и неожиданность := 0)."""
    nll = 0.0
    m_prev, P_prev, s_prev = 0.0, 0.0, 0.0
    for i in range(len(f)):
        if i == 0 or brk[i]:
            m0, P_ = c, q
        else:
            m0 = c + al * m_prev + ga * s_prev
            P_ = al * al * P_prev + q
        mp[i], Pp[i] = m0, P_
        e1 = y1[i] - f[i] - m0
        s11 = L11[i] * L11[i]
        if k == 1:
            S11 = P_ + s11
            det, quad = S11, e1 * e1 / S11
            m_new, P_new = m0 + P_ / S11 * e1, P_ - P_ * P_ / S11
        else:
            e2 = y2[i] - a2 - b2 * (f[i] + m0)
            s12, s22 = L11[i] * L21[i], L21[i] * L21[i] + L22[i] * L22[i]
            S11, S12, S22 = P_ + s11, b2 * P_ + s12, b2 * b2 * P_ + s22
            det = S11 * S22 - S12 * S12
            i11, i12, i22 = S22 / det, -S12 / det, S11 / det
            quad = e1 * (i11 * e1 + i12 * e2) + e2 * (i12 * e1 + i22 * e2)
            g1, g2 = P_ * (i11 + b2 * i12), P_ * (i12 + b2 * i22)
            m_new, P_new = m0 + g1 * e1 + g2 * e2, P_ - P_ * (g1 + g2 * b2)
        if i < nlik:
            nll += 0.5 * (np.log(det) + quad + k * 1.8378770664093453)
        mf[i], Pf[i] = m_new, P_new
        m_prev, P_prev, s_prev = m_new, P_new, y1[i] - f[i]
    return nll


def std_phi(phi: np.ndarray, T: np.ndarray) -> np.ndarray:
    """φ̃ = clip((φ − mean_T)/sd_T, ±4), ddof = 1, статистики только по строкам T (пул)."""
    mu, sd = phi[T].mean(0), phi[T].std(0, ddof=1)
    return np.clip((phi - mu) / sd, -ZCLIP, ZCLIP)


def sig_arrays(psi: np.ndarray, phi: np.ndarray, k: int) -> tuple:
    """ψ -> множители Холецкого (L11, L21, L22) Σ_i по строкам. k = 2: ψ = (l11, l21, l22, w1(2), w2(2), w3(2)); k = 1: ψ = (l11, w1(2)). Постоянная Σ — тот же путь при w = 0."""
    psi = np.asarray(psi, float)
    if k == 1:
        L11 = np.exp(psi[0] + phi @ psi[1:3])
        z = np.zeros(len(phi))
        return L11, z, z
    W = psi[3:9].reshape(3, PHI_P)
    return np.exp(psi[0] + phi @ W[0]), psi[1] + phi @ W[1], np.exp(psi[2] + phi @ W[2])


def unpack_econ(th: np.ndarray, k: int) -> dict:
    """k = 2: θ_E = (c, α, γ, ln q, a2, b2, l11, l21, l22); k = 1: θ_E = (c, α, ln q, l11), γ ≡ 0 — с одной мерой y = u + ε, u_{i+1} = c + α u_i + γ(u_i + ε_i) + η
    есть ARMA(1,1): два момента автоковариации на три параметра (γ, q, σ²) — одно направление не идентифицируемо; ограничение γ = 0 — классическая «сигнал + шум»."""
    th = np.asarray(th, float)
    if k == 2:
        return dict(c=th[0], al=th[1], ga=th[2], q=float(np.exp(th[3])), a2=th[4], b2=th[5], l=th[6:9].copy())
    return dict(c=th[0], al=th[1], ga=0.0, q=float(np.exp(th[2])), a2=0.0, b2=1.0, l=th[3:4].copy())


def psi_const(econ: dict, k: int) -> np.ndarray:
    """ψ постоянной Σ (w = 0) из эконометрической части."""
    return np.r_[econ["l"], np.zeros(3 * PHI_P if k == 2 else PHI_P)]


def _run(D: dict, n: int, econ: dict, psi: np.ndarray, k: int, nlik: int) -> tuple:
    L11, L21, L22 = sig_arrays(psi, D["phit"][:n], k)
    out = [np.empty(n) for _ in range(4)]
    nll = kf(k, D["f"][:n], D["y1"][:n], D["y2"][:n], D["brk"][:n], econ["c"], econ["al"], econ["ga"], econ["q"], econ["a2"], econ["b2"],
             L11, L21, L22, nlik, *out)
    return nll, out


def nll_econ(th: np.ndarray, D: dict, nP: int, k: int) -> float:
    e = unpack_econ(th, k)
    return _run(D, nP, e, psi_const(e, k), k, nP)[0] / nP


def nll_sig(psi: np.ndarray, D: dict, nP: int, econ: dict, k: int) -> float:
    """Средняя NLL мер пула при ψ = (l, w) и замороженных (c, α, γ, q, a2, b2) + LAM_W·‖w‖²."""
    psi = np.asarray(psi, float)
    w = psi[len(econ["l"]):]
    return _run(D, nP, econ, psi, k, nP)[0] / nP + LAM_W * float(w @ w)


def grad_cd(fun, x: np.ndarray) -> np.ndarray:
    """Центральные разности, шаг H_CD·max(1, |x_j|) — градиент, которым пользуется оптимизатор (сверка с автоматическим — `wrk_chk --pre`, grad)."""
    x = np.asarray(x, float)
    g = np.empty(len(x))
    for j in range(len(x)):
        h = H_CD * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        g[j] = (fun(xp) - fun(xm)) / (2.0 * h)
    return g


def _best(fun, starts: list, bounds: list) -> tuple:
    """L-BFGS-B из каждого старта; итог — минимум цели (ничья в пределах 1e-12 — меньший номер старта). -> (x, value, номер, [значения], [сошлось])."""
    res = []
    for s in starts:
        s = np.clip(np.asarray(s, float), [b[0] for b in bounds], [b[1] for b in bounds])
        r = minimize(fun, s, jac=lambda x: grad_cd(fun, x), method="L-BFGS-B", bounds=bounds, options=OPT)
        res.append((float(r.fun), r.x.copy(), bool(r.success)))
    vals = [v for v, _, _ in res]
    j = min(range(len(res)), key=lambda i: (vals[i] > min(vals) + 1e-12, i))
    return res[j][1], res[j][0], j, vals, [s for _, _, s in res]


def starts_econ(D: dict, nP: int, k: int) -> list:
    """Три фиксированных старта (до счёта, `CARD.md` разд. 4); a2 первого — среднее y2 − y1 пула (только прошлое)."""
    if k == 1:
        return [[0.0, 0.3, np.log(0.05), np.log(0.28)], [0.0, 0.7, np.log(0.02), np.log(0.35)], [0.0, 0.0, np.log(0.15), np.log(0.2)]]
    a2 = float(np.mean(D["y2"][:nP] - D["y1"][:nP]))
    return [[0.0, 0.3, 0.0, np.log(0.05), a2, 1.0, np.log(0.28), 0.16, np.log(0.12)],
            [0.0, 0.7, -0.3, np.log(0.02), a2, 1.0, np.log(0.35), 0.25, np.log(0.08)],
            [0.0, 0.0, 0.2, np.log(0.15), a2, 1.0, np.log(0.2), 0.1, np.log(0.18)]]


def fit_econ(D: dict, nP: int, k: int) -> dict:
    """Эконометрическая часть при постоянной Σ (ряд abl; для main и diag — замороженная основа). Строки 0…nP−1 — закрытые пары пула."""
    fun = lambda th: nll_econ(th, D, nP, k)  # noqa: E731
    x, v, j, vals, ok = _best(fun, starts_econ(D, nP, k), B_ECON[k])
    e = unpack_econ(x, k)
    e.update(th=x, nll=v, start=j, vals=vals, ok=ok)
    return e


def fit_sig(D: dict, nP: int, econ: dict, k: int) -> dict:
    """ML-объект: условная ковариация ψ = (l, w) по правдоподобию мер при замороженных (c, α, γ, q, a2, b2). Старты: (l_abl, w = 0) — точка abl; (l_abl, наклоны по φ̃₁
    у диагональных элементов = +0,2); то же −0,2; итог — минимум цели (ничья ≤ 1e-12 — меньший номер). -> psi, obj, obj0 (цель в точке abl), pen, start, vals, ok."""
    s0 = psi_const(econ, k)
    nl = len(econ["l"])
    starts = [s0]
    for sg in (0.2, -0.2):
        s = s0.copy()
        s[nl] = sg
        if k == 2:
            s[nl + 2 * PHI_P] = sg
        starts.append(s)
    bounds = [B_ECON[k][6 + j] for j in range(3)] if k == 2 else [B_ECON[1][3]]
    fun = lambda p: nll_sig(p, D, nP, econ, k)  # noqa: E731
    x, v, j, vals, ok = _best(fun, starts, bounds + [W_BOUND] * (len(s0) - nl))
    return dict(psi=x, obj=v, start=j, vals=vals, ok=ok, obj0=fun(s0), pen=LAM_W * float(x[nl:] @ x[nl:]))


def k_T(h: np.ndarray, Y: np.ndarray) -> float:
    """ln mean(Y e^{−h}) — QLIKE-оптимальная постоянная для формы h (производная средней QLIKE по постоянной = 0)."""
    return float(np.log(np.mean(Y * np.exp(-h))))


def forecast(D: dict, n: int, econ: dict, psi: np.ndarray, k: int, point: bool = False) -> dict:
    """Фильтр по строкам 0…n−1 параметрами месяца; h = f + m⁻ (+ ½P⁻, кроме точечной версии). -> h, mp, Pp, mf, Pf, nll (по пулу не считается: nlik = 0)."""
    _, (mp, Pp, mf, Pf) = _run(D, n, econ, psi, k, 0)
    h = D["f"][:n] + mp + (0.0 if point else 0.5 * Pp)
    return dict(h=h, mp=mp, Pp=Pp, mf=mf, Pf=Pf)


def gains(D: dict, n: int, econ: dict, psi: np.ndarray, k: int) -> tuple:
    """Диагностика по строкам: (g_RV, g_общ) — вес ошибки меры RV в обновлении состояния (g1 фильтра; при коррелированных ошибках может быть < 0) и доля общего сдвига обеих мер
    по нагрузкам h = (1, b2), принятая в состояние, P⁻·hᵀS⁻¹h ∈ (0, 1): малая g_общ в день скачка = скачок принят за ошибку измерения."""
    L11, L21, L22 = sig_arrays(psi, D["phit"][:n], k)
    fc = forecast(D, n, econ, psi, k)
    P_, b2 = fc["Pp"], econ["b2"]
    s11 = L11 ** 2
    if k == 1:
        g = P_ / (P_ + s11)
        return g, g
    s12, s22 = L11 * L21, L21 ** 2 + L22 ** 2
    S11, S12, S22 = P_ + s11, b2 * P_ + s12, b2 * b2 * P_ + s22
    det = S11 * S22 - S12 ** 2
    g1, g2 = P_ * (S22 - b2 * S12) / det, P_ * (b2 * S11 - S12) / det
    return g1, g1 + b2 * g2
