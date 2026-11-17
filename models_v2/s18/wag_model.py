"""W12-AG, модель (карточка `docs/otchety/harj_struct/W12/AG/CARD.md`, разд. 3–5): компактная причинная свёртка score по барам дня, контекстные веса, Ṽ, вклад в HAR-J, потеря конечного F.
Статус: DEVELOPMENT. torch float64 на CPU (MPS не поддерживает float64 — `CARD.md` разд. 9), ≤ 4 потоков; оптимизатор — scipy L-BFGS-B с градиентом torch (как `r_loss.fit_r`).
- score: s_k = Σ_{l=0..2} Σ_{j=1..3} a_{j,l}·f_{j,k−l} + a_c·c_k + a_c2·c²_k + a_1·1[k = 0], c = 2τ − 1 — одна линейная причинная свёртка (ядро 3, бары k−2…k того же дня, нулевое дополнение слева,
  соседний день не виден) по трём каналам контекста + положение бара; 12 параметров a; свободного члена нет (softmax к нему инвариантен); a = 0 ⇒ s ≡ 0 ⇒ w ≡ 1.
- w_k = n_s·exp(s_k − LSE_{k'∈present} s_{k'}); ln Ṽ_s = ln n_s + LSE_present(s + ln q) − LSE_present(s) (маска одинаково в числителе и знаменателе); Ṽ = Σ_k w_k q_k.
- Режимы (`mode`): "main" — все 12 столбцов; "pos" — столбцы контекста обнулены (веса только от положения; 3 действующих параметра); "ord" — лаги 1, 2 берутся у соседей в порядке перестановки π_s
  (`perm_index`), лаг 0 и положение — собственные бара (порядок соседей разрушен, маргинальные признаки бара сохранены; невозможных OHLC нет — бары не меняются).
- ΔH_d = b_d·(ln Ṽ_d − ln RV_d) + b_w·(ln Ṽ_w − ln RV_w) + b_m·(ln Ṽ_m − ln RV_m): K1 дня d с сохранёнными PIT-коэффициентами при Ṽ во входном состоянии (окна уровней 1/5/22 сегмента).
- Уровень обучения: ln F_j = ln F⁰_j + π⁰_j·ΔH_j (F⁰ = S-RCK, π⁰ — его выпущенное доверие); потеря mean_j[e^u − u − 1] + λ‖a‖², u = ln Y_j − ln F_j (обычная QLIKE конечного F).
API: `NA`, `MASK`, `PERM_SEED`, `perm_index(n, days)`, `design(X, perm=None) -> Z (S, 53, 12)`, `Sub` (подмножество дней пар), `forward(a, sub)`, `objective(a, sub, Y, lam)`, `fit(sub, Y, lam, start=None)`,
`predict(a, sub)`, `weights(a, sub)`."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

torch.set_num_threads(4)
DT = torch.float64
NA, LAGS, NCTX = 12, 3, 3
MASK = {"main": np.ones(NA), "ord": np.ones(NA), "pos": np.r_[np.zeros(9), np.ones(3)]}
PERM_SEED = 12            # перестановки контроля порядка: default_rng([PERM_SEED, ordinal(день)]) — константа процедуры, не seed мира
MAXITER, FTOL, GTOL = 300, 1e-13, 1e-9


def perm_index(n: np.ndarray, days, seed: int = PERM_SEED) -> np.ndarray:
    """(S, 53): позиция p последовательности дня -> исходный бар π_s(p); хвост маски — тождество."""
    out = np.tile(np.arange(53), (len(n), 1))
    for s, (k, d) in enumerate(zip(n, days)):
        out[s, :k] = np.random.default_rng([seed, int(d.toordinal())]).permutation(int(k))
    return out


def design(X: np.ndarray, perm: np.ndarray | None = None) -> np.ndarray:
    """X (S, 6, 53) -> Z (S, 53, 12): [f(k), f(k−1), f(k−2)] по трём каналам контекста + [τ, τ², первый бар] собственные. perm — контроль порядка."""
    S = len(X)
    rows = np.arange(S)[:, None]
    ctx = np.transpose(X[:, :NCTX, :], (0, 2, 1))                       # (S, 53, 3)
    seq = ctx if perm is None else ctx[rows, perm]                      # позиция p последовательности -> признаки бара π(p)
    lag = [seq] + [np.concatenate([np.zeros((S, l, NCTX)), seq[:, :-l]], 1) for l in range(1, LAGS)]
    L = np.concatenate(lag, 2)                                          # (S, 53, 9) в порядке последовательности
    if perm is not None:                                                # вернуть строке её бар: позиция p -> бар π(p)
        back = np.empty_like(L)
        back[rows, perm] = L
        L = back
    return np.concatenate([L, np.transpose(X[:, NCTX:, :], (0, 2, 1))], 2)


class Sub:
    """Подмножество пар `pairs`: дни их окон 22 (Z, маска, ln q, n), перенумерованные окна, b^{K1}, ln RV окон, ln F⁰, π⁰."""

    def __init__(self, T: dict, pairs, Z: torch.Tensor):
        pairs = torch.as_tensor(np.asarray(pairs), dtype=torch.long)
        days = torch.unique(T["I22"][pairs].reshape(-1))
        pos = torch.full((T["S"],), -1, dtype=torch.long)
        pos[days] = torch.arange(len(days))
        self.pairs, self.days = pairs, days
        self.i, self.I5, self.I22 = pos[T["i"][pairs]], pos[T["I5"][pairs]], pos[T["I22"][pairs]]
        self.Z, self.M, self.lnq, self.n = Z[days], T["M"][days], T["lnq"][days], T["n"][days]
        for k in ("bd", "bw", "bm", "lrd", "lrw", "lrm", "lnF0", "pi0"):
            setattr(self, k, T[k][pairs])


def scores(a, sub: Sub):
    s = torch.einsum("skc,c->sk", sub.Z, a)
    return torch.where(sub.M, s, torch.tensor(-np.inf, dtype=DT))


def log_vtilde(s, sub: Sub):
    return torch.log(sub.n) + torch.logsumexp(s + sub.lnq, 1) - torch.logsumexp(s, 1)


def forward(a, sub: Sub):
    """-> ΔH пар (тензор)."""
    lnv = log_vtilde(scores(a, sub), sub)
    v = torch.exp(lnv)
    return (sub.bd * (lnv[sub.i] - sub.lrd) + sub.bw * (torch.log(v[sub.I5].mean(1)) - sub.lrw) + sub.bm * (torch.log(v[sub.I22].mean(1)) - sub.lrm))


def objective(a, sub: Sub, Y, lam: float):
    u = torch.log(Y[sub.pairs]) - sub.lnF0 - sub.pi0 * forward(a, sub)
    return (torch.exp(u) - u - 1.0).mean() + lam * (a ** 2).sum()


def fit(sub: Sub, Y, lam: float, mode: str = "main", start=None) -> tuple:
    """L-BFGS-B от a = 0 (вложенная точка; `start` — только для проверки чувствительности); у "pos" столбцы контекста закреплены нулём границами. -> (a, результат scipy)."""
    m = MASK[mode]
    bnd = [(None, None) if mi else (0.0, 0.0) for mi in m]

    def fun(x):
        a = torch.as_tensor(x, dtype=DT).requires_grad_(True)
        f = objective(a, sub, Y, lam)
        f.backward()
        return float(f), a.grad.numpy().astype(float)
    x0 = np.zeros(NA) if start is None else np.asarray(start, float) * m
    r = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bnd, options=dict(maxiter=MAXITER, ftol=FTOL, gtol=GTOL))
    return r.x, r


def predict(a, sub: Sub) -> np.ndarray:
    with torch.no_grad():
        return forward(torch.as_tensor(a, dtype=DT), sub).numpy()


def weights(a, sub: Sub) -> np.ndarray:
    """Веса w (дни sub.days, 53); маска — 0."""
    with torch.no_grad():
        s = scores(torch.as_tensor(a, dtype=DT), sub)
        w = torch.exp(torch.log(sub.n)[:, None] + s - torch.logsumexp(s, 1, keepdim=True))
        return torch.where(sub.M, w, torch.zeros_like(w)).numpy()
