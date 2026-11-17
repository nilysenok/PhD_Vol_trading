"""W12-RK, синтетические миры и оракулы (карточка `docs/otchety/harj_struct/W12/RK/CARD.md`, разд. 8). Формат миров `"v": "wrk-syn-3"`.
Статус: DEVELOPMENT. Реальная RV не читается: кадр — реальные календарь пар (d, t⁺), разрывы цепочки и опора f = ln F_A (W1-A1); меры y1, y2, признаки φ, RV_syn = e^{y1}
генерируются **последовательно** (u_{i+1} зависит только от u_i и s_i = y1_i − f_i; Y_i = e^{y1_i} готов раньше u_{i+1}); φ и скачки от u не зависят и генерируются заранее.
Шум мер: основа Σ₀ (Σ11 = 0,079, Σ12 = 0,045, Σ22 = 0,040; корреляция 0,80), условная часть — форма `wrk_model.sig_arrays` с наклонами W (3 × 2) по φ, обрезанному ±3.
Миры (`WORLDS`):
- `null` — нулевой (B8-RK): α = γ = 0, c = −0,125, q + Σ11 = 0,25 ⇒ ln(Y/F_A) ~ N(−σ₀²/2, σ₀²), σ₀ = 0,5 — закон цели `wk_syn.null`; E[Y | I] = F_A; Σ постоянна, φ независим.
- `pos` — положительный: персистентное отклонение (α = 0,6, γ = −0,25, q = 0,05) и переменная точность мер: ln L11 += 0,5φ₁ + 0,2φ₂, L21 += 0,05φ₁, ln L22 += 0,3φ₁ + 0,1φ₂.
- `simple` — «точность постоянна»: как `pos`, W = 0 (верна абляция с постоянной Σ).
- `stress` — «скачки как истинный риск»: как `simple`; с вероятностью 0,05 u_i += J, J ~ Exp(0,5) (переносится переходом), φ₁ дня скачка += 2 (признак точности сигналит скачок).
φ: z — AR(1), ρ = 0,5, N(0, 1); φ₁ = z_i, φ₂ — среднее z за 5 пар цепочки, оканчивающихся i.
Оракулы: `oracle(Ds, const)` — фильтр с истинными параметрами и истинной Σ_i («O», `const=False`) или постоянной Σ̄ = среднее Σ_i реализации («O_c»); уровень — κ̄ = mean_i exp(½Σ11,i)
(без Y). Информационный набор оракула = набору архитектуры (Σ дня t⁺ в момент d не известна — интегрируется постоянной).
API: `WORLDS`, `PSI0`, `world(name)`, `gen(F, name, seed) -> dict`, `oracle(Ds, const) -> ndarray`, `qlike(Y, F)`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wrk_model as KM

S11, S12, S22 = 0.079, 0.045, 0.040          # доли шума ln RV и ln RR* по сессиям ≤ 2017 (`RR_AUDIT.md` разд. 3); корреляция 0,80 (W1-D: V2 < C12)
W_POS = np.array([[0.5, 0.2], [0.05, 0.0], [0.3, 0.1]])      # наклоны ln L11, L21, ln L22 по (φ₁, φ₂)
RHO_Z, NZ, PHI_CLIP = 0.5, 5, 3.0           # φ в Σ генератора обрезан ±3 (шум мер ограничен)
B2, A2 = 0.96, 0.0
Z3 = np.zeros((3, 2))
WORLDS = {
    "null": dict(al=0.0, ga=0.0, q=0.25 - S11, W=Z3, jump=None, c=-0.125),
    "pos": dict(al=0.6, ga=-0.25, q=0.05, W=W_POS, jump=None, c=None),
    "simple": dict(al=0.6, ga=-0.25, q=0.05, W=Z3, jump=None, c=None),
    "stress": dict(al=0.6, ga=-0.25, q=0.05, W=Z3, jump=(0.05, 0.5, 2.0), c=None),
}
PSI0 = np.array([np.log(np.sqrt(S11)), S12 / np.sqrt(S11), np.log(np.sqrt(S22 - S12 ** 2 / S11))])     # (l11, l21, l22) основы Σ₀ (форма `wrk_model.sig_arrays`)


def _var_phi() -> np.ndarray:
    """Ковариация (φ₁, φ₂) стационарного AR(1) z: Var φ₁ = 1, Var φ₂ = (1/25)Σ ρ^|j−k|, Cov = (1/5)Σ ρ^j."""
    j = np.arange(NZ)
    v2 = float(np.sum(RHO_Z ** np.abs(j[:, None] - j[None, :]))) / NZ ** 2
    c12 = float(np.sum(RHO_Z ** j)) / NZ
    return np.array([[1.0, c12], [c12, v2]])


def world(name: str) -> dict:
    """Параметры мира; c (кроме null) — уровень, при котором стационарное E ln(Y/F_A) ≈ −Var/2 (опора F_A откалибрована в среднем)."""
    if name not in WORLDS:
        raise SystemExit("мир %r ∉ %s" % (name, sorted(WORLDS)))
    w = dict(WORLDS[name])
    W = np.asarray(w["W"], float)
    es11 = float(S11 * np.exp(2 * W[0] @ _var_phi() @ W[0]))      # E Σ11 без обрезки φ — приближение для уровня c
    if w["c"] is None:
        ph = w["al"] + w["ga"]
        V = (w["ga"] ** 2 * es11 + w["q"]) / (1 - ph ** 2)
        w["c"] = -(1 - ph) * (V + es11) / 2
    w.update(W=W, es11=es11, a2=A2, b2=B2)
    return w


def gen(F: dict, name: str, seed: int) -> dict:
    """F — кадр `wrk_walk.syn_frame` (f, brk); -> копия кадра с y1, y2, phi, rv и истиной `true` (параметры, L_i, u, дни скачков). Генератор — `default_rng(seed)`,
    порядок выборок: z, ε (n × 2), η, затем (stress) равномерные и экспоненциальные скачков."""
    w = world(name)
    rng = np.random.default_rng(seed)
    f, brk = F["f"], F["brk"]
    n = len(f)
    xi_z, xi_e, eta = rng.standard_normal(n), rng.standard_normal((n, 2)), rng.standard_normal(n)
    jumped = (rng.random(n) < w["jump"][0]) if w["jump"] else np.zeros(n, bool)
    jx = np.where(jumped, rng.exponential(w["jump"][1], n), 0.0) if w["jump"] else np.zeros(n)
    z = np.empty(n)
    for i in range(n):
        z[i] = xi_z[i] if i == 0 else RHO_Z * z[i - 1] + np.sqrt(1 - RHO_Z ** 2) * xi_z[i]
    phi = np.column_stack([z, [z[max(0, i - NZ + 1): i + 1].mean() for i in range(n)]])
    if w["jump"]:
        phi[jumped, 0] += w["jump"][2]
    L11, L21, L22 = KM.sig_arrays(np.r_[PSI0, w["W"].ravel()], np.clip(phi, -PHI_CLIP, PHI_CLIP), 2)
    e1 = L11 * xi_e[:, 0]
    e2 = L21 * xi_e[:, 0] + L22 * xi_e[:, 1]
    y1, y2, u = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        if i == 0 or brk[i]:
            u[i] = w["c"] + np.sqrt(w["q"]) * eta[i]
        else:
            u[i] = w["c"] + w["al"] * u[i - 1] + w["ga"] * (y1[i - 1] - f[i - 1]) + np.sqrt(w["q"]) * eta[i]
        u[i] += jx[i]
        y1[i] = f[i] + u[i] + e1[i]
        y2[i] = w["a2"] + w["b2"] * (f[i] + u[i]) + e2[i]
    return dict(F, y1=y1, y2=y2, phi=phi, rv=np.exp(y1), true=dict(w=w, L=(L11, L21, L22), u=u, jumped=jumped))


def oracle(Ds: dict, const: bool = False) -> np.ndarray:
    """Прогноз оракула на всех строках: истинные (c, α, γ, q, a2, b2) и истинная Σ_i (O) или постоянная Σ̄ (O_c); F = exp(f + m⁻ + ½P⁻)·κ̄. Y не используется."""
    t = Ds["true"]
    w, (L11, L21, L22) = t["w"], t["L"]
    n = len(Ds["f"])
    if const:
        s11, s12, s22 = np.mean(L11 ** 2), np.mean(L11 * L21), np.mean(L21 ** 2 + L22 ** 2)
        c11 = np.sqrt(s11)
        c21 = s12 / c11
        L11, L21, L22 = np.full(n, c11), np.full(n, c21), np.full(n, np.sqrt(s22 - c21 ** 2))
    out = [np.empty(n) for _ in range(4)]
    KM.kf(2, Ds["f"], Ds["y1"], Ds["y2"], Ds["brk"], w["c"], w["al"], w["ga"], w["q"], w["a2"], w["b2"], L11, L21, L22, 0, *out)
    kappa = float(np.mean(np.exp(0.5 * t["L"][0] ** 2)))
    return np.exp(Ds["f"] + out[0] + 0.5 * out[1]) * kappa


def qlike(Y, F) -> float:
    u = np.asarray(Y, float) / np.asarray(F, float)
    return float(np.mean(u - np.log(u) - 1.0))
