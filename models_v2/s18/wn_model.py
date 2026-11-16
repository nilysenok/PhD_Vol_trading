"""W3-N: модель корректора над S-RCK (карточка, разд. «Формула», «Обучение»). torch float64, данные не читает (кроме артефактов Stage A V7 с проверкой хэша).
Энкодер — TCN-w5 V7 (`v7_1e_net`, 896 весов скрытой части) с весами Stage A года Y seed s (старт и центр штрафа); представление h = [среднее ‖ последнее] скрытое (16, как
`v7_1e_rep.encode`, но с градиентом); z = h·A + b (4), старт A, b — PCA артефакта (z ≡ z̃ S-Z при старте); ортогонализация: z_T, z_F минус гребневая проекция на [1, X̃]
(X̃ стандартизован по T, B по T); ẑ = остаток / s0, s0 — СКО остатка СТАРТОВОГО z на T (постоянный); g = C_G·tanh(ẑ·w / C_G), w₀ = 0 ⇒ g ≡ 0 ⇒ F = F0 побитно.
Потеря на T: mean ρ_κ(ln(RV/F0) − g) (`r_loss.rho`, κ = c = Q0,99 RV/F0 по T, m = 1) + λ_e·(‖φ − φ₀‖² + ‖A − A₀‖² + ‖b − b₀‖²) + λ_2·‖w‖². Adam (lr головы LR, энкодера LR_ENC, эпохи — константы), полный батч.
API: `C_G, LAM_E, LAM_2, LR, EPOCHS, EPS_R, KIND, SEEDS`; `artifact(year, seed)`; `Net(art)`; `ortho(zT, KT, zF, KF, on)`; `fit(art, wT, mT, KT, uT, kappa, train_enc, on, epochs)`;
`predict(net, wT, mT, KT, wF, mF, KF, on) -> g`; `loss_of(net, wT, mT, KT, uT, kappa, on)`."""
from __future__ import annotations

import torch

import copy

import numpy as np
from torch import nn

from models_v2.s14 import v7_1b_sta as STA
from models_v2.s14 import v7_1e_net as NET
from models_v2.s14 import v7_1m_forms as FM
from models_v2.s18 import r_loss as RL

C_G, LAM_E, LAM_2, LR, LR_ENC, EPOCHS, EPS_R = 0.5, 1e-2, 1e-3, 1e-2, 1e-3, 200, 1e-6
KIND, SEEDS = "tcn", (0, 1, 2)


def artifact(year: int, seed: int) -> dict:
    """Артефакт Stage A V7 (tcn, w5, год, seed) с проверкой content_hash по журналу V7 (`z_feat.load_checked`)."""
    from models_v2.s18 import z_feat as ZF
    return ZF.load_checked(STA.directory() / STA.name(KIND, year, seed))


class Net(nn.Module):
    def __init__(self, art: dict):
        super().__init__()
        m = NET.build(KIND)
        m.load_state_dict({k[3:]: torch.as_tensor(np.asarray(v)) for k, v in art.items() if k.startswith("w__")})
        self.enc = m.double()
        del self.enc.head                                     # голова предлога не используется
        mu, sd, comps, ssd = (np.asarray(art["pca_" + k], float) for k in ("mu", "sd", "comps", "ssd"))
        A0 = (comps / sd[None, :]).T / ssd[None, :]           # z = ((h − mu)/sd)·compsᵀ/ssd = h·A0 + b0 (`v7_1e_rep.transform_pca`)
        b0 = -(mu / sd) @ comps.T / ssd
        self.A, self.b = nn.Parameter(torch.as_tensor(A0)), nn.Parameter(torch.as_tensor(b0))
        self.w = nn.Parameter(torch.zeros(len(b0), dtype=torch.float64))
        self.phi0 = [p.detach().clone() for p in self.enc.parameters()]
        self.A0, self.b0 = self.A.detach().clone(), self.b.detach().clone()
        self.register_buffer("s0", torch.ones(1, len(b0), dtype=torch.float64))   # масштаб ẑ: СКО остатка СТАРТОВОГО z на T (ставит `fit`), не обучается

    def hidden(self, X, M) -> torch.Tensor:
        """(N, 16) = [среднее ‖ последнее] скрытое состояние по барам окна — формулы `v7_1e_rep.encode`, float64, с градиентом."""
        x = NET.to_seq(X, M).double()
        m = torch.as_tensor(M).reshape(len(M), -1)
        h = self.enc.hidden(x)
        mf = m.to(h.dtype)
        mean = (h * mf[:, None, :]).sum(2) / mf.sum(1, keepdim=True).clamp(min=1.0)
        last_i = m.shape[1] - 1 - torch.flip(m, [1]).to(torch.int64).argmax(1)
        last = h[torch.arange(len(h)), :, last_i] * m.any(1, keepdim=True).to(h.dtype)
        return torch.cat([mean, last], 1)

    def rep(self, X, M) -> torch.Tensor:
        return self.hidden(X, M) @ self.A + self.b

    def penalty(self) -> torch.Tensor:
        e = sum(((p - p0) ** 2).sum() for p, p0 in zip(self.enc.parameters(), self.phi0))
        return LAM_E * (e + ((self.A - self.A0) ** 2).sum() + ((self.b - self.b0) ** 2).sum()) + LAM_2 * (self.w ** 2).sum()


def ortho(zT, KT, zF, KF, on: bool = True, scale=None) -> tuple:
    """Остаток z от гребневой проекции на [1, X̃] по T (on) или только центрирование по T (off); затем деление на scale (по умолчанию — СКО остатка по T)."""
    KT, KF = np.asarray(KT, float), np.asarray(KF, float)
    mu, sd = KT.mean(0), KT.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    one = lambda K: torch.as_tensor(np.column_stack([np.ones(len(K)), (K - mu) / sd]))
    if on:
        XT, XF = one(KT), one(KF)
        G = XT.T @ XT + EPS_R * len(XT) * torch.eye(XT.shape[1], dtype=torch.float64)
        B = torch.linalg.solve(G, XT.T @ zT)
        rT, rF = zT - XT @ B, zF - XF @ B
    else:
        c = zT.mean(0, keepdim=True)
        rT, rF = zT - c, zF - c
    s = rT.std(0, keepdim=True).clamp(min=1e-8) if scale is None else scale
    return rT / s, rF / s


def g_of(net: Net, r) -> torch.Tensor:
    return C_G * torch.tanh(r @ net.w / C_G)


def loss_of(net: Net, wT, mT, KT, uT, kappa: float, on: bool, zT=None) -> torch.Tensor:
    zT = net.rep(wT, mT) if zT is None else zT
    rT, _ = ortho(zT, KT, zT[:1], np.asarray(KT)[:1], on, net.s0)
    return RL.rho(torch.as_tensor(uT) - g_of(net, rT), kappa).mean() + net.penalty()


def fit(art: dict, wT, mT, KT, uT, kappa: float, train_enc: bool = True, on: bool = True, epochs: int = EPOCHS) -> Net:
    """Подгонка на T (только закрытые пары — отбирает вызывающий). train_enc = False: φ, A, b заморожены (абляция «без нового энкодера»).
    Масштаб ẑ — СКО остатка стартового z на T (s0, постоянный): сжатие компоненты энкодером уменьшает g, а не растягивается нормировкой. lr энкодера — LR_ENC, головы — LR."""
    with FM.deterministic():
        net = Net(art)
        with torch.no_grad():
            z0 = net.rep(wT, mT)
            r0, _ = ortho(z0, KT, z0[:1], np.asarray(KT)[:1], on, torch.ones_like(net.s0))
            net.s0.copy_(r0.std(0, keepdim=True).clamp(min=1e-8))
        enc = [p for n_, p in net.named_parameters() if n_ != "w"] if train_enc else []
        for p in net.parameters():
            p.requires_grad_(any(p is q for q in enc) or p is net.w)
        zT = None
        if not train_enc:
            with torch.no_grad():
                zT = net.rep(wT, mT)
        opt = torch.optim.Adam([{"params": [net.w], "lr": LR}] + ([{"params": enc, "lr": LR_ENC}] if enc else []))
        for _ in range(int(epochs)):
            opt.zero_grad()
            loss = loss_of(net, wT, mT, KT, uT, kappa, on, zT)
            loss.backward()
            opt.step()
    return copy.deepcopy(net).requires_grad_(False)


def predict(net: Net, wT, mT, KT, wF, mF, KF, on: bool = True) -> np.ndarray:
    """g дней F: проекция B — по T тем же (обученным) энкодером; при w = 0 — нули побитно."""
    with FM.deterministic(), torch.no_grad():
        _, rF = ortho(net.rep(wT, mT), KT, net.rep(wF, mF), KF, on, net.s0)
        return g_of(net, rF).numpy()
