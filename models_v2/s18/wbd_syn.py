"""W15-BD, синтетика допуска (карточка `docs/otchety/harj_struct/W15/BD/CARD.md`, разд. 10; seeds — `W15/BD/SEEDS.md`). Кадр `wbd_data.load` с F⁰ = W9, поле rv заменяется.
Статус: DEVELOPMENT. Реальная RV t⁺ не читается и не используется.
- `null` — `wk_syn.null` над W9: ε ~ N(−σ₀²/2, σ₀²), σ₀ = 0,5, E[RV | ·] = W9.
- `rho(D)` — остаток генератора: МНК d на [1, s̃] по всем строкам вне маски BD (стандартизация по тем же строкам, обрезка ±4), остаток стандартизован по тем же строкам, обрезка ±4.
  Только генератор: рабочий проход оценивает Ê помесячно по прошлому (`wbd_walk`).
- `g_eff(D)` — ln A* = a·ρ − ln mean e^{a·ρ} (вне маски; в маске 0), a = `AMP` = 0,10: чистое перераспределение по знаку остатка направления, база W9 в среднем откалибрована.
- `eff(D, seed)` — RV = W9·exp(g − σ₀²/2 + σ₀ξ); `oracle(D)` — W9·e^{g} (доступный оракул: класс [1, r̃] выражает g; над BD слоёв нет, W9 не пересчитывается — истина есть
  неподвижная точка рабочего пути, № 187/198).
Seeds разработки: `PRE_NULL`, `PRE_EFF`, `PRE_PIT`."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wbd_data as BD
from models_v2.s18 import wk_model as M
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wq_model as QM

AMP, S0 = 0.10, KS.S0
PRE_NULL, PRE_EFF, PRE_PIT = 84200, 84201, 84202


def null(D: dict, seed: int) -> np.ndarray:
    return KS.null(D, seed)


def rho(D: dict) -> np.ndarray:
    ok = ~D["mask_bd"]
    S = BD.states(D, D["c"])
    XS, _ = M.std(S[ok], S[ok])
    gam = QM.fit_ln(XS, D["c"][ok], np.zeros(XS.shape[1]))
    r = D["c"][ok] - XS @ gam
    out = np.zeros(len(D["c"]))
    out[ok] = M.std(r[:, None], r[:, None])[0][:, 1]
    return out


def g_eff(D: dict) -> np.ndarray:
    ok = ~D["mask_bd"]
    g = AMP * rho(D)
    c = float(g[ok].max())
    g = g - (c + float(np.log(np.mean(np.exp(g[ok] - c)))))
    return np.where(ok, g, 0.0)


def eff(D: dict, seed: int) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(g_eff(D) - 0.5 * S0 ** 2 + S0 * xi)


def oracle(D: dict) -> np.ndarray:
    return D["F0"] * np.exp(g_eff(D))


if __name__ == "__main__":       # модуль без CLI: запуск — отказ с rc 2, а не молчаливый rc 0 (№ 187)
    print(__doc__)
    raise SystemExit(2)
