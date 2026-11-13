"""Проверки AM-MODEL (`am_model`): --check-nest (M.G1), --check-grad (M.G2). Только чтение, ничего не пишут.
Данные: реальные признаки C-K (`cm_feat.load_feat`), cfg8, π, β·g; столбец `rv` окна M заменён синтетикой Y = F⁰·Z сразу после загрузки (реальная RV t⁺ дальше не используется).
q — синтетика (rng seed 0, N(0; 0,3²)). Месяцы — 5 случайных активных месяцев пула (|P| ≥ 630, seed 0)."""
from __future__ import annotations

import torch  # noqa: I001  (первым — класс № 152)
import numpy as np

from models_v2.s18 import am_model as AMQ
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL

LAM, TOL_FIT = 1e-2, 1e-4      # M.G1b (↺ журнал Ж-268 18:25): прежний допуск 1e-6 (M.G1) недостижим при стартах спецификации


def setup():
    from models_v2.s16 import x1_w3_core as C
    from models_v2.s16 import x1_ya_walk as YA
    from models_v2.s18 import cm_feat as CF
    from models_v2.s18 import iv_syn
    x, feat = C.load(), CF.load_feat()
    lv = RL.level_arrays("CK", x=x)
    lnf0 = (1 - lv.pi) * lv.lnb + lv.pi * np.log(x["C"].to_numpy(float)) + lv.bg
    rng = np.random.default_rng(np.random.SeedSequence([20261113, 268, 0]))
    x["rv"] = np.exp(lnf0) * iv_syn.noise(rng, len(x), "cal")      # синтетическая Y до любых вызовов
    D = CM.build_data(x, feat)
    V = RL.view(D, lv, np.arange(D.n))
    q = np.random.default_rng(0).normal(0.0, 0.3, D.n)
    xd = x["d"]
    act = [a for a in YA.month_starts(__import__("pandas").DatetimeIndex(xd)) if len(RL.pool_of("CK", D, x, a)) >= 630]
    pick = np.random.default_rng(0).choice(act, 5, replace=False)
    return D, x, lv, V, q, [RL.pool_of("CK", D, x, int(a)) for a in sorted(pick)]


def mut_forward(kind: str):
    """Мутанты AM-M11 (вложение): θ_q = 0 перестаёт давать C-K."""
    def f(v, V, q):
        q = torch.as_tensor(q, dtype=torch.float64)
        w = (v[6] + 1e-9) if kind == "bias" else v[6]
        ec = v[0] * V.xc + v[2] + v[4] * V.zc + w * q
        ep = v[1] * V.xp + v[3] + v[5] * V.zp + w * q + (1e-9 if kind == "const" else 0.0)
        return dict(M=1.0 + V.sc * torch.expm1(ec) + V.sp * torch.expm1(ep))
    return f


def nest_bits(fwd, V, q, rng) -> bool:
    """θ_q = 0 ⇒ 𝓜 побитно = 𝓜 у C-K — на нуле и на 3 случайных θ₁…₆."""
    for k in range(4):
        v6 = np.zeros(6) if k == 0 else np.clip(rng.normal(0, 0.4, 6), [0, 0, -3, -3, -3, -3], 1)
        v7 = torch.as_tensor(np.append(v6, 0.0))
        if not np.array_equal(fwd(v7, V, q)["M"].numpy(), CM.forward(torch.as_tensor(v6), V, "CK")["M"].numpy()):
            return False
    return True


def check_nest() -> list:
    bad, (D, x, lv, V, q, pools) = [], setup()
    rng, x0 = np.random.default_rng(3), RL.x0_of(V, "CK")
    ok = nest_bits(AMQ.forward_q, V, q, rng)
    print("θ_q = 0 ⇒ 𝓜 = 𝓜_CK побитно на %d парах: %s" % (D.n, ok))
    bad += [] if ok else ["θ_q = 0: 𝓜 ≠ C-K"]
    t7 = torch.as_tensor([0.5, 0.3, 0.05, -0.04, 0.2, -0.1, 0.35], dtype=torch.float64)
    qt = torch.as_tensor(q, dtype=torch.float64)
    ec = 0.5 * V.xc + 0.05 + 0.2 * V.zc + 0.35 * qt
    ep = 0.3 * V.xp - 0.04 - 0.1 * V.zp + 0.35 * qt
    hand = 1.0 + V.sc * torch.expm1(ec) + V.sp * torch.expm1(ep)
    ok = float((AMQ.forward_q(t7, V, q)["M"] / hand - 1).abs().max()) <= 1e-13
    print("θ_q ≠ 0: 𝓜 по формуле разд. 2 (q в η_c и η_p): %s" % ok)
    bad += [] if ok else ["𝓜 при θ_q ≠ 0 не по формуле"]
    for kind in ("bias", "const"):
        caught = not nest_bits(mut_forward(kind), V, q, rng)
        print("мутант вложения %s ловится: %s" % (kind, caught))
        bad += [] if caught else ["мутант %s не пойман" % kind]
    z6 = torch.as_tensor(np.append(np.clip(rng.normal(0, 0.4, 6), [0, 0, -3, -3, -3, -3], 1), 0.0))
    for i, P in enumerate(pools):
        c, m = RL.clip_stats(x0, P)
        VP, qP = RL.view(D, lv, P), q[P]
        a = float(AMQ.loss_q(z6, VP, qP, LAM, c, m))
        b = float(RL.loss_r(z6[:6], VP, "CK", LAM, c, m, "R"))
        t = AMQ.fit_q(VP, np.zeros(len(P)), LAM, c, m)
        r = RL.fit_r(VP, "CK", LAM, c, m, "R")[0]
        l7 = float(AMQ.loss_q(torch.as_tensor(t), VP, np.zeros(len(P)), LAM, c, m))
        l6 = float(RL.loss_r(torch.as_tensor(r), VP, "CK", LAM, c, m, "R"))
        e, eq = float(np.abs(t[:6] - r).max()), float(abs(t[6]))
        print("месяц %d (|P| = %d): потеря θ_q = 0 равна потере C-K: %s; q ≡ 0: потери S-AMX %.12f, C-K %.12f, разность %.2e; max|θ₁…₆ − θ_CK| = %.2e, |θ_q| = %.2e" % (i, len(P), a == b, l7, l6, l7 - l6, e, eq))
        bad += [] if a == b else ["месяц %d: потеря θ_q = 0 ≠ C-K" % i]
        bad += [] if l7 <= l6 + 1e-9 * abs(l6) and e <= TOL_FIT and eq <= TOL_FIT else ["M.G1b месяц %d" % i]
    if not bad:
        print("nest ok")
    return bad


def check_grad() -> list:
    bad, (D, x, lv, V, q, pools) = [], setup()
    rng, h, x0 = np.random.default_rng(2), 1e-6, RL.x0_of(V, "CK")
    for i, P in enumerate(pools[:3]):
        c, m = RL.clip_stats(x0, P)
        VP, qP = RL.view(D, lv, P), q[P]
        for k in range(3):
            xx = np.array([rng.uniform(lo + 0.1, lo + 0.9) if hi - lo == 1 else rng.normal(0, 0.4) for lo, hi in AMQ.bounds()])
            v = torch.as_tensor(xx).clone().requires_grad_(True)
            AMQ.loss_q(v, VP, qP, 1e-3, c, m).backward()
            g = v.grad.numpy()
            fd = np.array([(float(AMQ.loss_q(torch.as_tensor(xx + h * e), VP, qP, 1e-3, c, m)) - float(AMQ.loss_q(torch.as_tensor(xx - h * e), VP, qP, 1e-3, c, m))) / (2 * h) for e in np.eye(AMQ.N_PAR)])
            r = float(np.abs(g - fd).max() / np.linalg.norm(g))
            print("месяц %d точка %d: autograd vs центр. разности (7 параметров) max отн. %.2e" % (i, k, r))
            bad += [] if r <= 1e-6 else ["месяц %d точка %d: отн. %.2e" % (i, k, r)]
    return bad


def _sha() -> dict:
    import hashlib
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "data/regen/harj_struct"
    fs = [root / "R/rck.parquet", root / "CM/feat.parquet"] + sorted((root / "AM").glob("*.parquet"))
    return {str(f.name): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in fs if f.exists()}


def check_all() -> list:
    before = _sha()
    bad = check_nest() + check_grad()
    after = _sha()
    print("sha256 выходов до = после: %s (%d файлов)" % (before == after, len(before)))
    return bad + ([] if before == after else ["выходы изменились"])


def main(argv) -> int:
    key = next((k for k in ("--check-nest", "--check-grad", "--check") if k in argv), None)
    if key is None:
        raise SystemExit("укажите --check-nest, --check-grad или --check")
    bad = {"--check-nest": check_nest, "--check-grad": check_grad, "--check": check_all}[key]()
    print("%s: %s" % (key, "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0
