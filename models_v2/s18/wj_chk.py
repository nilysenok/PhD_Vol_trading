"""W2-J: проверки до счёта (только чтение; карточка `docs/otchety/harj_struct/W2/J/CARD.md`, гейты `GATES.md` G6–G13).
Реальная цель t⁺ D_M в потерях не используется: обучение правила и слой доверия проверяются на синтетической цели RV* = F^fr(k*)·Z (Z логнормальна, E Z = 1) над реальным путём
(реальные θ̂ S-RCK, признаки, π, β, cfg8). Реальная RV — только во вложении «k ≡ (1, 1) = rck.parquet» (воспроизведение сохранённого ряда).
--inputs (G6) | --nest (G7) | --pit (G8) | --known (G9) | --fin (G10) | --ro (G11) | --all.
Запуск: python3 -W ignore -m models_v2.s18.wj_chk --all"""
from __future__ import annotations

import torch  # noqa: F401  (первым: класс № 152)

import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import w1_reg as WR
from models_v2.s18 import wj_walk as WJ

SHA_TP = "09e01f40b0b7cad96605f3df411ccba151c7ecdaceac78b8b15114ea9523b5ca"
SHA_PAIRS = "eac29f43cafc1add278b50771182b8ec95eadc3dc81f90db7a2a92db562b776d"
SEED, CUT = 20261116, pd.Timestamp("2024-06-03")
_C: dict = {}


def _dat():
    if "dat" not in _C:
        _C["dat"] = WJ.load()
        _C["cs"] = WJ.grid_c(_C["dat"])
    return _C["dat"], _C["cs"]


def _sha(lines) -> str:
    return hashlib.sha256("".join(s + "\n" for s in lines).encode()).hexdigest()


def synth(dat, cs, k, sigma: float) -> np.ndarray:
    z = np.random.default_rng(SEED).standard_normal(len(dat.c8))
    return np.exp(WJ.lnffr(dat, cs[k])) * np.exp(sigma * z - 0.5 * sigma ** 2)


def decisions(dat, cs, rv, gate: bool = True) -> list:
    lnfs, x0 = {k: WJ.lnffr(dat, c) for k, c in cs.items()}, WJ.x0_of(dat, rv)
    return [WJ.decide(dat, i, lnfs, rv, x0, gate) for i in range(len(dat.months))]


def inputs() -> list:
    dat, _ = _dat()
    x, bad = dat.ctx.x, []
    tp = [str(pd.Timestamp(t).date()) for t in x["t_plus"]]
    pr = ["%s,%s" % (pd.Timestamp(a).date(), pd.Timestamp(b).date()) for a, b in zip(x["d"], x["t_plus"])]
    if len(x) != 2198 or _sha(tp) != SHA_TP or _sha(pr) != SHA_PAIRS:
        bad.append("даты D_M ≠ пакета")
    if len(dat.months) != 106 or dat.th.shape != (106, 6):
        bad.append("месяцев %d" % len(dat.months))
    act = [bool(dat.rk["active"].iloc[a]) for a, _ in dat.months]
    if sum(act) != 75 or sum(a and (t == 0).all() for a, t in zip(act, dat.th)) != 16:
        bad.append("активных месяцев / θ = 0 ≠ 75 / 16 (S_R_PARAMS.csv)")
    if not np.array_equal(WJ.x0_of(dat, dat.ctx.rv), dat.ctx.x0):
        bad.append("x0_of(rv) ≠ ctx.x0 побитно")
    print("inputs: m₀ %s, месяцев %d, активных %d" % (dat.d[dat.months[dat.i0][0]].date(), len(dat.months), sum(act)))
    return bad


def nest() -> list:
    dat, cs = _dat()
    rk, bad = dat.rk, []
    P1 = WJ.path(dat, WJ.ONE)
    if not np.array_equal(P1, dat.th):
        bad.append("path(1,1) ≠ θ̂")
    if not np.array_equal(cs[WJ.ONE], rk["C"].to_numpy(float)):
        bad.append("C(1,1) ≠ rck.C побитно")
    if not np.array_equal(np.exp(WJ.lnffr(dat, cs[WJ.ONE])), rk["F_fr"].to_numpy(float)):
        bad.append("F_fr(1,1) ≠ rck.F_fr побитно")
    orig = WJ.decide
    try:
        WJ.decide = lambda *a, **k: dict(k=WJ.ONE, adm=False, elig=False, G=(np.nan,) * 3, nq=0)
        s = WJ.series(dat, "J1", cs=cs)
    finally:
        WJ.decide = orig
    for c, r in (("F", "F"), ("X1_R", "X1_R"), ("pi", "pi"), ("C", "C")):
        if not np.array_equal(s[c].to_numpy(float), rk[r].to_numpy(float)):
            bad.append("J1 при k ≡ (1,1): %s ≠ rck побитно" % c)
    a, b = dat.months[dat.i0]
    if not np.array_equal(WJ.c_of(dat, WJ.frozen(dat))[a:b], rk["C"].to_numpy(float)[a:b]):
        bad.append("J1a в месяце m₀ ≠ rck.C")
    if WJ.decide is not orig:
        bad.append("подмена decide не снята")
    return bad


class _Plus1:
    """Мутация «закрыто + 1»: пул месяца дополнен следующей по t⁺ парой (подмена только внутри wj_walk)."""

    def __getattr__(self, name):
        return getattr(RL, name)

    @staticmethod
    def pool_of(arch, D, x, a):
        P = RL.pool_of(arch, D, x, a)
        return np.append(P, P.max() + 1) if len(P) and P.max() + 1 < len(x) else P


def pit() -> list:
    dat, cs = _dat()
    bad, rv = [], synth(dat, cs, WJ.ONE, 0.5)
    tp = pd.DatetimeIndex(dat.ctx.x["t_plus"])
    i_cut = [i for i, (a, _) in enumerate(dat.months) if dat.d[a] == CUT][0]
    rv2 = rv.copy()
    rv2[tp > CUT] *= 7.0
    h1, h2 = decisions(dat, cs, rv), decisions(dat, cs, rv2)
    same = all(h1[i]["k"] == h2[i]["k"] and h1[i]["adm"] == h2[i]["adm"] and np.array_equal(h1[i]["G"], h2[i]["G"], equal_nan=True) for i in range(i_cut + 1))
    if not same:
        bad.append("порча t⁺ > D меняет решения месяцев ≤ D")
    keep = np.asarray(dat.d <= CUT)
    for v in ("J1", "J1c", "J1b"):
        f1, f2 = WJ.series(dat, v, rv, cs)["F"].to_numpy(), WJ.series(dat, v, rv2, cs)["F"].to_numpy()
        if not np.array_equal(f1[keep], f2[keep]):
            bad.append("%s: порча t⁺ > D меняет F при d ≤ D" % v)
    orig = WJ.RL
    try:
        WJ.RL = _Plus1()
        m1, m2 = decisions(dat, cs, rv), decisions(dat, cs, rv2)
    finally:
        WJ.RL = orig
    caught = not np.array_equal(m1[i_cut]["G"], m2[i_cut]["G"])
    if not caught:
        bad.append("мутация «закрыто + 1» не поймана")
    if WJ.RL is not RL:
        bad.append("подмена RL не снята")
    print("pit: честный путь ≤ %s — %s; мутация «закрыто + 1» — %s" % (CUT.date(), "побитно" if same else "РАЗЛИЧИЕ", "поймана" if caught else "НЕ поймана"))
    return bad


def known() -> list:
    dat, cs = _dat()
    bad, ks = [], (0.0, 0.5)
    h = [r for r in decisions(dat, cs, synth(dat, cs, ks, 0.01)) if r["elig"]]
    hit = np.mean([r["k"] == ks for r in h]) if h else 0.0
    h0 = [r for r in decisions(dat, cs, synth(dat, cs, WJ.ONE, 0.5)) if r["elig"]]
    moved = np.mean([r["k"] != WJ.ONE for r in h0]) if h0 else 1.0
    print("known: k* = (0, ½), σ 0,01 — k̂ = k* в %.3f включённых месяцев (n %d); k* = (1, 1), σ 0,5 — k ≠ (1, 1) в %.3f (n %d)" % (hit, len(h), moved, len(h0)))
    if hit < 0.9:
        bad.append("известный ответ k* не восстановлен (%.3f < 0,9)" % hit)
    if moved > 0.5:
        bad.append("ложное обновление при k* = (1, 1): %.3f > 0,5" % moved)
    return bad


def fin() -> list:
    dat, cs = _dat()
    bad, rv = [], synth(dat, cs, WJ.ONE, 0.5)
    for v in WJ.IDS:
        s = WJ.series(dat, v, rv, cs)
        F = s["F"].to_numpy(float)
        if not (np.isfinite(F).all() and (F > 0).all()):
            bad.append("%s: F нефинитен или ≤ 0" % v)
        if not ((s["d"].to_numpy() == dat.rk["d"].to_numpy()).all() and (s["t_plus"].to_numpy() == dat.rk["t_plus"].to_numpy()).all()):
            bad.append("%s: d, t⁺ ≠ rck" % v)
        if v == "J1":
            el = s.loc[s["elig"], "d"]
            print("fin: правило включается с %s; включённых дат %d" % (pd.Timestamp(el.iloc[0]).date() if len(el) else "—", len(el)))
    return bad


def ro() -> list:
    files = [WR.CKPT, WR.TRIALS, WJ.RCK]
    before, had = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files], WJ.OUT.exists()
    try:
        WJ.guard(write=False)
        state = "зарегистрировано: допуск к счёту"
    except SystemExit as e:
        state = "отказ до записи: %s" % e
    after = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    bad = [] if before == after else ["проверка изменила охраняемый файл"]
    if WJ.OUT.exists() and not had:
        bad.append("проверка создала каталог выходов")
    print("ro: %s; ключи, реестр, rck не изменены — %s" % (state, "да" if before == after else "НЕТ"))
    return bad


CHECKS = {"--inputs": inputs, "--nest": nest, "--pit": pit, "--known": known, "--fin": fin, "--ro": ro}


def main(argv) -> int:
    keys = list(CHECKS) if "--all" in argv else [a for a in argv if a in CHECKS]
    if not keys:
        print("укажите %s или --all" % " | ".join(CHECKS))
        return 2
    rc = 0
    for k in keys:
        b = CHECKS[k]()
        print("%s: %s" % (k.strip("-"), "ok" if not b else "FAIL " + "; ".join(b)))
        rc |= bool(b)
    return int(rc)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
