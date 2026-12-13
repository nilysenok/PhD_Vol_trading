"""AL-SYN-T, тестировщик: общее для тестов листа (S_AL_SPEC разд. 5.3, 5.4, 5.6, 8; GATES_AL Y.G1–Y.G4; GATES_AL_SYN_T).
- `S()` / `C()` — боевые `models_v2.s18.al_syn` / `al_syn_chk` (первым torch, класс № 152);
- `ell_ref` — независимая формула e (разд. 5.4): mean[F*/F − ln(F*/F) − 1], без `r_loss.ell`;
- `t90(R)` — t_{0,95; R−1}; `bounds(x)` — среднее ± t·sd/√R, ddof = 1 (разд. 5.4);
- `parts_ref(F, R)` — ЭТАЛОН допуска по разд. 5.6, считается здесь независимо от кода автора: (а) нижняя граница share_e,new(AL; F) на S-mem ≥ 0,10 ∧ верхняя граница Δe_new(AL − ALP) < 0;
  (а′) то же share на S-int; (в) средние ΔQ_new(AL − ALT), ΔQ_new(ALP − ALT) на S-null в % Q(ALT) ≥ −0,15; admitted = (а) ∧ (а′) ∧ (в);
- `make_F(...)` — плоские числа повторов в формате `al_tune.derive` (ключи `e|efr|q.<ряд>.<old|new>`), доли и разности заданы построением (известный ответ); остальные меры — заведомо другие числа (№ 184);
- `seed_sets` — сиды, запрещённые проверочному набору (разд. 5.3); `reset()` — конец модуля (№ 185).
Допущение об API автора (в отчёте): `al_syn.one((scen, r))` → dict(scen, r, f, bad, wall) как `al_tune.one`; `al_syn.derive(F, R)` → [(ключ, значение, статус)] с ключами `KEYS`; `al_syn.main(argv)`.
Ничего не пишется в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import math
import sys

import numpy as np

import test_s18_al_h as H

GS = {"mem": 0.0027506422160194213, "int": 0.009391501795834312, "weak": 0.0002425164274928741}
KINDS = {"mem": ("AM", "AMT", "AMP"), "int": ("AM", "AMT", "AMP"), "null": ("AM", "AMT", "AMP"), "weak": ("AM", "AMT")}
THR_SHARE, THR_Q = 0.10, -0.15
Q_ALT = 0.2
# ключи строк `al_syn.derive` (допущение; единое место правки при расхождении API)
KEYS = dict(a_lo="Y.mem.new.share_e.lo", a_hi="Y.mem.new.d_AM_AMP_e.hi", a_ok="Y.pass_a", a1_lo="Y.int.new.share_e.lo", a1_ok="Y.pass_a1",
            c_al="Y.null.dq_new_AM_ALT_pct", c_alp="Y.null.dq_new_AMP_ALT_pct", c_ok="Y.pass_v", adm="Y.admitted")


def S():
    return H.real("syn")


def C():
    return H.real("syn_chk")


def t90(R: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.95, R - 1))


def bounds(x) -> tuple:
    x = np.asarray(x, float)
    m, h = float(x.mean()), t90(len(x)) * float(x.std(ddof=1)) / math.sqrt(len(x))
    return m - h, m + h


def ell_ref(fs, f) -> np.ndarray:
    r = np.asarray(fs, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def unit(n: int, k: int = 1) -> np.ndarray:
    """Ряд со средним 0 и с. о. (ddof = 1) ровно 1, не симметричный по повторам."""
    x = np.array([(-1.0) ** i * (1.0 + 0.1 * i) + 0.3 * k * (i % 3) for i in range(n)])
    x -= x.mean()
    return x / x.std(ddof=1)


def make_F(R, sh_mem, sd_mem, sh_int, sd_int, dap=-0.3, sd_dap=0.2, dq_al=0.0, dq_alp=0.0, weak=0.05) -> dict:
    """Построенные доли: на S-mem share_e,new(AL; F)_r = sh_mem + sd_mem·u_r (u — ряд со средним 0 и с. о. 1), то же S-int; Δe_new(AL − ALP)_r = dap·g_mem + sd_dap·g_mem·u'_r (g_mem — разрыв S-mem);
    на S-null ΔQ_new(AL − ALT) = dq_al %, ΔQ_new(ALP − ALT) = dq_alp % (постоянно по повторам; Q(ALT) = Q_ALT). Старая процедура и F_fr — заведомо другие числа (контроль силы)."""
    F, u, v, w = {}, unit(R, 1), unit(R, 2), unit(R, 3)
    for scen in ("mem", "int", "null", "weak"):
        for r in range(R):
            f = {}
            g = GS.get(scen, 0.0)
            sh = {"mem": sh_mem + sd_mem * u[r], "int": sh_int + sd_int * v[r], "weak": weak + 0.01 * w[r], "null": 0.0}[scen]
            for proc in ("old", "new"):
                am = 0.011 + (0.004 if proc == "old" else 0.0) + 0.001 * r / max(R, 1)
                amt = am + (sh * g if proc == "new" else 0.37 * g + 0.002)
                amp = am - (dap + sd_dap * w[r]) * (GS["mem"] if scen == "mem" else 0.0) if (proc == "new" and scen == "mem") else am + 0.0007
                e = {"AM": am, "AMT": amt, "AMP": amp}
                for kind in KINDS[scen]:
                    f["e.%s.%s" % (kind, proc)] = e[kind]
                    f["efr.%s.%s" % (kind, proc)] = e[kind] * 1.9 + 0.003 * (kind == "AMT")
                    f["qfr.%s.%s" % (kind, proc)] = Q_ALT * (1.3 + 0.01 * r) + 0.01 * (kind == "AM")
                    q = Q_ALT * (1.0 + {"AM": dq_al if scen == "null" else 0.3, "AMT": 0.0, "AMP": dq_alp if scen == "null" else -0.2}[kind] / 100.0)
                    f["q.%s.%s" % (kind, proc)] = q if (proc == "new" or scen != "null") else Q_ALT * 1.03
                    if kind == "AMT" and proc == "new":
                        f["q.AMT.new"] = Q_ALT
            f.update({"n1m": 10.0, "n1t": 2.0, "n1c": 1.0})
            for kind in KINDS[scen]:
                f.update({"tf." + kind: 0.2, "chg." + kind: 0.1, "gam_c." + kind: 0.5, "gam_p." + kind: 0.4, "lam_0.1." + kind: 0.3})
            F[(scen, r)] = f
    return F


def parts_ref(F: dict, R: int) -> dict:
    """Эталон допуска (разд. 5.6), независимо от кода автора; все меры — из плоских чисел повторов."""
    rs = range(R)
    sh = lambda s, r: (F[(s, r)]["e.AMT.new"] - F[(s, r)]["e.AM.new"]) / GS[s]
    mem_lo, _ = bounds([sh("mem", r) for r in rs])
    _, dap_hi = bounds([F[("mem", r)]["e.AM.new"] - F[("mem", r)]["e.AMP.new"] for r in rs])
    int_lo, _ = bounds([sh("int", r) for r in rs])
    dq_al = float(np.mean([100.0 * (F[("null", r)]["q.AM.new"] - F[("null", r)]["q.AMT.new"]) / F[("null", r)]["q.AMT.new"] for r in rs]))
    dq_alp = float(np.mean([100.0 * (F[("null", r)]["q.AMP.new"] - F[("null", r)]["q.AMT.new"]) / F[("null", r)]["q.AMT.new"] for r in rs]))
    a, a1, c = mem_lo >= THR_SHARE and dap_hi < 0, int_lo >= THR_SHARE, dq_al >= THR_Q and dq_alp >= THR_Q
    return dict(a_lo=mem_lo, a_hi=dap_hi, a_ok=a, a1_lo=int_lo, a1_ok=a1, c_al=dq_al, c_alp=dq_alp, c_ok=c, adm=a and a1 and c)


def seed_sets() -> dict:
    """Запрещённые проверочному набору серии (разд. 5.3): имя → список энтропий SeedSequence и целых сидов default_rng."""
    out = {"настроечный [..., 270, 1, r]": [[20261114, 270, 1, r] for r in range(16)],
           "К2/AMD [20261113, 268, r]": [[20261113, 268, r] for r in range(32)],
           "TA [20261114, 269, r]": [[20261114, 269, r] for r in range(32)] + [[20261114, 269, 998]],
           "TA проба 9000 + r": [[20261114, 269, 9000 + r] for r in range(32)],
           "IV [20261113, r]": [[20261113, r] for r in range(32)]}
    return out


def noise_of(entropy) -> np.ndarray:
    from models_v2.s18 import iv_syn
    return iv_syn.noise(np.random.default_rng(np.random.SeedSequence(list(entropy))), 2198, "cal")


def collisions(zfun, R: int) -> list:
    """Какие запрещённые серии дают тот же Z, что проверочный набор `zfun(r)`, r < R (независимая сверка по значениям шума, а не по кортежам сидов)."""
    zs = [zfun(r) for r in range(R)]
    bad = []
    for name, ents in seed_sets().items():
        for e in ents:
            z = noise_of(e)
            if any(np.array_equal(z, x) for x in zs):
                bad.append((name, e))
                break
    for r in range(8):
        z = np.random.default_rng(9000 + r)
        z = H.real("world").IS.noise(z, 2198, "cal") if hasattr(H.real("world"), "IS") else None
        if z is not None and any(np.array_equal(z, x) for x in zs):
            bad.append(("TA проба default_rng(9000 + r)", r))
    return bad


def table(rows) -> dict:
    return {k: v for k, v, _ in rows}


def reset() -> None:
    """Конец модуля тестов (№ 185): сторож снят, `pandas.read_parquet` возвращён, кэши миров сброшены."""
    H.restore()
    for n in ("al_world", "amd_world"):
        m = sys.modules.get("models_v2.s18." + n)
        if m is not None and hasattr(m, "_c"):
            m._c.clear()
