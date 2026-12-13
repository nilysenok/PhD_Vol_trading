"""W12-ME: общие помощники тестов (тестов здесь нет). Синтетический мир без реальной цели: календарь с остановкой (два сегмента), RV/J сессий,
таблицы K1 / cfg8 / S-RCK / признаков C-K, согласованные между собой, и `Inp` из боевого `wme_data.build`. Мутанты — копии модулей в scratchpad `w12/me/mut_code/`.
Seeds этого набора — только 74900…74999 (разработка ME)."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/me")
MUT = SCR / "mut_code"
S18 = ROOT / "models_v2/s18"
SEED = 74900


def load_module(path, name):
    """Модуль из файла под своим именем, в sys.modules не регистрируется (изоляция, классы № 43/52)."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sibling_copies():
    """`wme_walk.code_sha` читает wme_data/model/walk из своего каталога — для копий-мутантов кладём рядом честные файлы (в scratchpad)."""
    MUT.mkdir(parents=True, exist_ok=True)
    for n in ("wme_data", "wme_model", "wme_walk"):
        t = MUT / (n + ".py")
        s = (S18 / (n + ".py")).read_bytes()
        if not t.exists() or t.read_bytes() != s:
            t.write_bytes(s)


def mutant(mod: str, old: str, new: str, tag: str, extra: str = ""):
    """Копия `models_v2/s18/<mod>.py` с одной подменой фрагмента (ровно одно вхождение) и необязательным добавлением в конец."""
    return mutant_multi(mod, [(old, new)], tag, extra)


def mutant_multi(mod: str, pairs, tag: str, extra: str = ""):
    """Как `mutant`, но несколько подмен (каждая — ровно одно вхождение)."""
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, "фрагмент мутации не найден ровно один раз: %s/%s: %r" % (mod, tag, old[:50])
        src = src.replace(old, new)
    _sibling_copies()
    p = MUT / ("%s__%s.py" % (mod, tag))
    p.write_text(src + extra, encoding="utf-8")
    return load_module(p, "mut_%s_%s" % (mod, tag))


def make_world(seed: int = SEED, S: int = 960, brk: int = 300) -> SimpleNamespace:
    """Дневной ряд F (даты, pos в сегменте, rv, j), таблицы и `Inp` I. Всё согласовано так, что при θ = 0 ln F = ln F_RCK и ln C = ln cfg8 + ln 𝓜_K."""
    from models_v2.s18 import wme_data as MD
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=S)
    idx = np.arange(S)
    pos = np.where(idx < brk, idx, idx - brk)
    ar, e = np.zeros(S), rng.normal(0.0, 0.35, S)
    for i in range(1, S):
        ar[i] = 0.8 * ar[i - 1] + e[i]
    rv = np.exp(ar)
    j = rv * rng.uniform(0.0, 0.4, S) * (rng.random(S) < 0.6)
    F = SimpleNamespace(dates=dates, pos=pos, rv=rv, j=j, rv_w=rv, rv_m=rv)
    r = np.flatnonzero((pos >= 21) & (idx + 1 < S) & (np.append(pos[1:], -1) == pos + 1))
    n, dd, tp = len(r), dates[r], dates[r + 1]
    s2 = np.array([rv[max(i - 21, i - pos[i]): i + 1].mean() for i in r])
    k1 = pd.DataFrame(dict(d=dd, target_date=tp, sigma2=s2, s2=0.5 * np.ones(n), b_d=rng.uniform(0.1, 0.3, n), b_w=rng.uniform(0.2, 0.4, n), b_m=rng.uniform(0.2, 0.4, n),
                           b_J=rng.uniform(0.0, 0.2, n), cross_seg=np.zeros(n, bool)))
    w = rng.uniform(0.3, 0.7, n)
    lnB = np.log(s2) + rng.normal(0.0, 0.2, n)
    lnc8 = (1 - w) * np.log(s2) + w * lnB + rng.normal(0.0, 0.02, n)
    cfg = pd.DataFrame(dict(d=dd, H=s2, w=w, G=np.zeros(n), ell=np.zeros(n), F=np.exp(lnc8)))
    Hc, Hp = np.exp(lnc8 + rng.normal(0, 0.2, n)), np.exp(lnc8 + rng.normal(0, 0.2, n))
    sc, sp = rng.uniform(0.05, 0.3, n), rng.uniform(0.05, 0.3, n)
    cm, pm = rng.uniform(0.5, 2.0, n), rng.uniform(0.5, 2.0, n)
    feat = pd.DataFrame(dict(Hc=Hc, Hp=Hp, sc=sc, sp=sp, c=cm * np.exp(rng.normal(0, 0.3, n)), c_m=cm, p=pm * np.exp(rng.normal(0, 0.3, n)), p_m=pm), index=dd)
    thr = np.column_stack([rng.uniform(0.3, 1.0, (n, 2)), rng.normal(0, 0.1, (n, 4))])
    ec = thr[:, 0] * (np.log(Hc) - np.log(sc) - lnc8) + thr[:, 2] + thr[:, 4] * np.log(feat["c"] / feat["c_m"])
    ep = thr[:, 1] * (np.log(Hp) - np.log(sp) - lnc8) + thr[:, 3] + thr[:, 5] * np.log(feat["p"] / feat["p_m"])
    lnC = lnc8 + np.log(1 + sc * np.expm1(ec) + sp * np.expm1(ep))
    pi = rng.uniform(0.2, 0.8, n)
    Fr = np.exp((1 - pi) * lnB + pi * lnC)
    rck = pd.DataFrame(dict(d=dd, t_plus=tp, cfg8=np.exp(lnc8), C=np.exp(lnC), F=Fr, pi=pi, beta_gap=np.zeros(n), refit_date=pd.NaT, active=True))
    for k, c in enumerate(MD.TH_R):
        rck[c] = thr[:, k]
    tabs = (k1, cfg, rck, feat)
    return SimpleNamespace(F=F, tabs=tabs, I=MD.build(F, *tabs), n=n, rng_seed=seed)


def slice_inp(I, m: int):
    """Первые m пар (префикс) — копия Inp для проверок «прошлое не знает будущего»."""
    o = SimpleNamespace(**{k: (v[:m] if isinstance(v, np.ndarray) and v.shape[:1] == (len(I.d),) else v) for k, v in vars(I).items()})
    return o


def softmax(a):
    e = np.exp(np.asarray(a, float) - np.max(a))
    return e / e.sum()


def np_filters(a5, a22):
    nb = np.array([5, 5, 5, 7])
    om = softmax(np.asarray(a22) + np.log(nb))
    return softmax(a5), np.repeat(om / nb, nb)


def np_lnf(I, th, var: str, stats=None, sel=None):
    """Независимая numpy-запись ln F по массивам Inp (структурные формулы CARD разд. 2), без torch и без wme_model."""
    sel = np.arange(len(I.d)) if sel is None else np.asarray(sel)
    th = np.asarray(th, float)
    rl, ok, jl = I.rl[sel], I.ok[sel], I.jl[sel]
    if var == "ME1u":
        u = (np.concatenate([np.log(rl[:, :22]), np.log1p(jl)], 1) - stats[0]) / stats[1]
        W, c, v, b = th[:216].reshape(8, 27), th[216:224], th[224:232], th[232]
        dh = b + np.tanh(u @ W.T + c) @ v - I.lnk1[sel]
    else:
        th = np.concatenate([th[:7], np.zeros(12)]) if var == "ME1a" else th
        k5, k22 = np_filters(th[7:12], th[12:16])
        k5_0, k22_0 = np.full(5, 0.2), np.full(22, 1 / 22)
        tap = lambda k: np.stack([rl[:, 22 * m: 22 * m + 22] @ k for m in range(3)], 1)
        mt, mt0 = tap(k22), tap(k22_0)
        e = np.exp(th[16:19] - th[16:19].max()) * ok
        mq = (e / e.sum(1, keepdims=True) * mt).sum(1)
        mw, mw0, mm, mm0, jw = rl[:, :5] @ k5, rl[:, :5] @ k5_0, mt[:, 0], mt0[:, 0], jl @ k5
        d = th[:7]
        dh = (d[0] + d[1] * I.lnrv[sel] + (I.bw[sel] + d[2]) * np.log(mw) - I.bw[sel] * np.log(mw0) + (I.bm[sel] + d[3]) * np.log(mm) - I.bm[sel] * np.log(mm0)
              + d[4] * I.ln1pj[sel] + d[5] * np.log1p(jw) + d[6] * (np.log(mq) - np.log(mm0)))
    t = I.thr[sel]
    mk = lambda l8: np.log(1 + I.sc[sel] * np.expm1(t[:, 0] * (I.lnhc[sel] - np.log(I.sc[sel]) - l8) + t[:, 2] + t[:, 4] * I.zc[sel])
                           + I.sp[sel] * np.expm1(t[:, 1] * (I.lnhp[sel] - np.log(I.sp[sel]) - l8) + t[:, 3] + t[:, 5] * I.zp[sel]))
    dc8 = (1 - I.w[sel]) * dh
    return I.lnf_rck[sel] + I.pi[sel] * (dc8 + mk(I.lnc8[sel] + dc8) - mk(I.lnc8[sel]))


def rand_th(rng, var: str):
    if var == "ME1u":
        return rng.normal(0.0, 0.3, 233)
    return np.concatenate([np.clip(rng.normal(0.0, 0.3, 7), -1, 1), rng.normal(0.0, 1.0, 12)])
