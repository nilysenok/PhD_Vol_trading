"""W6-Q, проверки проверяющего (RISKS.md Q-1…Q-29, MQ1…MQ22): проверки `a_*` на честном коде (здесь) и мутанты (`test_s18_wq_mut.py`).
Только синтетика (реальные календарь, F⁰, состояние K; RV_syn = F⁰·e^ε), seeds 60000+ (не 52000…52999). На реальной RV D_M потерь нет. Подмены — monkeypatch; дерево и ADMIT.json не правятся.
Не покрыто (кода ещё нет): MQ18–MQ22 (оценка, отчёт, Холм) — стадия 3 после написания `wq_eval`/`wq_doc`."""
from __future__ import annotations

import ast
import hashlib
import json
import re

import numpy as np
import pytest

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import w1_guard as GU
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wk_walk as WK
from models_v2.s18 import wp_syn as S
from models_v2.s18 import wp_walk as W
from models_v2.s18 import wq_chk as CH
from models_v2.s18 import wq_model as QM
from models_v2.s18 import wq_walk as QW

ROOT = WKD.ROOT
QD = ROOT / "docs/otchety/harj_struct/W6/Q"
_C: dict = {}


def D():
    if "D" not in _C:
        _C["D"] = WK.load(st=WKD.load(WKD.OUT))
    return _C["D"]


def world(kind, seed=60001):
    d = D()
    return KS.with_rv(d, KS.null(d, seed) if kind == "null" else S.quadw(d, seed))


def lnA_of(parts, n):
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def months(d):
    if "mo" not in _C:
        x, mask, Z, mo = d["x"], d["masks"]["main"], d["Z"]["main"], []
        pos = YA.month_starts(x["d"])
        for a, b in zip(pos, pos[1:] + [len(x)]):
            P = np.asarray(RL.pool_of("CK", None, x, a), int)
            if len(P) < RW.MIN_POOL:
                continue
            T, R = P[~mask[P]], np.arange(a, b)
            R = R[~mask[R]]
            mu, sd = Z[T].mean(0), Z[T].std(0, ddof=1)
            zt, zr = (np.clip((Z[i] - mu) / sd, -4, 4) for i in (T, R))
            mo.append(dict(T=T, R=R, zt=zt, zr=zr, sq=(zt ** 2).std(0, ddof=1)))
        _C["mo"] = mo
    return _C["mo"]


def own_X(m, quad):
    one = lambda n: np.ones((n, 1))  # noqa: E731
    T, R = [one(len(m["zt"])), m["zt"]], [one(len(m["zr"])), m["zr"]]
    if quad:
        T.append(m["zt"] ** 2 / m["sq"])
        R.append(m["zr"] ** 2 / m["sq"])
    return np.hstack(T), np.hstack(R)


def own_newton(X, U, lam):
    th = np.zeros(X.shape[1])
    th[0] = np.log(U.mean())
    f = lambda t: np.mean(U * np.exp(-X @ t) + X @ t) + lam @ (t * t)  # noqa: E731
    for _ in range(200):
        q = U * np.exp(-X @ th)
        g = X.T @ (1 - q) / len(U) + 2 * lam * th
        if np.abs(g).max() < 1e-12:
            break
        st = np.linalg.solve((X * q[:, None]).T @ X / len(U) + np.diag(2 * lam), g)
        t, f0 = 1.0, f(th)
        while f(th - t * st) > f0 and t > 1e-12:
            t /= 2
        th -= t * st
    return th


def own_lnA(d, U, quad, lL, lQ, ln):
    out = np.zeros(len(U))
    for m in months(d):
        X, XR = own_X(m, quad)
        lam = np.r_[0.0, np.full(3, lL), np.full(3, lQ)][: X.shape[1]]
        th = np.linalg.solve(X.T @ X / len(X) + np.diag(2 * lam), X.T @ np.log(U[m["T"]]) / len(X)) if ln else own_newton(X, U[m["T"]], lam)
        h = X @ th
        out[m["R"]] = np.log(np.mean(U[m["T"]] * np.exp(-h))) + np.clip(XR @ th, h.min(), h.max())
    return out


def a_penalty():
    """MQ6: вектор штрафа, условие первого порядка Q1 (свободный член без штрафа, градиент штрафа 2λθ), Q2 — точное сжатие 1/(1+2λ) на ортонормальной матрице."""
    exp7, exp4 = np.r_[0, [0.25] * 3, [0.5] * 3], np.r_[0, [0.25] * 3]
    assert np.array_equal(QM.lam_vec(0.25, 0.5, 7), exp7) and np.array_equal(QM.lam_vec(0.25, np.inf, 4), exp4), "вектор штрафа"
    rng = np.random.default_rng(60)
    n = 400
    X = np.hstack([np.ones((n, 1)), rng.standard_normal((n, 6))])
    U = np.exp(rng.normal(-0.125, 0.5, n) + 0.1 * X[:, 1])
    th = QM.fit_point(X, U, QM.lam_vec(0.25, 0.5, 7))
    g = X.T @ (1 - U * np.exp(-X @ th)) / n + 2 * exp7 * th
    assert np.abs(g).max() < 1e-9, "условие первого порядка Q1 с Λ = diag(0, λ_L, λ_Q)"
    Qm, _ = np.linalg.qr(np.hstack([np.ones((n, 1)), rng.standard_normal((n, 6))]))
    Xo = Qm * np.sqrt(n) * np.sign(Qm[0, 0])
    e = rng.standard_normal(n)
    b = QM.fit_ln(Xo, e, QM.lam_vec(0.25, 0.5, 7))
    assert np.allclose(b, (Xo.T @ e / n) / (1 + 2 * exp7), atol=1e-12), "Q2: сжатие 1/(1 + 2λ) по столбцам, уровень без штрафа"


def a_sigma_path():
    """Вложение пути P2: fit_ln_sigma (штраф λ·σ̂²) = W5 `fit_dist2` с σ const."""
    from models_v2.s18 import wp_model as PM
    rng = np.random.default_rng(61)
    X = np.hstack([np.ones((300, 1)), rng.standard_normal((300, 6))])
    e = 0.1 * X[:, 1] + 0.3 * rng.standard_normal(300)
    b0 = PM.fit_dist2(X, X[:, :1], e)[0]
    assert np.abs(QM.fit_ln_sigma(X, e, 1e-3) - b0).max() < 1e-5


def a_design():
    """MQ7/Q-8: матрица первого активного месяца в `walk` = собственный построитель (z̃ по T, z̃²/sd_T(z̃²) по T для T и R)."""
    got = []

    class Stop(Exception):
        pass

    orig = QM.fit_point

    def cap(X, U, lam):
        got.append(X.copy())
        raise Stop
    QM.fit_point = cap
    try:
        QW.walk(world("null"), "wq1")
    except Stop:
        pass
    finally:
        QM.fit_point = orig
    assert got and np.allclose(got[0], own_X(months(D())[0], True)[0], atol=1e-12, rtol=0), "матрица T"


def a_ref(kind):
    """MQ6/MQ10: lnA боевого `walk` = своя подгонка (Ньютон / гребень ln U), калибровка и обрезка."""
    Ds = world(kind)
    U, n = Ds["rv"] / Ds["F0"], len(Ds["F0"])
    for var, quad, lQ, ln in (("wq1", True, 0.5, False), ("wq2", True, 0.5, True), ("wq1l", False, np.inf, False)):
        d = np.abs(lnA_of(QW.walk(Ds, var), n) - own_lnA(Ds, U, quad, 0.25, lQ, ln)).max()
        assert d < 1e-8, "%s: расхождение с независимой подгонкой %.2e" % (var, d)


def a_nest():
    """MQ8: λ_Q = 1e12 → путь без квадратов ≤ 1e-8; λ = 1e-3 → W5-P1s, W3-K1a, W5-P2 ≤ 1e-5; T, XT, XR Q1L = K1a; Q ≠ без квадратов на квадратичном мире."""
    for kind in ("null", "quad"):
        Ds = world(kind)
        n, ln = len(Ds["F0"]), lambda p, v: lnA_of(p.walk(Ds, v), n)  # noqa: E731
        assert np.abs(ln(QW, "q1big") - ln(QW, "wq1l")).max() < 1e-8 and np.abs(ln(QW, "q2big") - ln(QW, "q2l")).max() < 1e-8, "λ_Q → ∞"
        for chk, mod, var in (("p1s", W, "wp1s"), ("k1a", WK, "wk1a"), ("q2p2", W, "wp2")):
            assert np.abs(ln(QW, chk) - ln(mod, var)).max() < 1e-5, "%s → %s" % (chk, var)
        assert all(r1["sha"] == r2["sha"] for (_, _, r1), (_, _, r2) in zip(QW.walk(Ds, "wq1l"), WK.walk(Ds, "wk1a"))), "T, XT, XR"
    Dq = world("quad")
    for v, l_ in (("wq1", "wq1l"), ("wq2", "q2l")):
        assert np.abs(lnA_of(QW.walk(Dq, v), len(Dq["F0"])) - lnA_of(QW.walk(Dq, l_), len(Dq["F0"]))).max() > 0.01, "вложение слепо"


def a_pit():
    """MQ2/MQ21: на боевом `walk` порча будущего (RV t⁺ > d*, F⁰, z d > d*) не меняет lnA ≤ d* побитно; порча пары пула меняет; «закрыто + 1» отказан."""
    Ds, rng = world("quad"), np.random.default_rng(62)
    n = len(Ds["F0"])
    base = {v: lnA_of(QW.walk(Ds, v), n) for v in ("wq1", "wq2")}
    for i in (900, 1400, 2000):
        ds, C = Ds["d"][i], dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        for v in base:
            assert lnA_of(QW.walk(C, v), n)[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча после d* меняет прогноз ≤ d*" % v
        a = max(p for p in YA.month_starts(Ds["x"]["d"]) if p <= i)
        P = RL.pool_of("CK", None, Ds["x"], a)
        C2 = dict(Ds, rv=Ds["rv"].copy())
        C2["rv"][int(P[np.argmax(Ds["tp"][P])])] *= 50.0
        for v in base:
            assert lnA_of(QW.walk(C2, v), n)[a: i + 1].tobytes() != base[v][a: i + 1].tobytes(), "%s: порча пары пула не меняет прогноз" % v
    plus = lambda a: np.append(RL.pool_of("CK", None, Ds["x"], a), a)  # noqa: E731
    for v in base:
        with pytest.raises(SystemExit):
            QW.walk(Ds, v, plus)


def a_shift(d=None):
    """MQ16: Q1e — источник позиция − 252 сессии склада, без переноса и сдвига 0/251/253; маска K1e; подгонка и λ как у Q1."""
    d = d or D()
    lag = np.searchsorted(d["sdates"], d["d"]) - d["src"]
    assert (d["src"] >= 0).all() and (d["src"] < d["pos"]).all() and (lag == WK.SHIFT).all() and WK.SHIFT == 252, "сдвиг ровно 252"
    assert int(d["masks"]["shift"].sum()) == 22, "маска K1e"
    v1, ve = QW.VARS["wq1"], QW.VARS["wq1e"]
    assert ve["z"] == "shift" and all(ve[k] == v1[k] for k in ("fit", "quad", "lam")), "Q1e ≠ Q1 кроме состояния"


def a_nz(lam_override=None):
    """MQ5: «не обнуление» (A-NZ) на 8 своих реализациях квадратичного мира: доля разрыва «без квадратов → оракул», закрытая квадратами, ≥ 0,40 (и лучше F⁰)."""
    d = D()
    orc = S.oracle(d, S.G_Q)
    for v, l_ in (("wq1", "wq1l"), ("wq2", "q2l")):
        q0, qo, qv, ql_ = [], [], [], []
        for sd in range(60100, 60108):
            Ds = KS.with_rv(d, S.quadw(d, sd))
            r = QW.walk(Ds, v)
            act = np.concatenate([np.arange(a, b)[~Ds["masks"]["main"][a:b]] for a, b, x in r if x["active"]])
            f = lambda var: np.exp(lnA_of(QW.walk(Ds, var), len(Ds["F0"])))[act] * Ds["F0"][act]  # noqa: E731
            q = lambda F: KS.qlike(Ds["rv"][act], F)  # noqa: E731
            q0.append(q(Ds["F0"][act]))
            qo.append(q(orc[act]))
            qv.append(q(f(v)))
            ql_.append(q(f(l_)))
        share = (np.mean(ql_) - np.mean(qv)) / (np.mean(ql_) - np.mean(qo))
        assert share >= CH.NZ_MIN and np.mean(qv) < np.mean(q0), "%s: A-NZ доля %.3f" % (v, share)


def a_consts():
    """MQ4/MQ11/MQ13: порог B8 и условия не менялись; seeds допуска — 52000…52049 / 52100…52119 / 52200…52209 / 52300…52309, 5 в B8, не пересекаются с видимыми."""
    assert (CH.B8_MAX, CH.NZ_MIN, CH.TOL_PREV, CH.TOL_BIG, CH.N_B8, QM.LAM_L, QM.LAM_Q) == (0.50, 0.40, 1e-5, 1e-8, 5, 0.25, 0.5)
    c = CH.CFG["admit"]
    assert [(v[0], v[-1], len(v)) for v in c.values()] == [(52000, 52049, 50), (52100, 52119, 20), (52200, 52209, 10), (52300, 52309, 10)]
    seen = set(range(1000, 1050)) | set(range(1100, 1110)) | set(range(2000, 2500)) | set(range(6000, 6050)) | {0, 1, 99} | set(range(10, 15)) | set(range(20, 25)) | set(range(30, 35)) | set(range(40, 45)) | set(range(7000, 7500))
    assert not (set().union(*map(set, c.values())) & seen)


def a_reg(card=None, reg=None):
    """Q-27/Q-24: ≤ 4 строк, id = VARS, sha карточки в REG; пометка «после просмотра» в карточке и REG."""
    card = card if card is not None else (QD / "CARD.md").read_bytes()
    reg = reg or json.loads((QD / "REG.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in reg["rows"]] == [v["id"] for v in QW.VARS.values()] and len(reg["rows"]) <= 4
    assert reg["card_sha256"] == hashlib.sha256(card).hexdigest()
    assert "не независимое подтверждение" in card.decode("utf-8") and "не независимое подтверждение" in reg["note"]


W2 = "models_v2/s18/w1_reg_w2.py"
GUARD = "models_v2/s18/w1_guard.py"
# W12-INFRA (17.11): идентификаторы команд из двух букв. Единственные допустимые правки замороженных файлов сверх строки волны — эти точные пары (старое, новое);
# `undo_patches` возвращает прежний текст, sha которого обязан совпасть с ADMIT.json. Любая иная правка — красный.
PATCHES = {
    W2: [('LATER_TEAMS = tuple("".join(t for w, t in WAVE_TEAMS.items() if w != "W2"))', 'LATER_TEAMS = tuple(i for w, t in WAVE_TEAMS.items() if w != "W2" for i in tuple(t))'),
         ('if team in t), "W0")', 'if team in tuple(t)), "W0")'),
         ('wave = next(w for w, t in WAVE_TEAMS.items() if team in t)', 'wave = next(w for w, t in WAVE_TEAMS.items() if team in tuple(t))'),
         # W14-INFRA (19.11): волна W14 (IT) строится над W12, потому что W13 (GT) не зарегистрирован (допуск не пройден); база W14 = N плана W13. Три точные пары (старое, новое), как W12-INFRA.
         ('PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}      # ключи предыдущей волны — база (план N: все (n, n_wide) = (base_n, base_nw))',
          'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}      # ключи предыдущей волны — база (план N: все (n, n_wide) = (base_n, base_nw))\n'
          'SKIPPED = {"W14": "W13"}      # волна → предыдущая волна без регистрации (GT, допуск не пройден): база = N её плана, ключи базы — волны до неё\n'
          'DOCS_IN_ROOT = ("W14",)      # документы команды лежат в docs/otchety/harj_struct/<ID>/ (IT/), а не в <волна>/<ID>/; план и результаты — в <волна>/'),
         ('    return tuple(WAVE_TEAMS[wave]), d, ROOT / "data/regen/harj_struct" / wave, d / ("%s_STAT_PLAN.md" % wave)',
          '    return tuple(WAVE_TEAMS[wave]), (d.parent if wave in DOCS_IN_ROOT else d), ROOT / "data/regen/harj_struct" / wave, d / ("%s_STAT_PLAN.md" % wave)'),
         ('    own = "S.%s." % wave\n'
          '    prev = [k for a, k in cp.items() if a.startswith(PREV[wave]) and a.endswith(".registered") and isinstance(k, dict)]       # база волны (план W2 разд. 5 п. 2)\n'
          '    if not prev or any((k.get("n"), k.get("n_wide")) != (nb, wb) for k in prev) or any(',
          '    own, pv, exp = "S.%s." % wave, PREV[wave], (nb, wb)\n'
          '    if wave in SKIPPED and not any(a.startswith(pv) and a.endswith(".registered") for a in cp):      # W14: GT не зарегистрирован (допуск не пройден; N его плана не вычитается, W1 разд. 5, W12 RK)\n'
          '        sk = SKIPPED[wave]\n'
          '        n_s, nb_s, nw_s, wb_s = plan_n(wave=sk)[:4]\n'
          '        if (nb, wb) != (n_s, nw_s):\n'
          '            raise SystemExit("база %s: %d / %d ≠ N плана %s %d / %d, у которой нет ключей — регистрация отказана" % (wave, nb, wb, sk, n_s, nw_s))\n'
          '        pv, exp = PREV[sk], (nb_s, wb_s)      # ключи базы — предыдущей зарегистрированной волны (W12), их N = база плана пропущенной волны\n'
          '    prev = [k for a, k in cp.items() if a.startswith(pv) and a.endswith(".registered") and isinstance(k, dict)]       # база волны (план W2 разд. 5 п. 2)\n'
          '    if not prev or any((k.get("n"), k.get("n_wide")) != exp for k in prev) or any('),
         ('(PREV[wave], nb, wb))', '(pv, exp[0], exp[1]))')],
    GUARD: [('w = next((w for w, t in WAVE_TEAMS.items() if x in t), None)', 'w = next((w for w, t in WAVE_TEAMS.items() if x in tuple(t)), None)'),
            ('if re.fullmatch(r"w[%s]_.*" % next((t for t in WAVE_TEAMS.values() if x in t), "ABCDEF").lower(), m) and m[1] != x.lower()]',
             'if any(m.startswith("w%s_" % o.lower()) for o in next((tuple(t) for t in WAVE_TEAMS.values() if x in tuple(t)), tuple("ABCDEF")) if o != x)]')],
}
TABLE_VALUE = r'(?:"[A-Za-z]+"|\(\s*"[A-Za-z]+"(?:\s*,\s*"[A-Za-z]+")*\s*,?\s*\))'      # значение волны: строка букв или кортеж идентификаторов (с W12; с W13 — кортеж из одного элемента с запятой `("GT",)`)


PATCHES_W14 = {W2: PATCHES[W2][3:]}      # W14-INFRA (четыре пары: SKIPPED + DOCS_IN_ROOT, тело `w2_n` — две пары, `wave_cfg`) — отдельная группа: допуски W12 (AG, ME, RK) зафиксированы с W12-патчами, но без W14-патчей; допуски до W12 — без тех и других
PATCHES[W2] = PATCHES[W2][:3]


def undo_patches(raw: bytes, f: str, table=None) -> bytes:
    s = raw.decode("utf-8")
    for old, new in (PATCHES if table is None else table).get(f, ()):
        if s.count(new) == 1:
            s = s.replace(new, old)
    return s.encode("utf-8")


def strip_later_waves(raw: bytes, pad: int, lo: int = 7) -> bytes:
    """Ж-283 (класс B): строка `WAVE_TEAMS = {…}` без подстрок `, "Wk": "<буквы>"` / `, "Wk": ("<id>", …)` для k ≥ lo (lo ≥ 7; по умолчанию 7); перед комментарием той же строки ровно `pad` пробелов (выравнивание); прочие строки — как есть."""
    out = []
    for ln in raw.decode("utf-8").splitlines(keepends=True):
        if ln.startswith("WAVE_TEAMS = "):
            ln = re.sub(r',\s*"W(\d+)":\s*' + TABLE_VALUE, lambda m: "" if int(m.group(1)) >= lo else m.group(0), ln)
            ln = re.sub(r"\}\s+#", "}" + " " * pad + "#", ln)
        out.append(ln)
    return "".join(out).encode("utf-8")


def frozen_w2_ok(raw: bytes, want: str) -> bool:
    """Допуск, снятый при уже подключённых волнах W7…W(lo−1) (ADMIT.json W8/T зафиксирован с W8), не ломается строкой следующей волны: пробуем срезы с lo = 7…15 (W14 подключена; W15 — следующая),
    с откатом точных патчей W12-INFRA (`PATCHES`) и без него."""
    r14 = undo_patches(raw, W2, PATCHES_W14)      # без патчей W14 (допуски W12 AG/ME/RK) и затем без патчей W12 (допуски W6…W11)
    for r in (raw, r14, undo_patches(r14, W2)):
        if hashlib.sha256(r).hexdigest() == want or any(hashlib.sha256(strip_later_waves(r, k, lo)).hexdigest() == want for k in range(1, 9) for lo in range(7, 16)):
            return True
    return False


def frozen_ok(f: str, raw: bytes, want: str) -> bool:
    """Замороженный файл допуска: `w1_reg_w2.py` — `frozen_w2_ok`; `w1_guard.py` — sha до или после отката патча W12-INFRA; прочие — только точное совпадение."""
    if f == W2:
        return frozen_w2_ok(raw, want)
    return hashlib.sha256(raw).hexdigest() == want or (f in PATCHES and hashlib.sha256(undo_patches(raw, f)).hexdigest() == want)


def a_frozen(rec=None, texts=None):
    """ADMIT.json: допуск пройден; sha файлов и замыкания = текущие (код и документы после допуска не менялись).
    Исключение (Ж-283, класс B): `w1_reg_w2.py` — допустима строка волны Wk, k ≥ 7, в `WAVE_TEAMS`; после её удаления sha обязан совпасть с ADMIT.json. `texts` — подмена содержимого файлов (для мутантов)."""
    rec = rec or json.loads((QD / "ADMIT.json").read_text(encoding="utf-8"))
    assert rec["admitted"] is True and rec["read_only"] is True

    def cur_sha(f):
        raw = (texts or {}).get(f)
        raw = (ROOT / f).read_bytes() if raw is None else raw
        want = {**rec["sha256"]["files"], **rec["sha256"]["closure"]}[f]
        return want if frozen_ok(f, raw, want) else hashlib.sha256(raw).hexdigest()
    cur = {f: cur_sha(f) for f in list(rec["sha256"]["files"]) + list(rec["sha256"]["closure"])}
    reg = "docs/otchety/harj_struct/W6/Q/REG.json"      # REG.json — отдельно: a_reg_marking (разрешена только разметка оценщика, Ж-282 класс B)
    bad = [f for part in ("files", "closure") for f, h in rec["sha256"][part].items() if f != reg and cur[f] != h]
    assert not bad, "изменено после допуска: %s" % bad


REG_BASE, REG_VS = "02d106ce", ["S-RCK", "W5-P2", "K2", "K3", "W5-P1", "W4-O1a", "W1-A", "S-RCD"]


def a_reg_marking(cur=None, base=None):
    """REG.json = версия фиксации 2 (`git show 02d106ce`, sha в ADMIT.json) с единственными расхождениями: role W6-Q1L abl → ctrl и поле vs у W6-Q2 с объявленным списком."""
    import subprocess
    cur = cur or json.loads((QD / "REG.json").read_text(encoding="utf-8"))
    if base is None:
        raw = subprocess.run(["git", "show", "%s:docs/otchety/harj_struct/W6/Q/REG.json" % REG_BASE], cwd=ROOT, capture_output=True, check=True).stdout
        assert hashlib.sha256(raw).hexdigest() == json.loads((QD / "ADMIT.json").read_text(encoding="utf-8"))["sha256"]["files"]["docs/otchety/harj_struct/W6/Q/REG.json"]
        base = json.loads(raw.decode("utf-8"))
    exp = json.loads(json.dumps(base))
    for r in exp["rows"]:
        if r["id"] == "W6-Q1L":
            assert r["role"] == "abl"
            r["role"] = "ctrl"
        if r["id"] == "W6-Q2":
            assert "vs" not in r
            r["vs"] = REG_VS
    assert cur == exp, "REG.json отличается от версии допуска не только разметкой"


def a_admit(fn, tmp):
    """MQ12: замок до первого расчёта; исключение оставляет замок; повторный запуск — отказ до расчёта; существующий результат не переписывается."""
    calls, cfg, orig = [], dict(null=tuple(range(60200, 60205))), CH._pre
    CH._pre = lambda: (calls.append(1), (_ for _ in ()).throw(SystemExit("сбой")))[1]
    try:
        out, lock = tmp / "A.json", tmp / "A.lock"
        with pytest.raises(SystemExit):
            fn(cfg, out, lock)
        assert lock.exists() and not out.exists() and len(calls) == 1, "замок не до расчёта или не оставлен"
        with pytest.raises(SystemExit):
            fn(cfg, out, lock)
        assert len(calls) == 1, "повтор запустил расчёт"
        out2, lock2 = tmp / "B.json", tmp / "B.lock"
        out2.write_text("исходное", encoding="utf-8")
        with pytest.raises(SystemExit):
            fn(cfg, out2, lock2)
        assert out2.read_text(encoding="utf-8") == "исходное" and not lock2.exists() and len(calls) == 1, "результат переписан или расчёт запущен"
    finally:
        CH._pre = orig


def a_isolation(src=None):
    """Q-22/MQ20: wq_model — только numpy (нет чтения данных); скан изоляции `team_scan(Q)` пуст."""
    src = src if src is not None else (ROOT / "models_v2/s18/wq_model.py").read_text(encoding="utf-8")
    mods = {a.name.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"numpy", "__future__"}, mods
    assert not GU.team_scan("Q")


@pytest.mark.parametrize("fn", [a_penalty, a_sigma_path, a_design, a_nest, a_pit, a_shift, a_nz, a_consts, a_reg, a_frozen, a_reg_marking, a_isolation], ids=lambda f: f.__name__)
def test_honest(fn):
    fn()


@pytest.mark.parametrize("kind", ["null", "quad"])
def test_honest_ref(kind):
    a_ref(kind)


def test_honest_admit(tmp_path):
    a_admit(CH.admit, tmp_path)


def test_real_admit_refused_and_unchanged():
    h0 = hashlib.sha256(CH.ADMIT.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        CH.admit(CH.CFG["admit"], CH.ADMIT, CH.LOCK)
    assert hashlib.sha256(CH.ADMIT.read_bytes()).hexdigest() == h0 and CH.LOCK.exists()
