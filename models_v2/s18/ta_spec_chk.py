"""TA-SPEC (Ж-269): проверка согласованности `TA_AUDIT.md`, `S_TA_SPEC.md`, `GATES_TA.md` до счёта. ТОЛЬКО ЧТЕНИЕ.
Ничего не обучает, прогнозов S-TA и метрик не считает, RV не читает; CHECKPOINT и реестр — чтение; данные — только sha256 файлов.
Режимы: --sha (таблица входов), --pre (префикс TA свободен, база N), --rows (4 строки реестра, N), --mut (TA-M1…TA-M18 с гейтом из GATES_TA.md),
--gates (у каждого гейта CHECK/EXPECT/EVIDENCE, счётчик реестра), --cites (ссылки файл:строка существуют), --audit (разделы аудита, вердикт, ближайший проверенный),
--formula (эталон рекурсии `ta_pass_ref`: a ≡ 1 ⇒ `de_e1_state.run` побитно на синтетике; известный ответ на 3 парах; ловушка 1 − (1 − α)¹ ≠ α), --all (всё + sha256 каталогов до и после).
Эталон `ta_pass_ref` / `ta_run_ref` — однозначное прочтение `TA_AUDIT.md` разд. 1.2 и 2, `S_TA_SPEC.md` разд. 2 для листа TA-CORE (C.G3 сверяет с ним).
Запуск: `python3 -W ignore -m models_v2.s18.ta_spec_chk --all`."""
from __future__ import annotations

import bisect
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HS = ROOT / "docs/otchety/harj_struct"
SPEC, AUDIT, GTA = HS / "S_TA_SPEC.md", HS / "TA_AUDIT.md", HS / "GATES_TA.md"
TRIALS, CKPT = ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
IDS = {"S-TA": 0, "S-TAC": 0, "S-TAX": 1, "S-TAP": 0}
OWN = {"docs/otchety/harj_struct/S_TA_SPEC.md", "docs/otchety/harj_struct/TA_AUDIT.md", "docs/otchety/harj_struct/GATES_TA.md",
       "docs/otchety/harj_struct/GATES_TA_SPEC.md", "models_v2/s18/ta_spec_chk.py"}
N_BASE, NW_BASE = 873, 3451        # S.AM.registered — максимум на 14.11.2026 09:01
GRID, VAL, A_DEF, EPS = (0.01, 0.02, 0.05), 126, 0.02, 1e-12


def txt(p: Path) -> str:
    return p.read_text(encoding="utf-8")


# ---------- эталон рекурсии (TA_AUDIT.md разд. 1.2, 2; S_TA_SPEC.md разд. 2) ----------

def _ql(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def alpha_eff(a: float, m: float) -> float:
    """α_eff = α при m = 1 (ветка: 1 − (1 − α)¹ ≠ α в плавающей точке), иначе 1 − (1 − α)^m."""
    return a if m == 1.0 else 1.0 - (1.0 - a) ** m


def ta_pass_ref(qc, qm, s, d, tp, alpha_day, mult=None):
    """Один проход: пара j входит в день i, впервые когда t⁺_j ≤ d_i; η_i = 1/медиана {ℓ(C), ℓ(M)} вошедших пар; lg_k −= η_i·(qc_j − qm_j);
    lg_k ← logit((1 − α_eff)·σ(lg_k) + α_eff/2), α_eff = alpha_eff(α_k дня i, mult(i, j)); mult = None ⇒ исходный X1. -> π по состояниям (n, 2)."""
    from scipy.special import expit, logit
    n = len(qc)
    order = np.argsort(np.asarray(tp), kind="stable")
    lg, pool, ptr, eta = [0.0, 0.0], [], 0, np.nan
    pis = np.empty((n, 2))
    for i in range(n):
        new = []
        while ptr < n and tp[order[ptr]] <= d[i]:
            new.append(int(order[ptr]))
            ptr += 1
        for j in new:
            bisect.insort(pool, qc[j])
            bisect.insort(pool, qm[j])
        if pool:
            eta = 1.0 / max(0.5 * (pool[len(pool) // 2] + pool[(len(pool) - 1) // 2]), EPS)
        al = alpha_day(i)
        for j in new:
            k = int(s[j])
            lg[k] -= (eta if np.isfinite(eta) else 0.0) * (qc[j] - qm[j])
            a = al[k] if mult is None else alpha_eff(al[k], mult(i, j))
            lg[k] = float(logit((1.0 - a) * expit(lg[k]) + a / 2.0))
        pis[i] = expit(lg)
    return pis


def ta_run_ref(rv, M, C, s, d, tp, mult=None) -> dict:
    """Выбор α как X1 (`de_e1_state.run`): проходы по сетке с тем же правилом α_eff, помесячный argmin по последним VAL закрытым парам состояния."""
    import pandas as pd

    from models_v2.s11.v4_ntp_state import combine
    n, s = len(rv), np.asarray(s, int)
    qc, qm = _ql(rv, C), _ql(rv, M)
    loss = {a: _ql(rv, combine(M, C, ta_pass_ref(qc, qm, s, d, tp, lambda i, a=a: (a, a), mult)[np.arange(n), s])) for a in GRID}
    order = np.argsort(np.asarray(tp), kind="stable")
    cur, month, al = [A_DEF, A_DEF], [None], np.empty((n, 2))

    def alpha_day(i):
        t = pd.Timestamp(d[i])
        if (t.year, t.month) != month[0]:
            month[0] = (t.year, t.month)
            for k in (0, 1):
                js = [j for j in order if s[j] == k and tp[j] <= d[i]][-VAL:]
                cur[k] = A_DEF if not js else GRID[int(np.argmin([float(np.mean(loss[a][js])) for a in GRID]))]
        al[i] = cur
        return tuple(cur)

    p = ta_pass_ref(qc, qm, s, d, tp, alpha_day, mult)
    return dict(pi=p[np.arange(n), s], a0=al[:, 0], a1=al[:, 1])


def _synth(n: int = 260, seed: int = 0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2019-01-01", periods=n + 1).values
    tp, d = d[1:], d[:-1]
    M = np.exp(rng.normal(-8.0, 0.4, n))
    C = M * np.exp(rng.normal(0.0, 0.15, n))
    rv = M * np.exp(rng.normal(0.0, 0.6, n))
    s = (rng.random(n) < 0.2).astype(int)
    return rv, M, C, s, d, tp, np.clip(np.exp(rng.normal(0.0, 0.5, n)), 0.25, 4.0)


def chk_formula() -> list:
    from scipy.special import expit, logit

    from models_v2.s15 import de_e1_state as E1
    bad = []
    rv, M, C, s, d, tp, a = _synth()
    ref = E1.run(rv, M, C, s, d, tp)
    one = ta_run_ref(rv, M, C, s, d, tp, mult=lambda i, j: 1.0)
    none = ta_run_ref(rv, M, C, s, d, tp)
    for nm, r in (("a ≡ 1", one), ("mult = None", none)):
        if not (np.array_equal(r["pi"], ref["pi"]) and np.array_equal(r["a0"], ref["a0"]) and np.array_equal(r["a1"], ref["a1"])):
            bad.append("эталон (%s) ≠ de_e1_state.run побитно" % nm)
    ta = ta_run_ref(rv, M, C, s, d, tp, mult=lambda i, j: a[j])
    if np.array_equal(ta["pi"], ref["pi"]):
        bad.append("TA с активностью совпал с X1 — активность не действует")
    trap = [a_ for a_ in GRID if 1.0 - (1.0 - a_) ** 1.0 == a_]
    if trap:
        bad.append("ловушка не воспроизводится: 1 − (1 − α)¹ = α для %s" % trap)
    # известный ответ: 3 пары, все в состоянии 0, α = 0,05, a = (2, 0,5); вход пар 0 и 1 в дни 1 и 2
    qc, qm = np.array([0.3, 0.1, 0.2]), np.array([0.1, 0.2, 0.2])
    dd = np.array([0, 1, 2], "datetime64[D]")
    tt = np.array([1, 2, 3], "datetime64[D]")
    p = ta_pass_ref(qc, qm, np.zeros(3, int), dd, tt, lambda i: (0.05, 0.05), mult=lambda i, j: (2.0, 0.5)[j])
    eta1 = 1.0 / (0.5 * (0.1 + 0.3))                       # пул {0,3; 0,1}
    l1 = -eta1 * (0.3 - 0.1)
    a1 = 1.0 - 0.95 ** 2.0
    l1 = float(logit((1 - a1) * expit(l1) + a1 / 2))
    eta2 = 1.0 / (0.5 * (0.1 + 0.2))                       # пул {0,1; 0,1; 0,2; 0,3}: медиана (0,1 + 0,2)/2
    l2 = l1 - eta2 * (0.1 - 0.2)
    a2 = 1.0 - 0.95 ** 0.5
    l2 = float(logit((1 - a2) * expit(l2) + a2 / 2))
    want = np.array([0.5, float(expit(l1)), float(expit(l2))])
    if not (np.max(np.abs(p[:, 0] - want)) <= 1e-15 and np.all(p[:, 1] == 0.5)):
        bad.append("известный ответ: %r ≠ %r" % (p[:, 0], want))
    print("формула: эталон при a ≡ 1 = de_e1_state.run побитно (n = %d, синтетика); TA ≠ X1; ловушка 1 − (1 − α)¹ ≠ α для всей сетки; 3 пары → π = %s"
          % (len(rv), np.round(want, 6).tolist()))
    return bad


# ---------- согласованность документов ----------

def chk_sha() -> list:
    bad, n = [], 0
    for f, h in re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{16}) \|$", txt(SPEC), re.M):
        n += 1
        got = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]
        if got != h:
            bad.append("%s: %s ≠ %s" % (f, got, h))
    print("sha входов: %d строк" % n)
    return bad + ([] if n >= 22 else ["таблица входов: %d < 22" % n])


def _ckpt() -> dict:
    return json.loads(txt(CKPT))


def chk_pre() -> list:
    bad = []
    for pat in ("docs/otchety/harj_struct/S_TA_*", "docs/otchety/harj_struct/TA_*", "docs/otchety/harj_struct/GATES_TA*", "models_v2/s18/ta_*.py", "tests/test_s18_ta_*.py"):
        bad += ["занято: " + str(p.relative_to(ROOT)) for p in ROOT.glob(pat) if str(p.relative_to(ROOT)) not in OWN]
    bad += ["занято: data/regen/harj_struct/TA/"] if (ROOT / "data/regen/harj_struct/TA").exists() else []
    ck = _ckpt()
    bad += ["ключ " + k for k in ck if k.startswith("S.TA")]
    bad += ["строка реестра " + ln[:20] for ln in txt(TRIALS).splitlines() if re.match(r"^S-TA[CXP1]?,", ln)]
    reg = {k: v for k, v in ck.items() if k.startswith("S.") and k.endswith(".registered")}
    top = max(reg, key=lambda k: (reg[k]["n"], reg[k]["n_wide"]))
    print("база N: %s n = %d, n_wide = %d" % (top, reg[top]["n"], reg[top]["n_wide"]))
    if (reg[top]["n"], reg[top]["n_wide"]) != (N_BASE, NW_BASE):
        bad.append("база N изменилась: %s %d / %d (спецификация: %d / %d) — пересчитать текущее + 4 / + 8" % (top, reg[top]["n"], reg[top]["n_wide"], N_BASE, NW_BASE))
    return bad


def chk_rows() -> list:
    t, bad = txt(SPEC), []
    for i, p in IDS.items():
        if not re.search(r"^\| %s \| S: [^|]+\| [^|]+\| 2 α из сетки; новых %d \|" % (re.escape(i), p), t, re.M):
            bad.append("строка реестра %s (новых параметров %d) не найдена" % (i, p))
    for s in ("N = 873 + 4 = **877**", "N_wide = 3451 + 2·4 = **3459**", "R = 200", "**0,15**", "**−0,15 %**"):
        bad += [] if s in t else ["нет «%s»" % s]
    return bad


def _gates() -> dict:
    t = txt(GTA)
    return {"heads": re.findall(r"^## ([A-Z]\.G\d+) — ", t, re.M), "text": t}


def chk_mut() -> list:
    t, g, bad = txt(SPEC), set(_gates()["heads"]), []
    rows = dict(re.findall(r"^\| (TA-M\d+) \| [^|]+\| [^|]+\| ([^|]+) \|$", t, re.M))
    for k in ("TA-M%d" % i for i in range(1, 19)):
        if k not in rows:
            bad.append("нет мутации " + k)
            continue
        ids = re.findall(r"[A-Z]\.G\d+", rows[k])
        bad += ["%s: гейт %s не объявлен" % (k, x) for x in ids if x not in g]
        bad += [] if ids else ["%s: без гейта" % k]
    print("мутации: %d в таблице" % len(rows))
    return bad


def chk_gates() -> list:
    G, bad = _gates(), []
    blocks = re.split(r"^## (?=[A-Z]\.G\d+ — )", G["text"], flags=re.M)[1:]
    for b in blocks:
        gid = b.split(" ", 1)[0]
        for f in ("CHECK:", "EXPECT:", "EVIDENCE:"):
            bad += [] if f in b else ["%s: нет %s" % (gid, f)]
    m = re.search(r"закрыто \d+ из (\d+)", G["text"])
    if not m or int(m.group(1)) != len(G["heads"]):
        bad.append("счётчик реестра ≠ числу гейтов (%d)" % len(G["heads"]))
    print("гейты листов: %d" % len(G["heads"]))
    return bad


def chk_cites() -> list:
    bad, n = [], 0
    for doc in (AUDIT, SPEC):
        for line in txt(doc).splitlines():
            for m in re.finditer(r"`((?:models_v2|docs|data|tests)/[^`:\s]+):(\d+)`((?:\s*[–,]\s*`:\d+`)*)", line):
                p = ROOT / m.group(1)
                for k in [m.group(2)] + re.findall(r"`:(\d+)`", m.group(3)):
                    n += 1
                    if not p.exists() or int(k) > len(p.read_text(errors="replace").splitlines()):
                        bad.append("%s: %s:%s" % (doc.name, m.group(1), k))
    print("ссылки файл:строка: %d" % n)
    return bad + ([] if n >= 60 else ["ссылок %d < 60" % n])


def chk_audit() -> list:
    t, bad = txt(AUDIT), []
    for h in ("## 1. ", "### 1.2 ", "### 1.3 ", "## 2. ", "## 3. ", "## 4. ", "**Вердикт: новый механизм.**", "захват DFTL126 −0,88, AH −0,12", "= `rck.pi` побитно"):
        bad += [] if h in t else ["нет «%s»" % h]
    print("аудит: разделы 1–5, вердикт, ближайший проверенный (W3 Б2)")
    return bad


def _tree() -> str:
    h = hashlib.sha256()
    for d in (HS, ROOT / "models_v2/s18", ROOT / "docs/otchety/harj_x1"):
        for p in sorted(d.glob("*")):
            if p.is_file() and p.suffix != ".pyc" and "amd" not in p.name.lower():
                h.update(p.name.encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def main(argv: list) -> int:
    fun = {"--sha": chk_sha, "--pre": chk_pre, "--rows": chk_rows, "--mut": chk_mut, "--gates": chk_gates, "--cites": chk_cites, "--audit": chk_audit, "--formula": chk_formula}
    keys = list(fun) if "--all" in argv else [a for a in argv if a in fun]
    if not keys:
        raise SystemExit("укажите режим: " + ", ".join(list(fun) + ["--all"]))
    t0, bad = _tree(), []
    for k in keys:
        b = fun[k]()
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)))
        bad += b
    if t0 != _tree():
        bad.append("проверка изменила файлы")
    if "--all" in argv:
        print("--all: %s" % ("ok" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
