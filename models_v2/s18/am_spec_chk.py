"""AM-SPEC (Ж-268): проверка согласованности `AM_AUDIT.md`, `S_AM_SPEC.md`, `GATES_AM.md` до счёта. ТОЛЬКО ЧТЕНИЕ.
Ничего не обучает, прогнозов и метрик не считает, целевую RV и компоненты не читает; CHECKPOINT и реестр — чтение; данные — только sha256 файлов.
Режимы: --sha (таблица входов), --pre (префикс AM свободен, база N), --rows (4 строки реестра, N), --mut (AM-M1…AM-M16 с гейтом из GATES_AM.md),
--gates (у каждого гейта CHECK/EXPECT/EVIDENCE, счётчик реестра), --cites (ссылки файл:строка существуют), --audit (разделы аудита, снимок правила разд. 3.1),
--formula (эталон окна в часах активности: a ≡ 1 ⇒ `hv2_dec.wmean`, известный ответ), --all (всё + sha256 каталогов до и после).
Эталон `amean_ref(x, a, seg, L)` — однозначное прочтение `AM_AUDIT.md` разд. 1.2 п. 5–7 для листа AM-FEAT (F.G2 сверяет с ним).
Запуск: `python3 -W ignore -m models_v2.s18.am_spec_chk --all`."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HS = ROOT / "docs/otchety/harj_struct"
SPEC, AUDIT, GAM = HS / "S_AM_SPEC.md", HS / "AM_AUDIT.md", HS / "GATES_AM.md"
TRIALS, CKPT = ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
IDS = {"S-AM": 6, "S-AMT": 6, "S-AMX": 7, "S-AMP": 6}
OWN = {"docs/otchety/harj_struct/S_AM_SPEC.md", "models_v2/s18/am_spec_chk.py"}
RULE_SHA = "f476a7c1971e835b"      # снимок разд. 3.1 AM_AUDIT.md, 13.11.2026 18:06:20
N_BASE, NW_BASE = 873, 3451        # S.IV.registered — максимум на 18:12


def txt(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def amean_ref(x, a, seg, L: int):
    """X^A_L, span: вес w = min(1, max(0, L − τ)), τ_{d,s} = Σ_{i=s+1..d} a_i; окно в сегменте d, X_s конечен; маска NaN — как wmean."""
    from models_v2.s9 import hv2_dec as DC
    x, a, seg = np.asarray(x, float), np.asarray(a, float), np.asarray(seg)
    wm, out, span = DC.wmean(x, seg, L), np.full(len(x), np.nan), np.zeros(len(x), int)
    for d in np.flatnonzero(np.isfinite(wm)):
        s, tau, num, den = d, 0.0, 0.0, 0.0
        while s >= 0 and seg[s] == seg[d] and np.isfinite(x[s]):
            w = min(1.0, max(0.0, L - tau))
            if w <= 0.0:
                break
            num, den, tau, s = num + w * x[s], den + w, tau + a[s], s - 1
        out[d], span[d] = num / den, d - s
    return out, span


def chk_formula() -> list:
    from models_v2.s9 import hv2_dec as DC
    bad, rng = [], np.random.default_rng(0)
    x = np.exp(rng.normal(0, 1, 400))
    x[:7] = np.nan
    seg = (np.arange(400) >= 230).astype(int)
    for L in (5, 22):
        ref, wm = amean_ref(x, np.ones(400), seg, L)[0], DC.wmean(x, seg, L)
        m = np.isfinite(wm)
        if not (np.array_equal(np.isfinite(ref), m) and np.max(np.abs(ref[m] / wm[m] - 1.0)) <= 1e-13):
            bad.append("a ≡ 1 ≠ wmean (L = %d)" % L)
    v, sp = amean_ref([1, 2, 3, 4, 5, 6.0], [1, 1, 1, 2, 0.5, 1.0], [0] * 6, 2)
    if not (abs(v[5] - 5.2) <= 1e-15 and sp[5] == 3):
        bad.append("известный ответ: X^A = %r, span = %r (ожидание 5,2 и 3)" % (v[5], sp[5]))
    print("формула: a ≡ 1 = wmean (L = 5, 22, сегменты, NaN-голова); пример x = 1..6, a = (1, 1, 1, 2, 0,5, 1), L = 2 → X^A = %.4g, span = %d" % (v[5], sp[5]))
    return bad


def chk_sha() -> list:
    bad, n = [], 0
    for f, h in re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{16}) \|$", txt(SPEC), re.M):
        n += 1
        got = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]
        if got != h:
            bad.append("%s: %s ≠ %s" % (f, got, h))
    print("sha входов: %d строк" % n)
    return bad + ([] if n >= 27 else ["таблица входов: %d < 27" % n])


def _ckpt() -> dict:
    return json.loads(txt(CKPT))


def chk_pre() -> list:
    bad = []
    for pat in ("docs/otchety/harj_struct/S_AM_*", "models_v2/s18/am_*.py", "tests/test_s18_am_*.py"):
        bad += ["занято: " + str(p.relative_to(ROOT)) for p in ROOT.glob(pat) if str(p.relative_to(ROOT)) not in OWN]
    bad += ["занято: data/regen/harj_struct/AM/"] if (ROOT / "data/regen/harj_struct/AM").exists() else []
    ck = _ckpt()
    bad += ["ключ " + k for k in ck if k.startswith("S.AM")]
    bad += ["строка реестра " + ln[:20] for ln in txt(TRIALS).splitlines() if re.match(r"^S-AM[TXP]?,", ln)]
    reg = {k: v for k, v in ck.items() if k.startswith("S.") and k.endswith(".registered")}
    top = max(reg, key=lambda k: reg[k]["n"])
    print("база N: %s n = %d, n_wide = %d" % (top, reg[top]["n"], reg[top]["n_wide"]))
    if (reg[top]["n"], reg[top]["n_wide"]) != (N_BASE, NW_BASE):
        bad.append("база N изменилась: %s %d / %d (спецификация: %d / %d) — пересчитать текущее + 4 / + 8" % (top, reg[top]["n"], reg[top]["n_wide"], N_BASE, NW_BASE))
    return bad


def chk_rows() -> list:
    t, bad = txt(SPEC), []
    for i, p in IDS.items():
        if not re.search(r"^\| %s \| [^|]+\| [^|]+\| %d; включение 630 \|" % (re.escape(i), p), t, re.M):
            bad.append("строка реестра %s (params %d) не найдена" % (i, p))
    for s in ("N = 873 + 4 = **877**", "N_wide = 3451 + 2·4 = **3459**"):
        bad += [] if s in t else ["нет «%s»" % s]
    return bad


def _gates() -> dict:
    t = txt(GAM)
    heads = re.findall(r"^## ([A-Z]\.G\d+) — ", t, re.M)
    return {"heads": heads, "text": t}


def chk_mut() -> list:
    t, g, bad = txt(SPEC), set(_gates()["heads"]), []
    rows = dict(re.findall(r"^\| (AM-M\d+) \| [^|]+\| [^|]+\| ([^|]+) \|$", t, re.M))
    for k in ("AM-M%d" % i for i in range(1, 17)):
        if k not in rows:
            bad.append("нет мутации " + k)
            continue
        ids = re.findall(r"[A-Z]\.G\d+", rows[k])
        bad += ["%s: гейт %s не объявлен" % (k, x) for x in ids if x not in g] or []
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
    return bad


def chk_audit() -> list:
    t, bad = txt(AUDIT), []
    for h in ("### 1.1 ", "### 1.2 ", "## 2. ", "### 3.1 ", "### 3.2 ", "### 3.3 ", "## 4. ", "**Вердикт части 1: новый механизм.**"):
        bad += [] if h in t else ["нет раздела «%s»" % h]
    sec = t[t.index("### 3.1 "): t.index("### 3.2 ")]
    got = hashlib.sha256(sec.encode()).hexdigest()[:16]
    bad += [] if got == RULE_SHA else ["правило разд. 3.1 изменено после снимка: %s ≠ %s" % (got, RULE_SHA)]
    bad += [] if RULE_SHA in t else ["sha снимка не указан в аудите"]
    print("аудит: правило разд. 3.1 sha %s" % got)
    return bad


def _tree() -> str:
    h = hashlib.sha256()
    for d in (HS, ROOT / "models_v2/s18", ROOT / "docs/otchety/harj_x1"):
        for p in sorted(d.glob("*")):
            if p.is_file() and p.suffix != ".pyc":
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
