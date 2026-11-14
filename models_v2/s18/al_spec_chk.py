"""AL-SPEC (Ж-270): проверка согласованности `AL_AUDIT.md`, `S_AL_SPEC.md`, `GATES_AL.md` до счёта. ТОЛЬКО ЧТЕНИЕ.
Ничего не обучает, прогнозов S-AL не считает, реальную RV не читает (сторож `amd_guard` в --numbers); CHECKPOINT и реестр — чтение.
Режимы: --sha (таблица входов), --pre (префикс AL свободен, база N), --rows (5 строк реестра, N, пороги), --mut (AL-M1…AL-M20 с гейтом из GATES_AL.md),
--gates (у каждого гейта CHECK/EXPECT/EVIDENCE, счётчик), --cites (ссылки файл:строка), --audit (разделы аудита, выбор, отвергнутые),
--numbers (числа части 1 из H, `AMD_LADDER.csv`, `AMD/reps.parquet`, кривизна без Y), --rule (эталон К1 `decide_ref`: вложение, известные ответы),
--seeds (проверочный набор ≠ настроечному и сериям 268, 269, 9000 + r), --all (всё + sha256 каталогов до и после).
Эталон `decide_ref` — однозначное прочтение `S_AL_SPEC.md` разд. 3 для листа AL-CORE (C.G1 сверяет с ним).
Запуск: `python3 -W ignore -m models_v2.s18.al_spec_chk --all`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HS = ROOT / "docs/otchety/harj_struct"
SPEC, AUDIT, GAL = HS / "S_AL_SPEC.md", HS / "AL_AUDIT.md", HS / "GATES_AL.md"
TRIALS, CKPT = ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
IDS = ("S-AL", "S-ALT", "S-ALP", "S-ALO", "S-ALOT")
OWN = {"docs/otchety/harj_struct/" + f for f in ("S_AL_SPEC.md", "AL_AUDIT.md", "GATES_AL.md", "GATES_AL_SPEC.md")} | {"models_v2/s18/al_spec_chk.py"}
N_BASE, NW_BASE = 877, 3459        # S.TA.registered — максимум на 14.11.2026 11:37
LAMS, MIN_W = (1e-1, 1e-2, 1e-3), 2
H_AMD = (0.00877, 0.00404)          # AMD разд. 2.2 (θ*, активные даты), пересчёт <sp>/fisher.py
SEED_TUNE, SEED_VALID = (20261114, 270, 1), (20261114, 270, 2)


def txt(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def fc(x: float, nd: int) -> str:
    return ("%.*f" % (nd, x)).replace(".", ",")


# ---------- эталон правила К1 (S_AL_SPEC.md разд. 3) ----------

def decide_ref(G: dict, tie: str = "gbar") -> tuple:
    """G: λ → [G_b]; tie = "large" — старая процедура (r_walk.decide «blocks»), "gbar" — ничья по w → min Ḡ, точное равенство Ḡ → больший λ."""
    w = {lam: sum(g < 0 for g in G[lam]) for lam in LAMS}
    ok = [lam for lam in LAMS if w[lam] >= MIN_W]
    if not ok:
        return 0.0, w
    W = max(w[k] for k in ok)
    T = [lam for lam in ok if w[lam] == W]
    if len(T) == 1 or tie == "large":
        return max(T), w
    if tie != "gbar":
        raise ValueError(tie)
    gbar = {lam: sum(G[lam]) / len(G[lam]) for lam in T}
    best = min(gbar.values())
    return max(lam for lam in T if gbar[lam] == best), w


def chk_rule() -> list:
    from models_v2.s18 import r_walk as RW
    bad, rng, n_tie, n_diff = [], np.random.default_rng(20261114), 0, 0
    if tuple(RW.LAMS) != LAMS or RW.MIN_W != MIN_W:
        bad.append("сетка или MIN_W r_walk изменились")
    for i in range(10000):
        G = {lam: [float(v) for v in rng.normal(-0.0005 * (i % 3), 0.001, 3)] for lam in LAMS}
        if i % 7 == 0:                                          # ничьи с точным равенством Ḡ
            G[1e-2] = list(G[1e-1])
        old, ref_old = RW.decide(G, "blocks"), decide_ref(G, "large")
        if old[0] != ref_old[0] or old[1] != ref_old[1]:
            bad.append("decide_ref(large) ≠ r_walk.decide на G #%d" % i)
            break
        w = old[1]
        ok = [l for l in LAMS if w[l] >= MIN_W]
        tied = bool(ok) and sum(w[l] == max(w[k] for k in ok) for l in ok) > 1
        new = decide_ref(G, "gbar")
        n_tie += tied
        n_diff += new[0] != old[0]
        if not tied and new[0] != old[0]:
            bad.append("без ничьей новое ≠ старому на G #%d" % i)
            break
    known = [({1e-1: [-1, -1, 1], 1e-2: [-3, -3, 1], 1e-3: [-2, -2, 1]}, 1e-2),        # ничья w = 2 у всех → min Ḡ
             ({1e-1: [-1, -1, -1], 1e-2: [-3, -3, 1], 1e-3: [-9, -9, 1]}, 1e-1),       # w = 3 только у 0,1 → без ничьей
             ({1e-1: [-1, -1, 1], 1e-2: [-1, -1, 1], 1e-3: [-0.5, -0.5, 0]}, 1e-1),    # точное равенство Ḡ → больший λ
             ({1e-1: [1, 1, -1], 1e-2: [1, -1, 1], 1e-3: [-1, 1, 1]}, 0.0)]            # нет допущенных → θ = 0
    for G, want in known:
        if decide_ref(G, "gbar")[0] != want:
            bad.append("известный ответ: %s → %s, ожидалось %s" % (G, decide_ref(G, "gbar")[0], want))
    if decide_ref(known[0][0], "large")[0] != 1e-1:
        bad.append("tie = large в ничьей не дал больший λ")
    print("правило К1: 10 000 G — large ≡ r_walk.decide, без ничьей новое = старое; ничьих %d, изменён λ* в %d; известных ответов %d" % (n_tie, n_diff, len(known)))
    return bad


# ---------- сиды ----------

def chk_seeds() -> list:
    from models_v2.s18 import iv_syn as IS
    z = lambda ent: IS.noise(np.random.default_rng(np.random.SeedSequence(list(ent))), 2198, "cal")
    valid = [z([*SEED_VALID, r]) for r in range(64)]
    others = [z([*SEED_TUNE, r]) for r in range(64)] + [z([20261113, 268, r]) for r in range(64)] + [z([20261114, 269, r]) for r in range(64)]
    others += [z([20261114, 269, 998])] + [IS.noise(np.random.default_rng(9000 + r), 2198, "cal") for r in range(64)] + [z([20261113, r]) for r in range(64)]
    hit = sum(np.array_equal(v, o) for v in valid for o in others)
    first = {round(float(o[0]), 15) for o in others}
    hit0 = sum(round(float(v[0]), 15) in first for v in valid)
    print("сиды: проверочных 64, прочих %d; совпадений Z %d, совпадений первого значения %d" % (len(others), hit, hit0))
    return [] if hit == 0 and hit0 == 0 else ["проверочный Z совпал с другим набором: %d / %d" % (hit, hit0)]


# ---------- числа части 1 ----------

def chk_numbers() -> list:
    from models_v2.s18 import amd_guard as G
    G.install()
    import pandas as pd
    a, s, bad = txt(AUDIT), txt(SPEC), []
    for lam, r_c, r_p in ((0.001, 2, 2), (0.01, 1, 1), (0.1, 1, 1)):
        row = "| %s | %s | %s | %s | %s |" % (fc(lam, {0.001: 3, 0.01: 2, 0.1: 1}[lam]), fc(2 * lam / H_AMD[0], r_c), fc(2 * lam / H_AMD[1], r_p), fc(H_AMD[0] / (H_AMD[0] + 2 * lam), 3), fc(H_AMD[1] / (H_AMD[1] + 2 * lam), 3))
        bad += [] if row in a else ["нет строки масштаба λ «%s»" % row]
    lad = pd.read_csv(HS / "AMD_LADDER.csv", dtype=str).set_index("key")["value"]
    pct = lambda k: fc(100 * float(lad[k]), 1)
    for k in ("lamstar.L3.mem.0.0", "lamstar.L3.mem.0.001", "lamstar.L3.mem.0.01", "lamstar.L3.mem.0.1", "lamstar.D-tie.mem.0.1", "lamstar.D-tie.mem.0.001"):
        bad += [] if pct(k) + " %" in a else ["доля λ* %s = %s %% не в аудите" % (k, pct(k))]
    for k, want in (("cause.lambda.mean", "119 %"), ("dtie.mean", "65 %"), ("joint_L1_L3.mean", "78 %"), ("cause.priznaki.mean", "−26 %"), ("cause.funkciya.mean", "−15 %"), ("cause.pravilo.mean", "−41 %"), ("cause.sloi.mean", "46 %")):
        got = ("%d %%" % round(100 * float(lad[k]))).replace("-", "−")
        bad += [] if got == want and want in a else ["%s: %s ≠ %s" % (k, got, want)]
    reps = pd.read_parquet(ROOT / "data/regen/harj_struct/AMD/reps.parquet", columns=["step", "scen", "kind", "r", "lam_star"])
    reps["lam_star"] = reps["lam_star"].map(json.loads)
    tie = {}
    for scen in ("mem", "null"):
        for kind in ("AM", "AMT"):
            sub = lambda st: reps[(reps.step == st) & (reps.scen == scen) & (reps.kind == kind)].sort_values("r")["lam_star"].tolist()
            L3, DT = np.concatenate(sub("L3")), np.concatenate(sub("D-tie"))
            tie[(scen, kind)] = (int((L3 > 0).sum()), int((L3 != DT).sum()), int(((L3 == 0.1) & (DT != 0.1)).sum()), int((L3 == 0.1).sum()))
    am, amt = tie[("mem", "AM")], tie[("mem", "AMT")]
    for frag in ("Из 515 допущенных", "**316 (61 %)**", "**241 (47 % допущенных)**", "**85 %** всех 282", "304 из 466 (65 %)",
                 "59 % (AM) и 66 % (AMT)"):
        bad += [] if frag in a else ["нет «%s»" % frag]
    want = ((515, 316, 241, 282), (466, 304))
    if am != want[0] or amt[:2] != want[1] or round(100 * tie[("null", "AM")][1] / tie[("null", "AM")][0]) != 59 or round(100 * tie[("null", "AMT")][1] / tie[("null", "AMT")][0]) != 66:
        bad.append("ничьи из reps.parquet: %s" % tie)
    bad += _fisher(a)
    for frag in ("0,0027506422160194213", "0,009391501795834312", "0,0002425164274928741"):
        bad += [] if frag in s else ["нет g_s «%s» в спецификации" % frag]
    bad += [] if not G.leaked() else ["READ_LOG с rv: %s" % G.leaked()]
    print("числа части 1: масштаб λ (3 строки), λ* (6), ступени AMD (7), ничьи %s, кривизна 6 параметров" % tie)
    return bad


def _fisher(a: str) -> list:
    from models_v2.s18 import amd_world as AW
    from models_v2.s18 import r_loss as RL
    from models_v2.s18 import r_walk as RW
    w, bad = AW.world(), []
    c = w["cs"]["AM"]
    act = [p for p, _ in RW.month_bounds(c) if w["n_pool"][p] >= RW.MIN_POOL]
    H = []
    for p in (act[0], act[-1]):
        V = c.view(RL.pool_of("CK", c.D, c.x, p))
        J = torch.autograd.functional.jacobian(lambda t: RL.ln_f(RL.lnc_of(t, V, "CK"), V), torch.zeros(6, dtype=torch.float64)).numpy()
        H.append(np.var(J, axis=0))
    for i, nm in enumerate(("γ_c", "γ_p", "θ_c0", "θ_p0", "θ_c1", "θ_p1")):
        sh = lambda lam, k: fc(H[k][i] / (H[k][i] + 2 * lam), 3)
        row = "| %s | %s | %s | %s / %s | %s / %s | %s / %s |" % (nm, fc(H[0][i], 4), fc(H[1][i], 4), sh(0.1, 0), sh(0.1, 1), sh(0.01, 0), sh(0.01, 1), sh(0.001, 0), sh(0.001, 1))
        bad += [] if row in a else ["нет строки кривизны «%s»" % row]
    Va = c.view(np.flatnonzero(w["act"]))
    J = torch.autograd.functional.jacobian(lambda t: RL.ln_f(RL.lnc_of(t, Va, "CK"), Va), torch.tensor([1.0, 1.0, 0, 0, 0, 0], dtype=torch.float64)).numpy()
    h = np.mean(J ** 2, axis=0)
    if (round(h[0], 5), round(h[1], 5)) != H_AMD:
        bad.append("H в θ* = (%.5f, %.5f) ≠ %s" % (h[0], h[1], H_AMD))
    for th, want in (((1.0, 1.0, 0.0, 0.0, 0.0, 0.0), 0.0027506422160194213), ((0.5, 0.5, 0.0, 0.0, 1.0, 1.0), 0.009391501795834312), ((0.3, 0.3, 0.0, 0.0, 0.0, 0.0), 0.0002425164274928741)):
        r = np.exp(w["pi"] * (AW.lnM("AM", th) - AW.lnM("AMT", th)))[w["act"]]
        g = float(np.mean(r - np.log(r) - 1.0))
        bad += [] if g == want else ["g_s%s = %r ≠ %r" % (th, g, want)]
    return bad


# ---------- согласованность документов ----------

def chk_sha() -> list:
    bad, n = [], 0
    for f, h in re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{16}) \|$", txt(SPEC), re.M):
        n += 1
        got = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]
        bad += [] if got == h else ["%s: %s ≠ %s" % (f, got, h)]
    print("sha входов: %d строк" % n)
    return bad + ([] if n >= 30 else ["таблица входов: %d < 30" % n])


def chk_pre() -> list:
    bad = []
    for pat in ("docs/otchety/harj_struct/S_AL_*", "docs/otchety/harj_struct/AL_*", "docs/otchety/harj_struct/GATES_AL*", "models_v2/s18/al_*.py", "tests/test_s18_al_*.py"):
        bad += ["занято: " + str(p.relative_to(ROOT)) for p in ROOT.glob(pat) if str(p.relative_to(ROOT)) not in OWN]
    bad += ["занято: data/regen/harj_struct/AL/"] if (ROOT / "data/regen/harj_struct/AL").exists() else []
    ck = json.loads(txt(CKPT))
    bad += ["ключ " + k for k in ck if k.startswith("S.AL")]
    bad += ["строка реестра " + ln[:20] for ln in txt(TRIALS).splitlines() if re.match(r"^S-AL[A-Z]*,", ln)]
    reg = {k: v for k, v in ck.items() if k.startswith("S.") and k.endswith(".registered")}
    top = max(reg, key=lambda k: (reg[k]["n"], reg[k]["n_wide"]))
    print("база N: %s n = %d, n_wide = %d" % (top, reg[top]["n"], reg[top]["n_wide"]))
    if (reg[top]["n"], reg[top]["n_wide"]) != (N_BASE, NW_BASE):
        bad.append("база N изменилась: %s %d / %d (спецификация %d / %d) — пересчитать текущее + 5 / + 10" % (top, reg[top]["n"], reg[top]["n_wide"], N_BASE, NW_BASE))
    return bad


def chk_rows() -> list:
    t, bad = txt(SPEC), []
    for i in IDS:
        if not re.search(r"^\| %s \| S: [^|]+\| [^|]+\| 6; включение 630 \| [^|]*предложено после диагностики AMD \(Ж-269\), Ж-270[^|]*\|$" % re.escape(i), t, re.M):
            bad.append("строка реестра %s не найдена или без пометки Ж-270" % i)
    for s in ("N = 877 + 5 = **882**", "N_wide = 3459 + 2·5 = **3469**", "**≥ 0,10**", "**≥ −0,15 %**", "1,645·ŝd/√R ≤ 0,075", "{16; 32; 64; 96}",
              "SeedSequence([20261114, 270, 1, r])", "SeedSequence([20261114, 270, 2, r])", "m = 11"):
        bad += [] if s in t else ["нет «%s»" % s]
    return bad


def _gates() -> dict:
    t = txt(GAL)
    return {"heads": re.findall(r"^## ([A-Z]\.G\d+) — ", t, re.M), "text": t}


def chk_mut() -> list:
    t, g, bad = txt(SPEC), set(_gates()["heads"]), []
    rows = dict(re.findall(r"^\| (AL-M\d+) \| [^|]+\| [^|]+\| ([^|]+) \|$", t, re.M))
    for k in ("AL-M%d" % i for i in range(1, 21)):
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
    for b in re.split(r"^## (?=[A-Z]\.G\d+ — )", G["text"], flags=re.M)[1:]:
        gid = b.split(" ", 1)[0]
        bad += ["%s: нет %s" % (gid, f) for f in ("CHECK:", "EXPECT:", "EVIDENCE:") if f not in b]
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
    return bad + ([] if n >= 40 else ["ссылок %d < 40" % n])


def chk_audit() -> list:
    t, bad = txt(AUDIT), []
    for h in ("## 1. ", "### 1.1 ", "### 1.2 ", "### 1.3 ", "### 1.4 ", "### 1.5 ", "## 2. ", "### 2.1 ", "### 2.2 ", "**Выбрана К1", "**«равенство» (ничья)**", "**правило при ничьей**"):
        bad += [] if h in t else ["нет «%s»" % h]
    n_rej = len(re.findall(r"\| отвергнут[^|]*\|$", t, re.M))
    bad += [] if n_rej == 4 else ["отвергнутых кандидатов %d ≠ 4" % n_rej]
    print("аудит: разделы 1.1–1.5, 2.1–2.2; выбран К1, отвергнуто %d" % n_rej)
    return bad


def _tree() -> str:
    h = hashlib.sha256()
    for d in (HS, ROOT / "models_v2/s18", ROOT / "docs/otchety/harj_x1", ROOT / "data/regen/harj_struct/R", ROOT / "data/regen/harj_struct/AM", ROOT / "data/regen/harj_struct/AMD"):
        for p in sorted(d.glob("*")):
            if p.is_file() and p.suffix != ".pyc":
                h.update(p.name.encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def main(argv: list) -> int:
    fun = {"--sha": chk_sha, "--pre": chk_pre, "--rows": chk_rows, "--mut": chk_mut, "--gates": chk_gates, "--cites": chk_cites, "--audit": chk_audit,
           "--numbers": chk_numbers, "--rule": chk_rule, "--seeds": chk_seeds}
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
        print("проверка изменила файлы")
    if "--all" in argv:
        print("--all: %s" % ("ok" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
