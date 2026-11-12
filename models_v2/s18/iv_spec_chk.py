"""IV-SPEC (Ж-266, Ж-267 п. 4): проверка внутренней согласованности `R_OPTIMALITY.md`, `S_IV_SPEC.md`, `GATES_IV.md`, `NSR3_CANDIDATES.md` до счёта. ТОЛЬКО ЧТЕНИЕ.
Ничего не обучает, прогнозов и метрик не считает, целевую RV не читает: из parquet — только схема и колонки d, F, pi, active, refit_R (`rck`), gap (`w5g`); CHECKPOINT и реестр — чтение.
Режимы: --cites (ссылки файл:строка → фрагмент строки), --equiv (таблица эквивалентности и вердикт), --items (12 пунктов поручения в S_IV_SPEC), --refs (модуль.имя и пути кода),
--sha (таблица входов), --pre (префикс IV свободен, база N, предпосылки), --mut (9 обязательных мутаций с гейтом), --cand (4 кандидата NSR3), --nums (числа против источников),
--gates (гейты листов объявлены в GATES_IV.md), --all (всё + хэши каталогов до/после).
Запуск: `python3 -W ignore -m models_v2.s18.iv_spec_chk --all`."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HS = ROOT / "docs/otchety/harj_struct"
SPEC, ROPT, GIV, CAND = HS / "S_IV_SPEC.md", HS / "R_OPTIMALITY.md", HS / "GATES_IV.md", HS / "NSR3_CANDIDATES.md"
TRIALS = ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
IDS = ("S-IV", "S-IVC", "S-IVL", "S-IVP", "S-IVF")
MOD = {"r_loss": "models_v2/s18/r_loss.py", "r_walk": "models_v2/s18/r_walk.py", "r_walk_ctx": "models_v2/s18/r_walk_ctx.py",
       "cm_feat": "models_v2/s18/cm_feat.py", "cm_model": "models_v2/s18/cm_model.py", "cm_layers": "models_v2/s18/cm_layers.py",
       "x1_w3_core": "models_v2/s16/x1_w3_core.py", "x1_ya_walk": "models_v2/s16/x1_ya_walk.py", "x1_w5_gap_cal": "models_v2/s16/x1_w5_gap_cal.py",
       "a_eval_stat": "models_v2/s18/a_eval_stat.py", "a_eval_spa": "models_v2/s18/a_eval_spa.py", "v4_ntp_state": "models_v2/s11/v4_ntp_state.py",
       "rd_reg": "models_v2/s18/rd_reg.py", "r_reg": "models_v2/s18/r_reg.py"}
CITES = {
    "docs/otchety/harj_struct/N34_AUDIT.md:30": "перепараметризация", "docs/otchety/harj_struct/N34_AUDIT.md:9": "s7_d",
    "docs/otchety/harj_struct/N36_AUDIT.md:33": "V6 s7", "docs/otchety/harj_struct/N36_AUDIT.md:49": "u_d = ln", "docs/otchety/harj_struct/N36_AUDIT.md:80": "VTBR",
    "docs/otchety/harj_struct/NSR2_HYPOTHESES.md:126": "Г6. Широта шока", "docs/otchety/harj_struct/NSR2_HYPOTHESES.md:48": "Урок N3.6 для базы",
    "docs/otchety/harj_struct/NSR2_HYPOTHESES.md:6": "0,55 %", "docs/otchety/harj_struct/NSR2_HYPOTHESES.md:98": "Г4. Незавершённость",
    "docs/otchety/harj_struct/S_A_SPEC.md:76": "a[k,·] = (1 − ω_k)·R_k + ω_k·G_k",
    "docs/otchety/harj_struct/S_TL_VERIFY.md:42": "m=1 код восстанавливает δ=0,500", "docs/otchety/harj_struct/S_TL_VERIFY.md:43": "поглощает сдвиг",
    "docs/resheniya/resheniya.md:5943": "89 % выигрыша", "docs/resheniya/resheniya.md:5944": "RV/W5-G ≈ 0,89",
    "docs/resheniya/resheniya.md:5958": "S-RCKm (m := 1) 0,214882", "docs/resheniya/resheniya.md:5959": "Без m на 0,067 % лучше",
    "models_v2/s11/v4_e_calib.py:1": "F = F0·exp(b_t)", "models_v2/s11/v4_e_kalman.py:1": "фильтр Калмана",
    "models_v2/s11/v4_rqc_calib.py:2": "a = mean(x)", "models_v2/s11/v4_rqc_r3.py:1": "log a_i = иерархическая EWMA",
    "models_v2/s13/v6_4_an.py:1": "историческая аналогия", "models_v2/s14/v7_0_seq.py:3": "lvol (ln объёма)",
    "models_v2/s16/x1_w5_gap.py:4": "beta_gap(u, g)", "models_v2/s16/x1_w5_gap.py:5": "beta_all", "models_v2/s16/x1_w8_gap.py:1": "W8-G = X1·exp",
    "models_v2/s16/x1_ya_feat.py:2": "s_d = ln", "models_v2/s16/x1_yb_feat.py:1": "Y-B, признаки Y3/Y4",
    "models_v2/s16/x1_z_fit.py:1": "F = X1·e^g", "models_v2/s16/x1_z_fit.py:3": "Затвор (ZC, ZCp)", "models_v2/s16/x1_z2_hawkes.py:1": "λ_{d,k} = μ",
    "models_v2/s18/a_model.py:2": "ω = θ[5:8]", "models_v2/s18/c_factor.py:22": "def loadings", "models_v2/s18/cm_feat.py:8": "окна 5 и 22 строки",
    "models_v2/s18/cm_layers.py:31": "def layers", "models_v2/s18/cm_model.py:31": "(0.0, 1.0) if i in UNIT", "models_v2/s18/cm_model.py:76": "lnM = v[0]",
    "models_v2/s18/cm_model.py:79": "ec, ep =", "models_v2/s18/cm_model.py:80": "torch.expm1(ec)", "models_v2/s18/cm_model.py:93": "lam * (v ** 2).sum()",
    "models_v2/s18/l_model.py:1": "C(a) = cfg8·e^a",
    "models_v2/s18/r_loss.py:109": "u = torch.log(V.rv) - ln_f", "models_v2/s18/r_loss.py:111": "rho(u - math.log(m), c / m)",
    "models_v2/s18/r_loss.py:113": "torch.exp(u) - u - 1.0", "models_v2/s18/r_loss.py:116": "r.mean() + penalty_of", "models_v2/s18/r_loss.py:133": "L-BFGS-B",
    "models_v2/s18/r_loss.py:29": "GRID", "models_v2/s18/r_loss.py:61": "(1.0 - V.l_pi) * V.l_lnb", "models_v2/s18/r_loss.py:67": "torch.log(V.c8 * CM.forward",
    "models_v2/s18/r_loss.py:75": "lnf = ln_f(lnc_of(torch.zeros", "models_v2/s18/r_loss.py:79": "def clip_stats", "models_v2/s18/r_loss.py:82": "np.mean(np.minimum(p, c))",
    "models_v2/s18/r_loss.py:85": "def rho", "models_v2/s18/r_loss.py:87": "body =", "models_v2/s18/r_loss.py:88": "tail =",
    "models_v2/s18/r_walk.py:145": "layers(x, C, ctx.gap)", "models_v2/s18/r_walk.py:46": "def blocks", "models_v2/s18/r_walk.py:54": "sum(g < 0 for g",
    "models_v2/s18/r_walk.py:55": ">= MIN_W", "models_v2/s18/r_walk.py:56": "max(l for l in ok", "models_v2/s18/r_walk.py:75": "stats_of(ctx.x0_train, T, mode)",
    "models_v2/s18/r_walk.py:76": "RL.ell(ctx.rv[Vb], ctx.lnf0[Vb])", "models_v2/s18/r_walk.py:80": "G[lam].append", "models_v2/s18/r_walk.py:88": "len(P) < MIN_POOL",
    "models_v2/s18/r_walk.py:91": "stats_of(ctx.x0_train, P, mode)", "models_v2/s18/r_walk.py:94": "if lam > 0.0",
    "models_v2/s18/rd_model.py:5": "loss(v, V, form, lam, c, m, mode", "models_v2/s18/z_model.py:1": "линейная поправка ln C по z",
    "models_v2/s5/b1/fitobj.py:3": "reg:gamma (log-link)", "models_v2/s5/d/ens.py:75": "def w_inverse", "models_v2/s7/hf_rules.py:1": "R2 clip, R3 shrinkage",
    "models_v2/s8/hs_efit.py:1": "a_t = logistic", "models_v2/s8/hs_qfit.py:1": "f = base·exp(X·γ)",
}
EQUIV_ROWS = ["S-RCK (C-K под R)", "S-RCD", "S-RL1", "| W5-G |", "W5-Ga", "W8-G", "RQC1/RQC2", "RQC3", "E1–E4, E5", "Ж-211", "Ж-212 HS", "Z (ZA, ZB)", "reg:gamma"]
EQUIV_HEAD = "| прежняя конструкция | формула по коду | уровень | связь | выпуклость по параметрам | обрезка / m | признаки | ссылка |"
EQUIV_VERDICT = ["**Постоянная калибровка IV-C** (только a) — **эквивалент прежнего**", "**Логарифмическая поправка IV-L** — **эквивалент прежнего по форме**",
                 "— **новая параметризация**", "гамма-GLM с канонической (обратной) связью", "QLIKE(Y, F0/u) = Y·u/F0 − ln(Y·u/F0) − 1"]
ITEMS = {  # пункт → (раздел S_IV_SPEC, обязательные строки внутри раздела)
    1: (2, ["F = F0/u, u = 1 + a + θᵀφ̃", "mean_T[−ln u + y·u]", "a не штрафуется", "**Вложение", "**Выпуклость"]),
    2: (2, ["| S-IVC |", "F0·mean_T(y)", "| S-IVL |", "F0·exp(b + βᵀφ̃)", "| S-IVP |", "| S-IVF |"]),
    3: (3, ["## 3. Ограничение u > 0", "Армихо", "0,25", "guard"]),
    4: (4, ["## 4. Признаки φ", "| φ1 |", "| φ4 |", "PIT", "R²/AUC", "по квантилям 0,005 и 0,995"]),
    5: (5, ["## 5. Обучение", "Λ_IV = {θ = 0 (IV-C); 1; 0,3; 0,1}", "логика `r_walk.decide`", "\\|P\\| ≥ 630", "**обычная QLIKE**", "без обрезки и m"]),
    6: (6, ["## 6. Синтетические контроли", "Y = F0·y", "Йенсена", "**допуск к расчёту**", "**диагностика**", "≥ **0,15**", "≥ **−0,15 %**", "Ж-261, Ж-263 п. 1"]),
    7: (6, ["**нулевой** сигнал", "без калибровки (a ≡ 0), без λ (λ = 0, без правила), без правила (λ = 0,3)", "IVnoA", "IVl0", "IVfix", "IVmean"]),
    8: (7, ["**H-IV1", "**H-IV2", "**H-IV3", "2198", "Δ(S-IVC к S-RCK)", "| IV-DEC-0 |", "| IV-DEC-5 |", "p Холма < 0,05", "№ 178",
            "не независимое подтверждение", "разработочный результат", "**873**", "**3451**"]),
    9: (10, ["S.IV.registered", "S.IV.SYN", "**873**", "**3451**", "не запускалось", "| S-IV |", "| S-IVF |"]),
    10: (11, ["| IV-DATA |", "| IV-MODEL |", "| IV-SYN |", "| IV-REG/RUN |", "| IV-EVAL |", "| IV-DOC |", "№ 182 в", "№ 182 б", "`GATES_IV.md`"]),
    11: (11, ["**API", "произвольн", "`iv_walk.walk(", "`iv_model.fit("]),
    12: (12, ["Стоп-правило", "≤ 15 мин", "4× оценки", "## 12. Предсказание"]),
}
MUT_REQ = ["IV-M%d" % i for i in range(1, 10)]
NUMS = [  # (строка в документах, файл-источник, подстрока источника)
    ("S-RCK 0,215027", "docs/otchety/harj_struct/S_RCD_TABLE.csv", "S-RCK,2198,2018-01-04,2026-11-10,0.215026781817"),
    ("S-RCD 0,214841", "docs/otchety/harj_struct/S_RCD_TABLE.csv", "S-RCD,2198,2018-01-04,2026-11-10,0.214841429149"),
    ("W5-G 0,215477", "docs/otchety/harj_struct/S_RCD_TABLE.csv", "W5-G,2198,2018-01-04,2026-11-10,0.215476645644"),
    ("X1 0,216427", "docs/otchety/harj_struct/S_RCD_TABLE.csv", "X1,2198,2018-01-04,2026-11-10,0.216427488745"),
    ("K1 0,243685", "docs/otchety/harj_struct/S_RCD_TABLE.csv", "K1,2198,2018-01-04,2026-11-10,0.243684857367"),
    ("K2 0,218812", "docs/otchety/harj_struct/S_RCD_TABLE.csv", "K2,2198,2018-01-04,2026-11-10,0.218812255065"),
    ("K3 0,219520", "docs/otchety/harj_struct/S_RCD_TABLE.csv", "K3,2198,2018-01-04,2026-11-10,0.219519591779"),
    ("σ_LR 0,0097", "docs/otchety/harj_struct/S_RCD_POWER.csv", "S-RCD,S-RCK,D_M,2198,8,0.00974"),
    ("−0,086 %", "docs/otchety/harj_struct/S_RCD_POWER.csv", "-0.0861998"),
    ("≤ +0,415 %", "docs/otchety/harj_struct/S_RCD_SPEC.md", "≤ +0,415 %"),
    ("≤ +0,50 %", "docs/otchety/harj_struct/S_RCD_SPEC.md", "≤ +0,50 %"),
    ("≤ +1,00 %", "docs/otchety/harj_struct/S_RCD_SPEC.md", "≤ +1,00 %"),
    ("K = 22", "docs/otchety/harj_struct/S_RCD_SPEC.md", "K = 22"),
    ("3,15…4,46", "docs/otchety/harj_struct/S_R_SPEC.md", "3,150…4,458"),
    ("0,0062…0,0448", "docs/otchety/harj_struct/S_R_SPEC.md", "0,0062…0,0448"),
    ("около 12 700 пар", "docs/otchety/harj_struct/NSR2_HYPOTHESES.md", "около 12 700 пар"),
    ("−0,067 %", "docs/resheniya/resheniya.md", "Без m на 0,067 % лучше [−0,243; +0,118]"),
    ("[−0,243; +0,118]", "docs/resheniya/resheniya.md", "[−0,243; +0,118]"),
    ("0,216 из 0,5", "docs/otchety/harj_struct/S_TL_VERIFY.md", "оценка 0,216"),
    ("около 3 %", "docs/resheniya/resheniya.md", "сдвиг уровня C вниз примерно на 3 %"),
]
CAND_LABELS = ["**Механизм.**", "**Отличие от прошлых реализаций.**", "**Данные.**", "**Условие запуска до 2018.**", "**Масштаб (оценка).**", "**Риски.**"]


def txt(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def sections(t: str) -> dict:
    out, cur = {}, None
    for line in t.splitlines():
        m = re.match(r"^## (\d+)\.", line)
        if m:
            cur = int(m.group(1))
        if cur is not None:
            out.setdefault(cur, []).append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def chk_cites() -> list:
    bad, seen = [], set()
    for doc in (ROPT, SPEC, CAND):
        seen |= set(re.findall(r"`((?:models_v2|docs)/[^`:]+:\d+)`", txt(doc)))
    for c in sorted(seen):
        if c not in CITES:
            bad.append(("не в таблице проверки", c))
            continue
        p, n = c.rsplit(":", 1)
        lines = txt(ROOT / p).splitlines()
        if int(n) > len(lines) or CITES[c] not in lines[int(n) - 1]:
            bad.append(("фрагмент не в строке", c, CITES[c]))
    print("cites ok %d/%d" % (len(seen) - len(bad), len(seen)), "bad:", bad)
    return bad


def chk_equiv() -> list:
    sec = sections(txt(ROPT)).get(6, "")
    bad = [] if EQUIV_HEAD in sec else ["нет шапки с осями"]
    rows = [ln for ln in sec.splitlines() if ln.startswith("| ") and "`models_v2/" in ln]
    bad += ["нет строки %s" % r for r in EQUIV_ROWS if not any(r in ln for ln in rows)]
    bad += ["у строки нет 8 столбцов: %s" % ln[:40] for ln in rows if ln.count("|") != 9]
    bad += ["нет вердикта: %s" % v for v in EQUIV_VERDICT if v not in sec]
    print("equiv ok" if not bad else "equiv FAIL", "строк таблицы %d" % len(rows), bad)
    return bad


def chk_items() -> list:
    sec = sections(txt(SPEC))
    bad = [(i, s) for i, (k, ss) in ITEMS.items() for s in ss if s not in sec.get(k, "")]
    print("items %d/%d" % (len(ITEMS) - len({i for i, _ in bad}), len(ITEMS)), "missing:", bad)
    return bad


def _defined(src: str, name: str) -> bool:
    pat = r"(^def {0}\b|^class {0}\b|^{0}\s*[,=:]|^[A-Za-z_, ]*\b{0}\s*[,=](?!=)|^\s+def {0}\b|^    {0}\s*:|\b{0}\s*=\s)".format(re.escape(name))
    return re.search(pat, src, re.M) is not None


def chk_refs() -> list:
    t, bad, n = txt(SPEC) + txt(ROPT), [], 0
    for p in sorted(set(re.findall(r"models_v2/[\w/]+\.py", t))):
        if "/iv_" in p and not p.endswith("iv_spec_chk.py"):
            continue                                    # новые модули листов — ещё не существуют
        n += 1
        if not (ROOT / p).exists():
            bad.append(p)
    for mod, name in sorted(set(re.findall(r"\b(" + "|".join(MOD) + r")\.([A-Za-z_][A-Za-z0-9_]*)", t))):
        if name == "py":
            continue
        n += 1
        if not _defined(txt(ROOT / MOD[mod]), name):
            bad.append("%s.%s" % (mod, name))
    print("refs ok %d/%d" % (n - len(bad), n), "bad:", bad)
    return bad


def chk_sha() -> list:
    rows = re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{16}) \|$", txt(SPEC), re.M)
    bad = [(p, h) for p, h in rows if hashlib.sha256((ROOT / p).read_bytes()).hexdigest()[:16] != h]
    print("sha ok %d/%d" % (len(rows) - len(bad), len(rows)), "bad:", bad)
    return bad if rows else ["нет таблицы входов"]


def chk_pre() -> list:
    import pandas as pd
    import pyarrow.parquet as pq
    bad = []
    own = {"models_v2/s18/iv_spec_chk.py", "docs/otchety/harj_struct/S_IV_SPEC.md"}
    files = [str(p.relative_to(ROOT)) for pat in ("models_v2/s18/iv_*.py", "tests/test_s18_iv_*", "docs/otchety/harj_struct/S_IV_*") for p in ROOT.glob(pat)]
    bad += ["занят: %s" % f for f in files if f not in own]
    if (ROOT / "data/regen/harj_struct/IV").exists():
        bad.append("каталог data/regen/harj_struct/IV уже есть")
    tree = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", "harj-x1"], capture_output=True, text=True, check=True).stdout.splitlines()
    hit = [p for p in tree if re.search(r"(^|/)(iv_[^/]*\.py|test_s18_iv_[^/]*|S_IV_[^/]*)$|harj_struct/IV/", p)]
    bad += ["в harj-x1: %s" % p for p in hit]
    ids = [ln.split(",", 1)[0] for ln in txt(TRIALS).splitlines()]
    if any(i in IDS for i in ids):
        bad.append("строки S-IV… уже в реестре")
    cp = json.loads(txt(CKPT))
    if any(k.startswith("S.IV.") for k in cp):
        bad.append("ключ S.IV.* уже есть")
    reg = {k: v for k, v in cp.items() if re.match(r"^S\.[A-Za-z0-9]+\.registered$", k)}
    n, nw = max(v["n"] for v in reg.values()), max(v["n_wide"] for v in reg.values())
    if (n, nw) != (868, 3441):
        bad.append("база N %d / %d, в спецификации 868 / 3441" % (n, nw))
    r = pd.read_parquet(ROOT / "data/regen/harj_struct/R/rck.parquet", columns=["d", "F", "pi", "active", "refit_R"])
    if len(r) != 2198 or not (r["F"] > 0).all() or not r["pi"].between(0, 1).all():
        bad.append("rck: строк %d / F ≤ 0 / π вне [0, 1]" % len(r))
    act = r.loc[r["active"], "refit_R"].nunique()
    if act != 75 or pd.to_datetime(r.loc[r["active"], "d"]).min() < pd.Timestamp("2020-08-03"):
        bad.append("активных месяцев S-RCK %d" % act)
    w = pd.read_parquet(ROOT / "data/regen/harj_x1/W5/w5g.parquet", columns=["d", "gap"])
    if not (w["d"].to_numpy() == r["d"].to_numpy()).all() or not set(w["gap"].unique()) <= {0, 1}:
        bad.append("w5g: даты или gap")
    names = set(pq.ParquetFile(ROOT / "data/regen/harj_struct/CM/feat.parquet").schema_arrow.names)
    if not {"rv", "c_m", "p_m", "u_m", "d"} <= names:
        bad.append("feat.parquet без колонок φ4")
    print("rck: строк %d, активных месяцев %d; база N %d, N_wide %d; строк S-IV в реестре %d; занятых путей %d" % (len(r), act, n, nw, sum(i in IDS for i in ids), len(bad)))
    print("pre ok" if not bad else "pre FAIL", bad)
    return bad


def chk_mut() -> list:
    sec = sections(txt(SPEC)).get(11, "")
    rows = {m.group(1): m.group(2) for m in re.finditer(r"^\| (IV-M\d+) \|[^|]+\|[^|]+\| ([^|]+) \|$", sec, re.M)}
    gates = set(re.findall(r"^## ([DMYREO]\.G\d+) ", txt(GIV), re.M))
    bad = [i for i in MUT_REQ if i not in rows or not any(g in gates for g in re.findall(r"\b[DMYREO]\.G\d+", rows[i]))]
    bad += ["%s → %s не в GATES_IV" % (i, g) for i, r in rows.items() for g in re.findall(r"\b[DMYREO]\.G\d+", r) if g not in gates]
    print("mutations %d/%d with gate" % (len(MUT_REQ) - len([b for b in bad if b in MUT_REQ]), len(MUT_REQ)), "bad:", bad, "| всего строк IV-M:", len(rows))
    return bad


def chk_cand() -> list:
    t = txt(CAND)
    parts = re.split(r"^### (К\d)\. ", t, flags=re.M)
    blocks = {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}
    bad = ["нет %s" % k for k in ("К1", "К2", "К3", "К4") if k not in blocks]
    for k, b in blocks.items():
        bad += ["%s: нет %s" % (k, lab) for lab in CAND_LABELS if lab not in b]
        if not re.search(r"`(models_v2|docs)/[^`]+:\d+`", b):
            bad.append("%s: нет ссылки файл:строка в отличии" % k)
        if "оценка" not in b:
            bad.append("%s: масштаб без пометки «оценка»" % k)
    if "## Ранжирование" not in t:
        bad.append("нет ранжирования")
    print("cand %d/4" % (4 - len({b.split(":")[0] for b in bad if b.startswith("К")} | {b for b in bad if b.startswith("нет К")})), "bad:", bad)
    return bad


def chk_nums() -> list:
    t, bad = txt(SPEC) + txt(ROPT) + txt(CAND), []
    for a, f, s in NUMS:
        if a not in t or s not in txt(ROOT / f):
            bad.append((a, f, a in t))
    print("nums ok %d/%d" % (len(NUMS) - len(bad), len(NUMS)), "bad:", bad)
    return bad


def chk_gates() -> list:
    g = txt(GIV)
    decl = set(re.findall(r"^## ([DMYREO]\.G\d+) ", g, re.M))
    want = set()
    for a, l, b in re.findall(r"\b([DMYREO])\.G(\d+)–\1\.G(\d+)", sections(txt(SPEC)).get(11, "")):
        want |= {"%s.G%d" % (a, i) for i in range(int(l), int(b) + 1)}
    bad = ["не объявлен %s" % x for x in sorted(want - decl)] + ["лишний %s" % x for x in sorted(decl - want)]
    for blk in re.split(r"^## [DMYREO]\.G\d+ ", g, flags=re.M)[1:]:
        if not all(k in blk for k in ("CHECK:", "EXPECT:", "EVIDENCE:")):
            bad.append("гейт без CHECK/EXPECT/EVIDENCE")
    print("gates ok" if not bad else "gates FAIL", "объявлено %d, в спецификации %d" % (len(decl), len(want)), bad)
    return bad


def _tree_hash() -> str:
    h = hashlib.sha256()
    for d in ("docs/otchety/harj_struct", "docs/otchety/harj_x1", "data/regen/harj_struct"):
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file():
                h.update(str(p.relative_to(ROOT)).encode() + p.read_bytes())
    return h.hexdigest()


def main(argv: list) -> int:
    fun = {"--cites": chk_cites, "--equiv": chk_equiv, "--items": chk_items, "--refs": chk_refs, "--sha": chk_sha, "--pre": chk_pre,
           "--mut": chk_mut, "--cand": chk_cand, "--nums": chk_nums, "--gates": chk_gates}
    if "--all" in argv:
        h0 = _tree_hash()
        bad = [b for f in fun.values() for b in f()]
        h1 = _tree_hash()
        print("readonly ok" if h0 == h1 else "readonly FAIL (файлы изменились)")
        return 1 if bad or h0 != h1 else 0
    keys = [a for a in argv if a in fun]
    if not keys:
        print(__doc__)
        return 2
    return 1 if any(fun[k]() for k in keys) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
