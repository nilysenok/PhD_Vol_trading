"""S-T-SPEC (Ж-262, Ж-263): проверка внутренней согласованности `docs/otchety/harj_struct/S_T_SPEC.md` до счёта. ТОЛЬКО ЧТЕНИЕ.
Ничего не обучает, прогнозов и метрик не считает, целевую RV не читает: из `rck.parquet` — колонки d, refit_R, active и θ S-RCK;
из `feat.parquet` и `C_sessions.parquet` — только схема (имена колонок); CHECKPOINT и реестр — чтение.
Режимы: --items (9 пунктов поручения), --refs (ссылки модуль.имя и пути кода), --sha (таблица входов), --pre (предпосылки вложения и база N),
--nums (числа прежних рядов против источников), --mut (12 обязательных мутаций с гейтом), --all (всё + хэши каталогов до/после).
Запуск: `python3 -W ignore -m models_v2.s18.t_spec_chk --all`."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "docs/otchety/harj_struct/S_T_SPEC.md"
TRIALS = ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
FEAT = ROOT / "data/regen/harj_struct/CM/feat.parquet"
THETA = ["gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1"]
IDS = ("S-RCKT", "S-RCKTp", "S-RCKTs", "S-RCKT0", "S-RCDT")
MOD = {"c_data": "models_v2/s18/c_data.py", "c_factor": "models_v2/s18/c_factor.py", "c_decomp": "models_v2/s18/c_decomp.py",
       "cm_feat": "models_v2/s18/cm_feat.py", "cm_model": "models_v2/s18/cm_model.py", "cm_layers": "models_v2/s18/cm_layers.py",
       "r_loss": "models_v2/s18/r_loss.py", "r_walk": "models_v2/s18/r_walk.py", "r_walk_ctx": "models_v2/s18/r_walk_ctx.py",
       "r_reg": "models_v2/s18/r_reg.py", "rd_reg": "models_v2/s18/rd_reg.py", "a_eval_stat": "models_v2/s18/a_eval_stat.py",
       "a_eval_spa": "models_v2/s18/a_eval_spa.py", "hv2_dec": "models_v2/s9/hv2_dec.py", "x1_ya_walk": "models_v2/s16/x1_ya_walk.py",
       "de_e1_state": "models_v2/s15/de_e1_state.py", "x1_w5_gap": "models_v2/s16/x1_w5_gap.py", "daily": "models_v2/daily.py",
       "fwd_src": "models_v2/s17/fwd_src.py", "prov4": "models_v2/s4/prov4.py", "v4_ntp_state": "models_v2/s11/v4_ntp_state.py"}
ITEMS = {
    1: ["P0", "P1", "ℓ_s = ‖P1 r‖² − ‖P0 r‖²", "p′_s", "Тождество", "𝓜_T,d(δ)", "Вложение", "SeedSequence([20261112, s])", "s − 252", "без переноса", "Λ = {δ = 0"],
    2: ["C0-a", "C0-b", "2015-01-05", "2017-12-29", "N1.5", "0,8"],
    3: ["## 7. Отличие", "K7", "E8", "Graph-Score", "Z2", "NSR_AUDIT.md"],
    4: ["## 8. PIT", "18:40", "без SBER", "41–53", "15 из 16", "вечерняя"],
    5: ["H-T1", "H-T2", "У1-S", "У5-S", "У6-R", "T-DEC-0", "T-DEC-4", "p Холма < 0,05", "№ 178", "разработочный результат",
        "гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10", "2198"],
    6: ["S.T.registered", "не запускалось", "**868**", "**3441**", "S.T.C0"],
    7: ["T-DATA", "T-WALK", "T-REG/RUN", "T-EVAL", "T-DOC", "models_v2/s18/t_", "data/regen/harj_struct/T/", "S_T_"],
    8: ["T-M1 ", "T-M12 "],
    9: ["Стоп-правило", "≤ 25 мин", "4× оценки"],
}
NUMS = [  # (строка в спецификации, файл-источник, подстрока источника)
    ("S-RCD −0,0862 %", "docs/otchety/harj_struct/S_RCD_POWER.csv", "-0.0861998"),
    ("S-RCKZ −0,0697 %", "docs/otchety/harj_struct/S_Z_TABLE.csv", "0.214876816097,-0.0697428"),
    ("S-B10C −0,0015 %", "docs/otchety/harj_struct/S_B10_TABLE.csv", "0.215023605247,-0.00147"),
    ("σ_LR 0,0097", "docs/otchety/harj_struct/S_RCD_POWER.csv", "S-RCD,S-RCK,D_M,2198,8,0.00974"),
    ("`\"rck\": 7`", "data/regen/harj_struct/R/cost.json", "\"rck\": 7"),
    ("около 11 мин", "docs/otchety/HARJ_HYBRID_SBER_STRUCT_REPORT.md", "около 11 мин"),
    ("θ = 0 в 16 из 75", "docs/otchety/harj_struct/S_RCD_SPEC.md", "θ = 0 в 16"),
    ("≤ +0,415 %", "docs/otchety/harj_struct/S_RCD_SPEC.md", "≤ +0,415 %"),
    ("≤ +0,50 %", "docs/otchety/harj_struct/S_RCD_SPEC.md", "≤ +0,50 %"),
    ("≤ +1,00 %", "docs/otchety/harj_struct/S_RCD_SPEC.md", "≤ +1,00 %"),
    ("K = 22", "docs/otchety/harj_struct/S_RCD_SPEC.md", "K = 22"),
    ("2/(n_cov − 1)", "docs/otchety/harj_struct/S_T_SPEC.md", "2/(n_cov − 1)"),
]
MUT_REQ = ["T-M%d" % i for i in range(1, 13)]


def spec() -> str:
    return SPEC.read_text(encoding="utf-8")


def sections(t: str) -> dict:
    out, cur = {}, None
    for line in t.splitlines():
        m = re.match(r"^## (\d+)\.", line)
        if m:
            cur = int(m.group(1))
        if cur is not None:
            out.setdefault(cur, []).append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def chk_items() -> list:
    t = spec()
    bad = [(i, s) for i, ss in ITEMS.items() for s in ss if s not in t]
    print("items %d/9" % (9 - len({i for i, _ in bad})), "missing:", bad)
    return bad


def _defined(src: str, name: str) -> bool:
    pat = r"(^def {0}\b|^class {0}\b|^{0}\s*[,=:]|^[A-Za-z_, ]*\b{0}\s*[,=](?!=)|^\s+def {0}\b|^    {0}\s*:|\b{0}\s*=\s)".format(re.escape(name))
    return re.search(pat, src, re.M) is not None


def chk_refs() -> list:
    t, bad, n = spec(), [], 0
    for p in sorted(set(re.findall(r"models_v2/[\w/]+\.py", t))):
        if "/t_" in p and not p.endswith("t_spec_chk.py"):
            continue                                    # новые модули листов — ещё не существуют
        n += 1
        if not (ROOT / p).exists():
            bad.append(p)
    for mod, name in sorted(set(re.findall(r"\b(" + "|".join(MOD) + r")\.([A-Za-z_][A-Za-z0-9_]*)", t))):
        if name in ("py",):
            continue
        n += 1
        if not _defined((ROOT / MOD[mod]).read_text(encoding="utf-8"), name):
            bad.append("%s.%s" % (mod, name))
    print("refs ok %d/%d" % (n - len(bad), n), "bad:", bad)
    return bad


def chk_sha() -> list:
    rows = re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{16}) \|$", spec(), re.M)
    bad = [(p, h) for p, h in rows if hashlib.sha256((ROOT / p).read_bytes()).hexdigest()[:16] != h]
    print("sha ok %d/%d" % (len(rows) - len(bad), len(rows)), "bad:", bad)
    return bad if rows else ["нет таблицы входов"]


def chk_pre() -> list:
    import pandas as pd
    import pyarrow.parquet as pq
    bad = []
    r = pd.read_parquet(RCK, columns=["d", "refit_R", "active"] + THETA)
    if len(r) != 2198:
        bad.append("rck строк %d" % len(r))
    g = r.groupby(r["refit_R"].astype("int64"), dropna=False)[THETA].nunique()
    if (g.max(axis=1) > 1).any():
        bad.append("θ S-RCK не постоянен внутри месяца")
    early = r[pd.to_datetime(r["d"]) < pd.Timestamp("2020-08-03")]
    if (early[THETA].to_numpy() != 0).any() or early["active"].any():
        bad.append("θ ≠ 0 или active до 2020-08-03")
    act = r.loc[r["active"], "refit_R"].nunique()
    if act != 75:
        bad.append("активных месяцев S-RCK %d" % act)
    names = set(pq.ParquetFile(FEAT).schema_arrow.names)
    need = {"c", "p", "u", "c_m", "p_m", "u_m", "sp", "sc", "su", "Hp", "seg"}
    if not need <= names:
        bad.append("feat.parquet без колонок %s" % sorted(need - names))
    if pq.ParquetFile(FEAT).metadata.num_rows != 3124:
        bad.append("feat.parquet не 3124 сессии")
    cp = json.loads(CKPT.read_text(encoding="utf-8"))
    reg = {k: v for k, v in cp.items() if re.match(r"^S\.[A-Za-z0-9]+\.registered$", k)}
    n, nw = max(v["n"] for v in reg.values()), max(v["n_wide"] for v in reg.values())
    if "S.T.registered" in cp or "S.T.C0" in cp:
        bad.append("ключ S.T.* уже есть")
    if (n, nw) != (863, 3431):
        bad.append("база N %d / %d, в спецификации 863 / 3431" % (n, nw))
    ids = [ln.split(",", 1)[0] for ln in TRIALS.read_text(encoding="utf-8").splitlines()]
    if any(i in IDS for i in ids):
        bad.append("строки S-RCKT… уже в реестре")
    print("rck: строк %d, активных месяцев %d; feat: 3124 сессии; база N %d, N_wide %d; строк T в реестре %d" % (len(r), act, n, nw, sum(i in IDS for i in ids)))
    print("pre ok" if not bad else "pre FAIL", bad)
    return bad


def chk_nums() -> list:
    t, bad = spec(), []
    for a, f, s in NUMS:
        if a not in t or s not in (ROOT / f).read_text(encoding="utf-8"):
            bad.append((a, f, a in t))
    print("nums ok %d/%d" % (len(NUMS) - len(bad), len(NUMS)), "bad:", bad)
    return bad


def chk_mut() -> list:
    sec = sections(spec()).get(11, "")
    rows = {m.group(1): m.group(2) for m in re.finditer(r"^\| (T-M\d+) \|[^|]+\|[^|]+\| ([^|]+) \|$", sec, re.M)}
    bad = [i for i in MUT_REQ if i not in rows or not re.search(r"\b[DRWEO]\.G\d", rows[i])]
    print("mutations %d/12 with gate" % (12 - len(bad)), "bad:", bad, "| всего строк T-M:", len(rows))
    return bad


def _tree_hash() -> str:
    h = hashlib.sha256()
    for d in ("docs/otchety/harj_struct", "docs/otchety/harj_x1", "data/regen/harj_struct"):
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file():
                h.update(str(p.relative_to(ROOT)).encode() + p.read_bytes())
    return h.hexdigest()


def main(argv: list) -> int:
    fun = {"--items": chk_items, "--refs": chk_refs, "--sha": chk_sha, "--pre": chk_pre, "--nums": chk_nums, "--mut": chk_mut}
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
