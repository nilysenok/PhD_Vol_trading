"""W1-EVAL (Ж-274 пп. 6, 8, 9; `docs/otchety/harj_struct/W1/W1_STAT_PLAN.md`): константы плана, роли рядов, N из СВОЕГО ключа и загрузка входов. Константы — ЭТОГО файла (из плана), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение.
Публичное API:
- `V` = "w1-eval-1"; `TEAMS` = A…F; `N_BASE`, `NW_BASE` = 885 / 3475; `RES`, `RES_W` = 48 / 96; `RMAX` = 8; `N_W1`, `NW_W1` = 933 / 3571; `M_WAVE` = 12; `ACTIVE_FROM`; `T_SHA`, `P_SHA` — sha256 дат D_M.
- `CONTROLS` — S-RCK, S-RCD, X1, W5-G, K1, K2, K3; `ROLES` = main / abl / ctrl / var / diag; `abl_of(rows)` — база главной абляции: строка `abl` или архивный контроль из поля `abl` строки main (поправка П1 плана).
- `Paths(root)` — пути (env `W1_ROOT` — копия для проверки): `ckpt`, `w1` (ряды), `rep` (документы), `rck`, `rcd`, `team_dir(X)`, `team_rep(X)`, `summary`, `plan`.
- `registered(cp, X) -> dict`: ключ `S.W1.<X>.registered`; N, N_wide — только из него (не максимум по ключам, № 178; не число строк, № 103); проверка значений плана разд. 5, иначе SystemExit.
- `roles(cp, X, reg_path) -> (rows, remark)`: строки с ролью и базой (разд. 2 плана); источник — `roles` ключа, затем REG.json при совпадении `reg_sha256`, затем REG.json с замечанием.
- `dates_sha(d, tp) -> (sha t⁺, sha пар)`; `load_inputs(X, paths, controls=None, sha=(T_SHA, P_SHA)) -> dict`: ряды команды и контроли на D_M (`F` — прогнозы, `L` — дневные потери строк diag без F); отказ при расхождении d, t_plus, rv с rck, F ≤ 0 / не конечен, parquet без регистрации, id без parquet, коллизии имён.
Волна W2 (`docs/otchety/harj_struct/W2/W2_STAT_PLAN.md`, версия 2): `WAVES` = {W1, W2} (`Wave` — имя, команды, версии, N базы и резерв 12 × 4, m волны 8, роли, контроли); `Paths(root, wave="W2")` — пути `W2/<X>/`, ключи `S.W2.<X>.*`;
роли `ablx`, `fac`, `refit`; поля строки `cell`, `set`, `kind`, `part`, `c00`, `refit`, `aux`, `seeds`, `combine`, верхнее `factors`; контроль `W1-A` (ряд W1-A1, только чтение, QLIKE 0,213957);
`cells(rows) -> {набор: {клетка: id}}` (набор "" — основной); `w2_bad(x, rows, factors)` — правила команд G–J (разд. 2); `runs_of(name, frame, row)` — запуски стохастического ряда (разд. 4а). Для W1 (по умолчанию) всё прежнее."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

V = "w1-eval-1"
TEAMS = ("A", "B", "C", "D", "E", "F")
N_BASE, NW_BASE, RES, RES_W, RMAX, M_WAVE = 885, 3475, 48, 96, 8, 12
N_W1, NW_W1 = N_BASE + RES, NW_BASE + RES_W
N_D, ACTIVE_FROM = 2198, "2020-08-03"
T_SHA = "09e01f40b0b7cad96605f3df411ccba151c7ecdaceac78b8b15114ea9523b5ca"
P_SHA = "eac29f43cafc1add278b50771182b8ec95eadc3dc81f90db7a2a92db562b776d"
CONTROLS = ("S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
ROLES = ("main", "abl", "ctrl", "var", "diag")
ROOT = Path(__file__).resolve().parents[2]
# W2 (W2_STAT_PLAN.md, версия 2)
W1A, W1A_PATH, W1A_Q = "W1-A", "data/regen/harj_struct/W1/A/W1-A1.parquet", 0.213957
LANDMARKS = (("-1%", 0.211817), ("-3%", 0.207538), ("-5%", 0.203259))     # ориентиры Ж-276 п. 3 — не пороги
CELLS, CELL_ADD, FAC_TEAMS = ("11", "10", "01", "00"), "add", ("G", "I")
KINDS, PARTS, COMBINE = ("off", "retrain"), ("har", "ml", "aux", "mod"), ("geo", "mean")
KMIN, TOL_RUNS = 3, 1e-12
W2_FIELDS = ("cell", "set", "kind", "part", "c00", "refit", "aux", "seeds", "combine")


class Wave:
    """Константы волны из её плана (не из данных). `saved` — сохранённые ряды-контроли (имя, путь от корня, QLIKE 6 знаков); `generic` — волна, читаемая из машинных строк плана (с W4)."""

    def __init__(self, name, teams, v, n_base, nw_base, res, res_w, rmax, m_wave, summary_v, roles, controls, saved=(), srck_ref=False, generic=False):
        self.name, self.teams, self.v, self.summary_v, self.roles, self.controls = name, teams, v, summary_v, roles, controls
        self.n_base, self.nw_base, self.res, self.res_w, self.rmax, self.m_wave = n_base, nw_base, res, res_w, rmax, m_wave
        self.n, self.nw = n_base + res, nw_base + res_w
        self.saved, self.srck_ref, self.generic = tuple(saved), srck_ref, generic


SAVED_A = ((W1A, W1A_PATH, W1A_Q),)
W1 = Wave("W1", TEAMS, V, N_BASE, NW_BASE, RES, RES_W, RMAX, M_WAVE, "w1-summary-1", ROLES, CONTROLS)
W2 = Wave("W2", ("G", "H", "I", "J"), "w2-eval-1", N_W1, NW_W1, 48, 96, 12, 8, "w2-summary-1", ROLES + ("ablx", "fac", "refit"), CONTROLS + (W1A,), SAVED_A)
W3 = Wave("W3", ("K", "L", "M", "N"), "w3-eval-1", W2.n, W2.nw, 24, 48, 6, 8, "w3-summary-1", ROLES + ("ablx",), CONTROLS + (W1A,), SAVED_A)   # W3_STAT_PLAN.md разд. 5
WAVES = {"W1": W1, "W2": W2, "W3": W3}
AMP_FORMS, AMP_TEAM = ("geo", "lin"), "M"


def plan_wave(name: str, text: str, prev: Wave) -> Wave:
    """Волна Wk (k ≥ 4) из машинных строк плана (`W4_STAT_PLAN.md` разд. 5): `Wk-N:`, `Wk-TEAMS:`, `Wk-SAVED:`, `Wk-OPT:`; база = N предыдущей волны; иначе SystemExit."""
    def line(tag):
        m = re.findall(r"^%s-%s:(.*)$" % (name, tag), text, re.M)
        if len(m) != 1:
            raise SystemExit("план %s: нужна ровно одна строка `%s-%s:` (есть %d)" % (name, name, tag, len(m)))
        return m[0].split()

    try:
        kv = dict(p.split("=", 1) for p in line("N"))
        nums = {k: int(kv[k]) for k in ("base_n", "base_nw", "res", "res_w", "rmax")}
        if set(kv) != set(nums):
            raise ValueError("лишние поля %s" % sorted(set(kv) - set(nums)))
        teams = tuple(line("TEAMS"))
        saved = []
        for p in line("SAVED"):
            nm, rest = p.split("=", 1)
            path, q = rest.rsplit(":", 1)
            saved.append((nm, path, float(q)))
        opt = dict(p.split("=", 1) for p in line("OPT"))
        m_wave, srck = int(opt["m_wave"]), opt["srck"]
        if set(opt) != {"m_wave", "srck"} or srck not in ("family", "ref") or m_wave < 1:
            raise ValueError("OPT %s" % opt)
    except (ValueError, KeyError) as e:
        raise SystemExit("план %s: машинные строки не разобраны (%s) — отказ" % (name, e))
    bad = [] if (nums["base_n"], nums["base_nw"]) == (prev.n, prev.nw) else ["база %d / %d ≠ N %s %d / %d" % (nums["base_n"], nums["base_nw"], prev.name, prev.n, prev.nw)]
    bad += [] if nums["res"] >= 1 and nums["res_w"] >= nums["res"] and 1 <= nums["rmax"] <= nums["res"] else ["резерв %s" % nums]
    bad += [] if teams and all(len(t) == 1 and t.isalpha() and t.isupper() for t in teams) and len(set(teams)) == len(teams) else ["команды %s" % (teams,)]
    names = [s[0] for s in saved]
    bad += ["сохранённый ряд %r совпадает с контролем или командой" % n for n in names if n in CONTROLS or n in teams] + (["повтор имён сохранённых рядов"] if len(set(names)) != len(names) else [])
    if bad:
        raise SystemExit("план %s: %s — отказ" % (name, "; ".join(bad)))
    return Wave(name, teams, "%s-eval-1" % name.lower(), nums["base_n"], nums["base_nw"], nums["res"], nums["res_w"], nums["rmax"], m_wave, "%s-summary-1" % name.lower(),
                ROLES + ("ablx",), CONTROLS + tuple(names), saved, srck == "ref", True)


def wave_of(w) -> Wave:
    if isinstance(w, Wave):
        return w
    if w in WAVES:
        return WAVES[w]
    m = re.fullmatch(r"W(\d+)", str(w))
    if not (m and int(m.group(1)) >= 4):
        raise SystemExit("волна %r не из %s и не Wk (k ≥ 4)" % (w, tuple(WAVES)))
    plan = ROOT / "docs/otchety/harj_struct" / w / ("%s_STAT_PLAN.md" % w)
    if not plan.exists():
        raise SystemExit("нет %s — волна %s не объявлена" % (plan, w))
    WAVES[w] = plan_wave(w, plan.read_text(encoding="utf-8"), wave_of("W%d" % (int(m.group(1)) - 1)))
    return WAVES[w]


def reg_key(x: str, wave="W1") -> str:
    return "S.%s.%s.registered" % (wave_of(wave).name, x)


def eval_key(x: str, wave="W1") -> str:
    return "S.%s.%s.eval" % (wave_of(wave).name, x)


class Paths:
    def __init__(self, root: Path | None = None, wave="W1"):
        r = Path(root or os.environ.get("W1_ROOT") or ROOT)
        self.wave = wave_of(wave)
        w = self.wave.name
        self.root = r
        self.ckpt = r / "docs/otchety/harj_x1/CHECKPOINT.json"
        self.trials = r / "docs/otchety/harj_x1/ALL_TRIALS.csv"
        self.w1 = r / "data/regen/harj_struct" / w
        self.rep = r / "docs/otchety/harj_struct" / w
        self.rck = r / "data/regen/harj_struct/R/rck.parquet"
        self.rcd = r / "data/regen/harj_struct/RD/rcd.parquet"
        self.w1a = r / W1A_PATH
        self.summary = self.rep / ("%s_SUMMARY.csv" % w)
        self.plan = self.rep / ("%s_STAT_PLAN.md" % w)

    def team_dir(self, x: str) -> Path:
        return self.w1 / x

    def team_rep(self, x: str) -> Path:
        return self.rep / x


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_cp(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def team(x: str, wave="W1") -> str:
    w = wave_of(wave)
    if x not in w.teams:
        raise SystemExit("команда %r не из %s…%s" % (x, w.teams[0], w.teams[-1]))
    return x


def registered(cp: dict, x: str, wave="W1") -> dict:
    """N и N_wide — из своего ключа; значения — по плану разд. 5 (W1: резерв 8 × 6; W2: 12 × 4 — одинаковы для всех команд волны)."""
    w = wave_of(wave)
    k = cp.get(reg_key(team(x, w), w))
    ks = ("n", "n_base", "n_wide", "n_wide_base", "rows")
    if not (isinstance(k, dict) and all(isinstance(k.get(f), int) for f in ks) and isinstance(k.get("ids"), list)):
        raise SystemExit("нет %s с n, n_base, n_wide, n_wide_base, rows, ids — оценка отказана" % reg_key(x, w))
    want = dict(n=w.n, n_base=w.n_base, n_wide=w.nw, n_wide_base=w.nw_base)
    bad = ["%s = %s ≠ %s" % (f, k[f], v) for f, v in want.items() if k[f] != v]
    if not 1 <= k["rows"] <= w.rmax:
        bad.append("rows = %d вне 1…%d" % (k["rows"], w.rmax))
    if len(k["ids"]) != k["rows"] or len(set(k["ids"])) != len(k["ids"]):
        bad.append("ids (%d) ≠ rows (%d) или повторы" % (len(k["ids"]), k["rows"]))
    if bad:
        raise SystemExit("%s противоречит %s_STAT_PLAN.md разд. 5: %s — оценка отказана" % (reg_key(x, w), w.name, "; ".join(bad)))
    return k


def _w2_fields(r: dict) -> dict:
    s = r.get("seeds")
    return dict(cell=str(r.get("cell") or ""), set=str(r.get("set") or ""), kind=str(r.get("kind") or ""), part=str(r.get("part") or ""), c00=str(r.get("c00") or ""),
                refit=str(r.get("refit") or ""), aux=r.get("aux") is True, seeds=list(s) if isinstance(s, list) else ([] if s is None else s), combine=str(r.get("combine") or "geo"),
                abl1=str(r.get("abl1") or ""), amp=r.get("amp"), amp_form=str(r.get("amp_form") or "geo"), vs=r.get("vs") if isinstance(r.get("vs"), list) else ([] if r.get("vs") is None else r.get("vs")))


def _rows_from(manifest: list) -> list:
    """Плана разд. 2: явная `role`; без неё — «кандидат…» → main, первая «контроль…» → abl (только если ни у одной строки нет явной роли abl), прочие «контроль…» → ctrl, иное → var.
    Поля W2 (`W2_FIELDS`) переносятся как есть (у W1 пустые и ни на что не влияют)."""
    out, abl_taken = [], any(r.get("role") == "abl" or r.get("abl") for r in manifest)
    for r in manifest:
        st, role = str(r.get("status", "")), r.get("role")
        if not role:
            role = ("main" if st.startswith("кандидат") else ("ctrl" if abl_taken else "abl") if st.startswith("контроль") else "diag" if st.startswith("диагностика") else "var")
            abl_taken = abl_taken or role == "abl"
        b = r.get("base")
        out.append(dict(id=str(r["id"]), name=str(r.get("name", "")), role=role, base=list(b) if isinstance(b, list) else str(b or "S-RCK"), abl=str(r.get("abl") or ""), **_w2_fields(r)))
    return out


def abl_of(rows: list) -> str:
    """База главной абляции: id строки `abl` или архивный контроль из поля `abl` строки main (поправка П1)."""
    m = [r for r in rows if r["role"] == "main"][0]
    return m["abl"] or [r["id"] for r in rows if r["role"] == "abl"][0]


def ablx_of(rows: list) -> str:
    """Абляция второго вида: своя строка `ablx` или (W3, команда M) архивная амплитуда 1 из поля `abl1` main."""
    m = [r for r in rows if r["role"] == "main"][0]
    return ([r["id"] for r in rows if r["role"] == "ablx"] or [m.get("abl1", "")])[0]


def refit_of(rows: list) -> str:
    m = [r for r in rows if r["role"] == "main"][0]
    return m["refit"] or ([r["id"] for r in rows if r["role"] == "refit"] or [""])[0]


def cells(rows: list) -> dict:
    """Факторный план (W2_STAT_PLAN.md разд. 2): {набор: {клетка: [id]}}; клетка 00 основного набора — строка или архивный контроль из поля `c00` main."""
    out: dict = {}
    for r in rows:
        if r["cell"]:
            out.setdefault(r["set"], {}).setdefault(r["cell"], []).append(r["id"])
    m = [r for r in rows if r["role"] == "main"][0]
    if m["c00"]:
        out.setdefault("", {}).setdefault("00", []).append(m["c00"])
    return out


def cell_ids(rows: list) -> dict:
    """{набор: {клетка: id}} — после проверки w2_bad (по одной на клетку)."""
    return {s: {c: v[0] for c, v in d.items()} for s, d in cells(rows).items()}


def _good_factors(f) -> bool:
    return isinstance(f, list) and len(f) == 2 and all(isinstance(v, str) and v for v in f)


def w2_bad(x: str, rows: list, factors, controls=W2.controls) -> list:
    """Правила команд W2 (разд. 2 версии 2); пустой список — правила выполнены."""
    bad, main = [], [r for r in rows if r["role"] == "main"][0]
    cs = cells(rows)
    by = {r["role"]: [q for q in rows if q["role"] == r["role"]] for r in rows}
    abl, ablx = by.get("abl", []), by.get("ablx", [])
    bad += ["команда %s: архивная абляция %r запрещена в W2 (только своя строка abl)" % (x, main["abl"])] if main["abl"] else []
    bad += ["поле abl1/amp у %s — не из плана W2 (только W3, команда M)" % r["id"] for r in rows if r.get("abl1") or r.get("amp") is not None]
    bad += ["cell %r у %s не из %s" % (r["cell"], r["id"], CELLS + (CELL_ADD,)) for r in rows if r["cell"] and r["cell"] not in CELLS + (CELL_ADD,)]
    bad += ["cell у строки %s роли %s" % (r["id"], r["role"]) for r in rows if r["cell"] and r["role"] not in ("main", "abl", "fac")]
    bad += ["роль fac без cell у %s" % r["id"] for r in rows if r["role"] == "fac" and not r["cell"]]
    bad += ["set у строки %s не fac" % r["id"] for r in rows if r["set"] and r["role"] != "fac"]
    bad += ["kind %r у %s: нужен %s" % (r["kind"], r["id"], "/".join(KINDS)) for r in abl + ablx if r["kind"] not in KINDS]
    bad += ["kind %r у %s роли %s" % (r["kind"], r["id"], r["role"]) for r in rows if r["kind"] and (r["kind"] not in KINDS or r["role"] not in ("abl", "ablx", "ctrl", "fac"))]
    bad += ["part %r у %s не из %s" % (r["part"], r["id"], PARTS) for r in rows if r["part"] and r["part"] not in PARTS]
    bad += ["поле %s у не-main строки %s" % (f, r["id"]) for r in rows for f in ("c00", "refit", "aux") if r[f] and r["role"] != "main"]
    bad += ["seeds у %s: нужен список ≥ %d разных целых" % (r["id"], KMIN) for r in rows if r["seeds"] and not (isinstance(r["seeds"], list) and len(r["seeds"]) >= KMIN
                                                                                                         and all(isinstance(s, int) and not isinstance(s, bool) for s in r["seeds"]) and len(set(r["seeds"])) == len(r["seeds"]))]
    bad += ["combine %r у %s не из %s" % (r["combine"], r["id"], COMBINE) for r in rows if r["combine"] not in COMBINE]
    bad += [] if len(abl) == 1 else ["нужна ровно одна своя строка abl, есть %d" % len(abl)]
    bad += [] if len(ablx) <= 1 else ["ablx больше одной"]
    if abl and ablx and abl[0]["kind"] == ablx[0]["kind"]:
        bad.append("abl и ablx одного вида %r (нужны off и retrain)" % abl[0]["kind"])
    if x == "G" and not ablx:
        bad.append("команда G: нужны обе абляции — при фиксированных параметрах (off) и сопоставимое переобучение (retrain) (Ж-276 п. 4)")
    if main["aux"] and not any(r["part"] == "aux" for r in rows):
        bad.append("aux: true у main, но нет строки с part = aux (без вспомогательной M10-задачи)")
    if cs and x not in FAC_TEAMS:
        bad.append("факторный план у команды %s (допустим только у %s)" % (x, "/".join(FAC_TEAMS)))
    if x == "I" and "" not in cs:
        bad.append("команда I: факторный план обязателен (нет клеток основного набора)")
    bad += ["c00 %r не контроль пакета" % main["c00"]] if main["c00"] and main["c00"] not in controls else []
    for s, c in cs.items():
        need = CELLS + ((CELL_ADD,) if x == "I" and s == "" else ())
        ok = all(len(c.get(k, [])) == 1 for k in need) and set(c) <= set(CELLS + (CELL_ADD,)) and all(len(v) == 1 for v in c.values())
        bad += [] if ok else ["набор клеток %r: %s (нужно по одной клетке %s)" % (s, c, ", ".join(need))]
    if "" in cs:
        bad += [] if main["cell"] == "11" else ["main %s: cell %r ≠ '11'" % (main["id"], main["cell"])]
        bad += [] if _good_factors(factors) else ["factors: нужен список двух имён факторов"]
    elif main["cell"]:
        bad.append("cell у main без факторного плана")
    if x == "I" and abl and not (abl[0]["cell"] == CELL_ADD and abl[0]["kind"] == "retrain"):
        bad.append("команда I: главная абляция — клетка add (простая сумма) с kind = retrain")
    if x != "I" and abl and abl[0]["cell"] == "11":       # план W2 разд. 2: fac — клетки, не являющиеся main / abl; abl — любая клетка, кроме 11 (поправка 16.11 03:3x)
        bad.append("abl %s: клетка '11' (клетка main)" % abl[0]["id"])
    refit = [r["id"] for r in rows if r["role"] == "refit"] + ([main["refit"]] if main["refit"] else [])
    if x == "J":
        bad += [] if len(refit) == 1 else ["команда J: нужна ровно одна обычная переоценка (refit), есть %s" % refit]
        bad += ["архивная refit %r не контроль пакета" % main["refit"]] if main["refit"] and main["refit"] not in controls else []
    elif refit:
        bad.append("refit у команды %s (только J)" % x)
    return bad


def _amp_ok(a) -> bool:
    return a == "pit" or (isinstance(a, (int, float)) and not isinstance(a, bool) and 0.0 < float(a) < 1.0)


def gen_bad(x: str, rows: list, controls: tuple) -> list:
    """Волны из плана (с W4; `W4_STAT_PLAN.md` разд. 2): правила W3 без команды M и поля `base`-список у var, `vs` у abl/ablx/ctrl/var — базы из контролей, сохранённых рядов или рядов команды."""
    bad, ids = w3_bad(x, rows, controls, amp_team=None), [r["id"] for r in rows]
    ok = set(controls) | set(ids)
    for r in rows:
        if r["vs"] and r["role"] not in ("abl", "ablx", "ctrl", "var"):
            bad.append("vs у строки %s роли %s" % (r["id"], r["role"]))
        lst = (r["base"] if isinstance(r["base"], list) else []) + (r["vs"] if isinstance(r["vs"], list) else ["?"])
        bad += ["база %r у %s: не контроль, не сохранённый ряд и не ряд команды (или сам ряд)" % (b, r["id"]) for b in lst if not isinstance(b, str) or b not in ok or b == r["id"]]
        bad += ["список баз у %s роли %s (только var)" % (r["id"], r["role"])] if isinstance(r["base"], list) and r["role"] != "var" else []
        bad += ["пустой или повторный список баз у %s" % r["id"]] if (isinstance(r["base"], list) and (not r["base"] or len(set(r["base"])) != len(r["base"]))) or len(set(map(str, r["vs"] or []))) != len(r["vs"] or []) else []
    return bad


def w3_bad(x: str, rows: list, controls=W3.controls, amp_team=AMP_TEAM) -> list:
    """Правила команд W3 (W3_STAT_PLAN.md разд. 2): без факторного плана и refit; своя абляция с kind у K, L, N; у M — архивные амплитуды 0 и 1 (`abl`, `abl1`), `amp`, `amp_form`."""
    bad, main = [], [r for r in rows if r["role"] == "main"][0]
    by = {q: [r for r in rows if r["role"] == q] for q in ("abl", "ablx")}
    bad += ["поле %s у %s — нет в плане W3" % (f, r["id"]) for r in rows for f in ("cell", "set", "c00", "refit") if r[f]]
    bad += ["поле %s у не-main строки %s" % (f, r["id"]) for r in rows for f in ("aux", "abl1") if r[f] and r["role"] != "main"]
    bad += ["поле amp у не-main строки %s" % r["id"] for r in rows if r["amp"] is not None and r["role"] != "main"]
    bad += ["kind %r у %s роли %s" % (r["kind"], r["id"], r["role"]) for r in rows if r["kind"] and (r["kind"] not in KINDS or r["role"] not in ("abl", "ablx", "ctrl"))]
    bad += ["part %r у %s не из %s" % (r["part"], r["id"], PARTS) for r in rows if r["part"] and r["part"] not in PARTS]
    bad += ["seeds у %s: нужен список ≥ %d разных целых" % (r["id"], KMIN) for r in rows if r["seeds"] and not (isinstance(r["seeds"], list) and len(r["seeds"]) >= KMIN
                                                                                                         and all(isinstance(s, int) and not isinstance(s, bool) for s in r["seeds"]) and len(set(r["seeds"])) == len(r["seeds"]))]
    bad += ["combine %r у %s не из %s" % (r["combine"], r["id"], COMBINE) for r in rows if r["combine"] not in COMBINE]
    bad += [] if len(by["ablx"]) <= 1 else ["ablx больше одной"]
    if main["aux"] and not any(r["part"] == "aux" for r in rows):
        bad.append("aux: true у main, но нет строки с part = aux")
    if x == amp_team:
        bad += [] if main["abl"] in controls else ["команда M: амплитуда 0 — архивный контроль полем abl у main, есть %r" % main["abl"]]
        bad += [] if main["abl1"] in controls and main["abl1"] != main["abl"] else ["команда M: амплитуда 1 — архивный контроль полем abl1 (≠ abl), есть %r" % main["abl1"]]
        bad += [] if _amp_ok(main["amp"]) else ["команда M: amp %r — нужно число строго в (0; 1) или \"pit\"" % (main["amp"],)]
        bad += [] if main["amp_form"] in AMP_FORMS else ["команда M: amp_form %r не из %s" % (main["amp_form"], AMP_FORMS)]
        bad += ["команда M: своя строка %s роли %s вместо архивных амплитуд" % (r["id"], r["role"]) for r in by["abl"] + by["ablx"]]
    else:
        bad += ["команда %s: архивная абляция %r запрещена (только своя строка abl)" % (x, main["abl"])] if main["abl"] else []
        bad += ["команда %s: поля abl1/amp только у M" % x] if main["abl1"] or main["amp"] is not None else []
        bad += [] if len(by["abl"]) == 1 else ["нужна ровно одна своя строка abl, есть %d" % len(by["abl"])]
        bad += ["kind %r у %s: нужен %s" % (r["kind"], r["id"], "/".join(KINDS)) for r in by["abl"] + by["ablx"] if r["kind"] not in KINDS]
        if by["abl"] and by["ablx"] and by["abl"][0]["kind"] == by["ablx"][0]["kind"]:
            bad.append("abl и ablx одного вида %r (нужны off и retrain)" % by["abl"][0]["kind"])
    return bad


def amp_check(main: dict, F: dict, frame_main: pd.DataFrame) -> None:
    """W3, M (разд. 2): конечный прогноз = (geo) F₀^(1−a)·F₁^a или (lin) (1−a)F₀ + aF₁ на всех датах, отн. 1e-12; a — число плана или колонка `a` (pit)."""
    f0, f1, f = F[main["abl"]], F[main["abl1"]], F[main["id"]]
    if main["amp"] == "pit":
        if "a" not in frame_main:
            raise SystemExit("%s: amp = pit, но нет колонки a — оценка отказана" % main["id"])
        a = frame_main["a"].to_numpy(float)
        if not (np.isfinite(a).all() and (a > 0).all() and (a < 1).all()):
            raise SystemExit("%s: колонка a не строго в (0; 1) — оценка отказана" % main["id"])
    else:
        a = float(main["amp"])
    want = np.exp((1 - a) * np.log(f0) + a * np.log(f1)) if main["amp_form"] == "geo" else (1 - a) * f0 + a * f1
    if not np.allclose(f, want, rtol=TOL_RUNS, atol=0.0):
        raise SystemExit("%s: F ≠ %s-интерполяции %s (a = 0) и %s (a = 1) с a = %s (отн. 1e-12) — оценка отказана" % (main["id"], main["amp_form"], main["abl"], main["abl1"], main["amp"]))


def _w2_fill(rows: list, reg_path: Path, k: dict) -> None:
    """Поля W2, которых нет в `roles` ключа, — из REG.json (только при совпадении reg_sha256, если он записан)."""
    if not reg_path.exists():
        return
    if k.get("reg_sha256") and k["reg_sha256"] != sha(reg_path):
        raise SystemExit("%s изменён после регистрации (reg_sha256 ключа не совпал) — оценка отказана" % reg_path.name)
    src = {str(r["id"]): r for r in json.loads(reg_path.read_text(encoding="utf-8"))["rows"]}
    kr = k["roles"] if isinstance(k.get("roles"), dict) else {}
    for r in rows:
        own = kr.get(r["id"]) if isinstance(kr.get(r["id"]), dict) else {}
        r.update({f: v for f, v in _w2_fields(src.get(r["id"], {})).items() if f not in own})


def factors_of(k: dict, reg_path: Path):
    if "factors" in k:
        return k["factors"]
    return json.loads(reg_path.read_text(encoding="utf-8")).get("factors") if reg_path.exists() else None


def roles(cp: dict, x: str, reg_path: Path, wave="W1") -> tuple:
    w = wave_of(wave)
    k, remark = registered(cp, x, w), ""
    if isinstance(k.get("roles"), (list, dict)) and k["roles"]:          # пустые `roles` ключа = ролей нет → правило разд. 2 по REG.json (sha сверяется ниже)
        src = k["roles"]
        src = [dict(id=i, **(v if isinstance(v, dict) else dict(role=v))) for i, v in src.items()] if isinstance(src, dict) else src
        rows = _rows_from(src)
        names = {r["id"]: r["name"] for r in (json.loads(reg_path.read_text(encoding="utf-8"))["rows"] if reg_path.exists() else [])}
        for r in rows:
            r["name"] = r["name"] or names.get(r["id"], "")
        if w is not W1:
            _w2_fill(rows, reg_path, k)
    else:
        if not reg_path.exists():
            raise SystemExit("нет ролей в ключе и нет %s — оценка отказана" % reg_path)
        if k.get("reg_sha256") and k["reg_sha256"] != sha(reg_path):
            raise SystemExit("%s изменён после регистрации (reg_sha256 ключа не совпал) — оценка отказана" % reg_path.name)
        if not k.get("reg_sha256"):
            remark = "роли не закреплены ключом регистрации (взяты из REG.json)"
        rows = _rows_from(json.loads(reg_path.read_text(encoding="utf-8"))["rows"])
    ids = [r["id"] for r in rows]
    bad = [] if sorted(ids) == sorted(k["ids"]) else ["id манифеста %s ≠ id ключа %s" % (ids, k["ids"])]
    cnt = {q: sum(r["role"] == q for r in rows) for q in w.roles}
    arch = [r["abl"] for r in rows if r["role"] == "main" and r["abl"]]
    bad += [] if cnt["main"] == 1 and cnt["abl"] + len(arch) == 1 else ["main %d, abl %d, архивная абляция %s (нужно: один main и одна абляция)" % (cnt["main"], cnt["abl"], arch)]
    bad += ["архивная абляция %r не из контролей %s" % (a, w.controls) for a in arch if a not in w.controls]
    bad += ["поле abl у не-main строки %s" % r["id"] for r in rows if r["abl"] and r["role"] != "main"]
    bad += ["неизвестная роль %r у %s" % (r["role"], r["id"]) for r in rows if r["role"] not in w.roles]
    bad += ["id %s совпадает с именем контроля" % i for i in ids if i in w.controls]
    bad += ["база %r у %s не контроль и не ряд команды" % (r["base"], r["id"]) for r in rows if r["role"] == "var" and not (w.generic and isinstance(r["base"], list)) and r["base"] not in w.controls + tuple(ids)]
    if w is W2 and not bad:
        bad += w2_bad(x, rows, factors_of(k, reg_path), w.controls)
    if w is W3 and not bad:
        bad += w3_bad(x, rows, w.controls)
    if w.generic and not bad:
        bad += gen_bad(x, rows, w.controls)
    if bad:
        raise SystemExit("роли команды %s: %s — оценка отказана" % (x, "; ".join(bad)))
    return rows, remark


def dates_sha(d, tp) -> tuple:
    t = pd.DatetimeIndex(tp).strftime("%Y-%m-%d")
    dd = pd.DatetimeIndex(d).strftime("%Y-%m-%d")
    return (hashlib.sha256(("\n".join(t) + "\n").encode()).hexdigest(), hashlib.sha256(("\n".join(dd + "," + t) + "\n").encode()).hexdigest())


def frame(name: str, p: Path, rk: pd.DataFrame, diag: bool = False) -> pd.DataFrame:
    """d, t_plus, rv побитно = rck; F конечен и > 0. Строка `diag` без F — колонка `loss` (конечна, ≥ 0; поправка П1 п. 2)."""
    a = pd.read_parquet(p)
    loss_only = diag and "F" not in a and "loss" in a
    miss = [c for c in ("d", "t_plus", "rv") + (() if loss_only else ("F",)) if c not in a]
    if miss:
        raise SystemExit("%s: нет колонок %s" % (name, ", ".join(miss)))
    ok = len(a) == len(rk) and (pd.DatetimeIndex(a["d"]) == pd.DatetimeIndex(rk["d"])).all() and (pd.DatetimeIndex(a["t_plus"]) == pd.DatetimeIndex(rk["t_plus"])).all()
    if not (ok and np.array_equal(a["rv"].to_numpy(float), rk["rv"].to_numpy(float))):
        raise SystemExit("%s: d, t_plus или rv ≠ rck.parquet побитно — оценка отказана" % name)
    if loss_only:
        v = a["loss"].to_numpy(float)
        if not (np.isfinite(v).all() and (v >= 0).all()):
            raise SystemExit("%s: loss не конечна или < 0 — оценка отказана" % name)
        return a
    f = a["F"].to_numpy(float)
    if not (np.isfinite(f).all() and (f > 0).all()):
        raise SystemExit("%s: F не конечен или ≤ 0 на %d датах — оценка отказана" % (name, int((~(np.isfinite(f) & (f > 0))).sum())))
    return a


def runs_of(name: str, a: pd.DataFrame, row: dict):
    """Разд. 4а: запуски F_s<seed> стохастического ряда; F обязан равняться объявленному объединению (лучший seed не выбирается). None — ряд без seeds."""
    if not row.get("seeds"):
        return None
    cols = ["F_s%d" % s for s in row["seeds"]]
    miss = [c for c in cols if c not in a]
    if miss or "F" not in a:
        raise SystemExit("%s: нет колонок запусков %s — оценка отказана" % (name, ", ".join(miss) or "F"))
    R = np.vstack([a[c].to_numpy(float) for c in cols])
    if not (np.isfinite(R).all() and (R > 0).all()):
        raise SystemExit("%s: запуски не конечны или ≤ 0 — оценка отказана" % name)
    comb = np.exp(np.log(R).mean(axis=0)) if row["combine"] == "geo" else R.mean(axis=0)
    if not np.allclose(a["F"].to_numpy(float), comb, rtol=TOL_RUNS, atol=0.0):
        raise SystemExit("%s: F ≠ объявленному объединению %s запусков %s (отн. 1e-12) — оценка отказана" % (name, row["combine"], row["seeds"]))
    return R


def real_controls(rk: pd.DataFrame) -> dict:
    """K1, K2, K3, X1, W5-G — загрузчик окна M (как `rr_eval_cfg.load_inputs`); только чтение."""
    from models_v2.s16 import x1_w8_diag_core as K
    x = K.load()
    if not (len(x) == len(rk) and np.array_equal(rk["rv"].to_numpy(float), x["rv"].to_numpy(float)) and (pd.DatetimeIndex(rk["d"]) == pd.DatetimeIndex(x["d"])).all()):
        raise SystemExit("окно M расходится с rck.parquet")
    return {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "X1": x["F"], "W5-G": x["W5G"]}


def load_inputs(x: str, paths: Paths | None = None, controls=None, sha_want: tuple = (T_SHA, P_SHA)) -> dict:
    ps = paths or Paths()
    w = ps.wave
    cp = read_cp(ps.ckpt)
    k = registered(cp, x, w)
    rows, remark = roles(cp, x, ps.team_rep(x) / "REG.json", w)
    rk = pd.read_parquet(ps.rck)
    if len(rk) != N_D or dates_sha(rk["d"], rk["t_plus"]) != tuple(sha_want):
        raise SystemExit("rck.parquet: не 2198 пар или sha дат ≠ пакету — оценка отказана")
    td = ps.team_dir(x)
    have = sorted(p.stem for p in td.glob("*.parquet")) if td.exists() else []
    ids = [r["id"] for r in rows]
    extra, miss = sorted(set(have) - set(ids)), sorted(set(ids) - set(have))
    if extra or miss:
        raise SystemExit("команда %s: parquet без регистрации %s, зарегистрированные без parquet %s — оценка отказана" % (x, extra, miss))
    rl = {r["id"]: r["role"] for r in rows}
    frames = {i: frame(i, td / (i + ".parquet"), rk, rl[i] == "diag") for i in ids}
    frames["S-RCK"], frames["S-RCD"] = frame("S-RCK", ps.rck, rk), frame("S-RCD", ps.rcd, rk)
    extra_in = [ps.root / rel for _, rel, _ in w.saved]           # W2, W3: только W1-A1 (как прежде); с W4 — строка `Wk-SAVED:` плана
    for (nm, _, _), p in zip(w.saved, extra_in):
        frames[nm] = frame(nm, p, rk)
    F = {n: a["F"].to_numpy(float) for n, a in frames.items() if "F" in a}
    L = {n: a["loss"].to_numpy(float) for n, a in frames.items() if "F" not in a}
    for n, v in (controls(rk) if controls else real_controls(rk)).items():
        v = np.asarray(v, float)
        if not (len(v) == N_D and np.isfinite(v).all() and (v > 0).all()):
            raise SystemExit("контроль %s: не 2198 конечных положительных значений" % n)
        F[n] = v
    ins = {str(p.relative_to(ps.root)) if ps.root in p.parents else str(p): sha(p) for p in [td / (i + ".parquet") for i in ids] + [ps.rck, ps.rcd, ps.team_rep(x) / "REG.json"] + extra_in if p.exists()}
    out = dict(team=x, rows=rows, remark=remark, key=k, N=k["n"], N_wide=k["n_wide"], rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]),
               F=F, L=L, frames=frames, inputs=ins)
    if w is W3 and x == AMP_TEAM:
        m = [r for r in rows if r["role"] == "main"][0]
        amp_check(m, F, frames[m["id"]])
    if w is not W1:
        for nm, rel, q0 in (w.saved if controls is None else ()):
            r = out["rv"] / F[nm]
            q = float(np.mean(r - np.log(r) - 1.0))
            if round(q, 6) != q0:
                raise SystemExit("%s: QLIKE %.6f ≠ %.6f (план волны) — оценка отказана" % (Path(rel).name, q, q0))
        out.update(wave=w, factors=factors_of(k, ps.team_rep(x) / "REG.json"), runs={r["id"]: runs_of(r["id"], frames[r["id"]], r) for r in rows if r["role"] != "diag" or "F" in frames[r["id"]]})
    return out
