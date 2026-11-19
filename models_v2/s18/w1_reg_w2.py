"""W2-REG: правило N волны W2 (Ж-275; роль I). Правило задаёт статистик в `docs/otchety/harj_struct/W2/W2_STAT_PLAN.md` строкой
`W2-N: base_n=933 base_nw=3571 res=R res_w=RW rmax=M` (единый N для G…J: n = base_n + res, n_wide = base_nw + res_w; rmax — рядов на команду; Σ rows всех S.W2.* ≤ res).
Нет плана, строки или поля — отказ (регистрация и check W2 невозможны). Параметры — по плану, без значений по умолчанию."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W2_DOCS, W2_OUT = ROOT / "docs/otchety/harj_struct/W2", ROOT / "data/regen/harj_struct/W2"
W2_PLAN, W2_TEAMS = W2_DOCS / "W2_STAT_PLAN.md", tuple("GHIJ")
W3_DOCS, W3_OUT = ROOT / "docs/otchety/harj_struct/W3", ROOT / "data/regen/harj_struct/W3"
W3_PLAN, W3_TEAMS = W3_DOCS / "W3_STAT_PLAN.md", tuple("KLMN")
KEYS = {"base_n", "base_nw", "res", "res_w", "rmax"}
WAVE_TEAMS = {"W2": "GHIJ", "W3": "KLMN", "W4": "O", "W5": "P", "W6": "Q", "W7": "R", "W8": "STUV", "W9": "X", "W10": "Y", "W11": "Z", "W12": ("AG", "ME", "RK", "CL"), "W13": ("GT",), "W14": ("IT",), "W15": ("DR", "BD", "SV", "HW", "HR", "LB", "BR", "TW", "WP")}  # единая таблица волн после W1: команды (новую волну Wk добавлять сюда; префикс модулей команды X — `w<x>_`)
LATER_TEAMS = tuple(i for w, t in WAVE_TEAMS.items() if w != "W2" for i in tuple(t))      # команды волн ≥ W3: правила W3 (план по волне)
PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}      # ключи предыдущей волны — база (план N: все (n, n_wide) = (base_n, base_nw))
SKIPPED = {"W14": "W13", "W15": "W14"}      # волна → предыдущая волна без регистрации (GT, IT: допуск не пройден; цепочка W15 → W14 → W13): база = N её плана, ключи базы — волны до неё
DOCS_IN_ROOT = ("W14",)      # документы команды лежат в docs/otchety/harj_struct/<ID>/ (IT/), а не в <волна>/<ID>/; план и результаты — в <волна>/


def wave_cfg(wave: str) -> tuple:
    """(команды, каталог документов, каталог выходов, план) волны Wk: `docs/otchety/harj_struct/Wk/Wk_STAT_PLAN.md`, `data/regen/harj_struct/Wk/`."""
    d = ROOT / "docs/otchety/harj_struct" / wave
    return tuple(WAVE_TEAMS[wave]), (d.parent if wave in DOCS_IN_ROOT else d), ROOT / "data/regen/harj_struct" / wave, d / ("%s_STAT_PLAN.md" % wave)


def plan_n(plan: Path | None = None, wave: str = "W2") -> tuple:
    """(n, n_base, n_wide, n_wide_base, rmax, res) из строки `<волна>-N:` плана (W2 — `W2-N:`, W3 — `W3-N:`); иначе SystemExit."""
    plan = plan or wave_cfg(wave)[3]
    if not plan.exists():
        raise SystemExit("нет %s — правило N волны %s не записано, регистрация отказана" % (plan.name, wave))
    m = re.search(r"^%s-N:(.*)$" % wave, plan.read_text(encoding="utf-8"), re.M)
    kv = dict(re.findall(r"(\w+)=(\d+)", m.group(1))) if m else {}
    if not m or set(kv) != KEYS:
        raise SystemExit("%s: нет строки `%s-N: base_n= base_nw= res= res_w= rmax=` — регистрация отказана" % (plan.name, wave))
    v = {a: int(b) for a, b in kv.items()}
    if min(v.values()) < 1 or v["rmax"] > v["res"]:
        raise SystemExit("%s: %s-N некорректна %s — регистрация отказана" % (plan.name, wave, v))
    return v["base_n"] + v["res"], v["base_n"], v["base_nw"] + v["res_w"], v["base_nw"], v["rmax"], v["res"]


def w2_n(cp: dict, rows: int, key: str = "", plan: Path | None = None, wave: str = "W2") -> tuple:
    """(n, n_base, n_wide, n_wide_base) волны W2 / W3; отказы: rows ∉ 1…rmax; нет ключей предыдущей волны (W2: S.W1.*, W3: S.W2.*) или их N ≠ базе, либо чужой ключ выше базы (более поздний блок);
    Σ rows всех S.<волна>.* + свои > res."""
    n, nb, nw, wb, rmax, res = plan_n(plan, wave)
    if not 1 <= rows <= rmax:
        raise SystemExit("rows = %d вне 1…%d — регистрация отказана" % (rows, rmax))
    own, pv, exp = "S.%s." % wave, PREV[wave], (nb, wb)
    cur = wave
    while cur in SKIPPED and not any(a.startswith(pv) and a.endswith(".registered") for a in cp):      # W14: GT, W15: ещё и IT не зарегистрированы (допуск не пройден; N их планов не вычитается, W1 разд. 5, W12 RK)
        sk = SKIPPED[cur]
        n_s, nb_s, nw_s, wb_s = plan_n(wave=sk)[:4]
        if exp != (n_s, nw_s):
            raise SystemExit("база %s: %d / %d ≠ N плана %s %d / %d, у которой нет ключей — регистрация отказана" % (cur, exp[0], exp[1], sk, n_s, nw_s))
        pv, exp, cur = PREV[sk], (nb_s, wb_s), sk      # ключи базы — предыдущей зарегистрированной волны (W12), их N = база плана пропущенной волны
    prev = [k for a, k in cp.items() if a.startswith(pv) and a.endswith(".registered") and isinstance(k, dict)]       # база волны (план W2 разд. 5 п. 2)
    if not prev or any((k.get("n"), k.get("n_wide")) != exp for k in prev) or any(
            isinstance(k, dict) and (k.get("n", 0) > nb or k.get("n_wide", 0) > wb) for a, k in cp.items() if a.endswith(".registered") and not a.startswith(own)):
        raise SystemExit("база волны: нет ключей %s* или N не %d / %d, либо чужой ключ N выше базы — нужна поправка плана" % (pv, exp[0], exp[1]))
    used = sum(k.get("rows", 0) for a, k in cp.items() if a.startswith(own) and a.endswith(".registered") and a != key and isinstance(k, dict))
    if used + rows > res:
        raise SystemExit("резерв волны %s: уже %d + %d > %d — регистрация отказана" % (wave, used, rows, res))
    return n, nb, nw, wb


FIELDS = ("id", "name", "formula", "params", "status")
ROLES = ("main", "abl", "ablx", "ctrl", "fac", "var", "diag", "refit")
CELLS, KINDS, PARTS, COMBINE = ("11", "10", "01", "00", "add"), ("off", "retrain"), ("har", "ml", "aux", "mod"), ("geo", "mean")
STR_OPT = ("role", "kind", "cell", "set", "part", "c00", "refit", "combine", "base", "loss")
CELL_ROLES = ("main", "abl", "fac")      # cell допустим только у них (у main — только 11)


def _bad(msg: str) -> None:
    raise SystemExit("REG.json: %s — регистрация отказана" % msg)


M_OPT = ("abl", "abl1", "amp", "amp_form")       # W3, команда M (план W3 разд. 2): архивные амплитуды 0 и 1, амплитуда поправки
ARCHIVE = ("S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3", "W1-A")      # сохранённые контроли пакета


LIST_OPT = ("base", "vs")      # с W4 (план W4 разд. 2): base — список баз у var; vs — список строк «ряд против базы» у abl/ablx/ctrl/var


def _list_wave(team: str) -> bool:
    """Команда волны ≥ W4: base и vs — списки (в W2/W3 base — строка, vs нет)."""
    w = next((w for w, t in WAVE_TEAMS.items() if team in tuple(t)), "W0")
    return int(w[1:]) >= 4


def _strip(r, team: str):
    """Строка без списковых полей base/vs для _row (волны ≥ W4); их проверяет _lists."""
    return {k: v for k, v in r.items() if not (k in LIST_OPT and _list_wave(team))} if isinstance(r, dict) else r


def _lists(rows: list, team: str) -> None:
    """W4+: base (только у var) — ≥ 2 различных непустых строк; vs (abl/ablx/ctrl/var) — ≥ 1 различных; элементы — id строк манифеста, контроли пакета или сохранённые каналы плана (`Wk-SAVED:`); id строки не в своём списке."""
    if not _list_wave(team):
        return
    wave = next(w for w, t in WAVE_TEAMS.items() if team in tuple(t))
    pl = wave_cfg(wave)[3]
    saved = {a for a in re.findall(r"(\S+?)=", " ".join(re.findall(r"^%s-SAVED:(.*)$" % wave, pl.read_text(encoding="utf-8"), re.M))) } if pl.exists() else set()
    known = {r["id"] for r in rows} | set(ARCHIVE) | saved
    for r in rows:
        for k, roles in (("base", ("var",)), ("vs", ("abl", "ablx", "ctrl", "var"))):
            if k not in r:
                continue
            v = r[k]
            if r.get("role", "main") not in roles:
                _bad("строка %s: поле %s допустимо только у ролей %s" % (r["id"], k, roles))
            if not (isinstance(v, list) and len(v) >= (2 if k == "base" else 1) and all(isinstance(i, str) and i.strip() for i in v) and len(set(v)) == len(v)):
                _bad("строка %s: %s — список %s различных непустых строк" % (r["id"], k, "из ≥ 2" if k == "base" else "из ≥ 1"))
            if r["id"] in v or any(i not in known for i in v):
                _bad("строка %s: %s содержит собственный id или неизвестный ряд %s" % (r["id"], k, [i for i in v if i == r["id"] or i not in known]))


def _m_fields(rows: list) -> None:
    """M: у main обязательны abl, abl1 (разные, оба — контроли пакета), amp (число строго в (0; 1) или "pit"), amp_form ∈ {geo, lin}; у остальных строк этих полей нет."""
    mains = [r for r in rows if r.get("role", "main") == "main"]
    if any(k in r for r in rows if r not in mains for k in M_OPT):
        _bad("поля %s — только у main" % (M_OPT,))
    r = mains[0] if len(mains) == 1 else {}
    if any(k not in r for k in M_OPT):
        _bad("у main команды M обязательны %s" % (M_OPT,))
    a = r["amp"]
    if not ((isinstance(a, (int, float)) and not isinstance(a, bool) and 0 < a < 1) or a == "pit"):
        _bad("amp = %r: нужно число строго в (0; 1) или \"pit\"" % (a,))
    if r["amp_form"] not in ("geo", "lin"):
        _bad("amp_form ∈ (geo, lin)")
    if any(not isinstance(r[k], str) or r[k] not in ARCHIVE for k in ("abl", "abl1")) or r["abl"] == r["abl1"]:
        _bad("abl и abl1 — разные контроли пакета из %s" % (ARCHIVE,))


def _row(r: dict, team: str = "") -> None:
    if not isinstance(r, dict) or not set(FIELDS) <= set(r) or any(not isinstance(r[f], str) or not r[f].strip() for f in FIELDS):
        _bad("строка %r — нужны непустые строковые поля %s" % (r, FIELDS))
    bad = set(r) - set(FIELDS) - set(STR_OPT) - {"aux", "seeds"} - (set(M_OPT) if team == "M" else set())
    if bad:
        _bad("строка %s: поля %s недопустимы (архивная абляция `abl` в W2 запрещена)" % (r["id"], sorted(bad)))
    if any(not isinstance(r[o], str) or not r[o].strip() for o in STR_OPT if o in r):
        _bad("строка %s: поля %s — непустые строки" % (r["id"], STR_OPT))
    for k, vals in (("role", ROLES), ("kind", KINDS), ("cell", CELLS), ("part", PARTS), ("combine", COMBINE)):
        if k in r and r[k] not in vals:
            _bad("строка %s: %s ∈ %s" % (r["id"], k, vals))
    if "aux" in r and not isinstance(r["aux"], bool):
        _bad("строка %s: aux — true/false" % r["id"])
    s = r.get("seeds")
    if "seeds" in r and not (isinstance(s, list) and len(s) >= 3 and len(set(s)) == len(s) and all(isinstance(i, int) and not isinstance(i, bool) for i in s)):
        _bad("строка %s: seeds — список ≥ 3 различных целых" % r["id"])
    if "combine" in r and "seeds" not in r:
        _bad("строка %s: combine без seeds" % r["id"])


def _cells(rows: list, factors, team: str) -> None:
    """Факторный план: cell только у main (11) / abl / fac; в каждом наборе (без set — основной) клетки 11, 10, 01, 00 по одной (+ add не более одной); 00 — строка или c00 у main, не обе."""
    cr = [r for r in rows if "cell" in r]
    for r in cr:
        if r.get("role", "main") not in CELL_ROLES or (r.get("role", "main") == "main" and r["cell"] != "11"):
            _bad("cell у строки %s (роль %s) недопустим" % (r["id"], r.get("role", "main")))
    if (cr or factors is not None) and team not in ("G", "I") + LATER_TEAMS:
        _bad("факторный план (cell, factors) — только у G и I (W3: по плану W3)")
    if team == "I" and not cr:
        _bad("у I факторный план обязателен")
    if not cr:
        return
    if not (isinstance(factors, list) and len(factors) == 2 and all(isinstance(f, str) and f.strip() for f in factors)):
        _bad("при факторном плане нужен factors = [фактор 1, фактор 2]")
    c00 = any("c00" in r and r.get("role", "main") == "main" for r in rows)
    for st in sorted({r.get("set", "") for r in cr}):
        got = [r["cell"] for r in cr if r.get("set", "") == st]
        dup = sorted({c for c in got if got.count(c) > 1})
        miss = [c for c in CELLS[:4] if c not in got and not (c == "00" and c00 and not st)]
        both = bool(c00 and not st and "00" in got)
        if dup or miss or both:
            _bad("набор %r: повторные клетки %s, отсутствуют %s%s" % (st, dup, miss, "; c00 и строка 00 вместе" if both else ""))
    if team == "I" and not any(r["cell"] == "add" and not r.get("set") for r in cr):
        _bad("у I нет клетки add")


def rows_roles(m: dict, reg_sha: str, team: str) -> tuple:
    """W2: -> (rows, note, sha REG.json, roles); поля role/kind/cell/set/part/c00/refit/aux/seeds/combine переносятся в roles ключа (id -> роль-строка или словарь); `factors` — в REG.json под reg_sha256."""
    rows = m["rows"]
    for r in rows:
        _row(_strip(r, team), team)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        _bad("повторный id %s" % sorted({i for i in ids if ids.count(i) > 1}))
    _lists(rows, team)
    if _list_wave(team) and (m.get("factors") is not None or any("cell" in r or "refit" in r or r.get("role") in ("refit", "fac") for r in rows)):
        _bad("W4+: без факторного плана и refit (cell, factors, refit, роли fac/refit недопустимы)")
    role = lambda r: r.get("role", "main")
    nx = sum(role(r) == "ablx" for r in rows)
    if sum(role(r) == "main" for r in rows) != 1 or nx > 1 or (team == "G" and nx != 1):
        _bad("нужна ровно одна main, не больше одной ablx (у G — ровно одна)")
    if any("kind" not in r for r in rows if role(r) in ("abl", "ablx")):
        _bad("у abl и ablx обязателен kind")
    if team == "M":
        _m_fields(rows)
    _cells(rows, m.get("factors"), team)
    nref = sum(role(r) == "refit" or "refit" in r for r in rows)
    if (team == "J" and nref != 1) or (team not in ("J",) + LATER_TEAMS and nref) or nref > 1:
        _bad("refit: у J ровно одна (поле refit у main или роль refit), у других — нет (найдено %d)" % nref)
    if any(r.get("aux") for r in rows if role(r) == "main") and not any(r.get("part") == "aux" for r in rows):
        _bad("aux: true у main требует строки с part = aux")
    roles = {}
    for r in rows:
        ex = {k: v for k, v in r.items() if k not in FIELDS}
        if ex:
            roles[r["id"]] = ex["role"] if list(ex) == ["role"] else ex
    return [tuple(r[f] for f in FIELDS) for r in rows], str(m.get("note", "")), reg_sha, roles
