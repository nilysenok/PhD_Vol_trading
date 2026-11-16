"""W1-REG (Ж-274 п. 6; роль I): единственный регистратор волны W1, команды X ∈ A…F. По образцу `rr_reg`.
Вход команды: `docs/otchety/harj_struct/W1/<X>/REG.json` = {"team": "<X>", "card_sha256": sha256(CARD.md), "rows": [{"id","name","formula","params","status"}, ...], "note": "..." (необяз.)}.
Выходы команды: `data/regen/harj_struct/W1/<X>/` (любой файл там = «реестр позже прогона»).
`register(team, ...) -> rows`: отказы ДО любой записи: team ∉ A…F; нет/кривой REG.json; card_sha256 ≠ sha CARD.md; пустые поля, дубль id; id уже в реестре; ключ S.W1.<X>.registered уже есть;
в каталоге выходов есть файлы; формат CHECKPOINT чужой (indent 1, sorted keys). Строки дописываются одной `registered_at`; ключ сливается по свежему содержимому:
{n, n_base, n_wide, n_wide_base, rows, ids, roles, card_sha256, reg_sha256, plan_sha256, note, registered_at, prior_bytes, prior_sha256}.
N: `w1_n(cp, rows)` по `W1_STAT_PLAN.md` разд. 5 — единые 933 / 3571 (база 885 / 3475 + резерв 48 / 96); отказы: rows ∉ 1…8, база S.RR ≠ 885 / 3475, Σ rows всех S.W1.* + свои > 48.
Необязательные поля строки REG.json `role` (main/abl/ctrl/var/diag), `base`, `abl` — в ключ `roles`: id → роль (строка) или {role, base, abl} (формат читает `w1_eval_cfg.roles`); в ALL_TRIALS — прежние пять колонок.
`check(team, ...) -> list` — только чтение, по id, не по позиции (№ 164). `require(team, cfg)` — сторож «реестр до прогона».
Волна W2 (Ж-275): `--wave W2` — команды G…J, документы `docs/otchety/harj_struct/W2/<X>/`, выходы `data/regen/harj_struct/W2/<X>/`, ключ `S.W2.<X>.registered`; N — по строке `W2-N:` из `W2/W2_STAT_PLAN.md`
(`W2-N: base_n=933 base_nw=3571 res=R res_w=RW rmax=M`; n = base_n + res, n_wide = base_nw + res_w; единый N; Σ rows всех S.W2.* ≤ res); нет плана или строки — регистрация и check отказаны. Без `--wave` — W1, поведение прежнее.
Волна W3 (Ж-278): `--wave W3` — команды K…N, пути `W3/`, ключ `S.W3.<X>.registered`, строка `W3-N:` плана `W3/W3_STAT_PLAN.md` (формат как W2-N); база — ключи `S.W2.*` с N = base; поля строк — как W2.
Запуск: python3 -W ignore -m models_v2.s18.w1_reg [--wave W2|W3]--check X | --dry-run X [--demo] | --register X (боевая — только координатор)"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import r_reg as R0
from models_v2.s18 import w1_reg_w2 as W2

ROOT, COLS, TRIALS, CKPT, now_text = R0.ROOT, R0.COLS, R0.TRIALS, R0.CKPT, R0.now_text
TEAMS = tuple("ABCDEF")
DOCS, OUT = ROOT / "docs/otchety/harj_struct/W1", ROOT / "data/regen/harj_struct/W1"
FIELDS = ("id", "name", "formula", "params", "status")
OPT, ROLES = ("role", "base", "abl"), ("main", "abl", "ctrl", "var", "diag")
PLAN = DOCS / "W1_STAT_PLAN.md"
W1_BASE_N, W1_BASE_NW, W1_RES, W1_RES_W, W1_RMAX = 885, 3475, 48, 96, 8
_W1 = (TEAMS, DOCS, OUT, PLAN, W1_BASE_N, W1_BASE_NW, W1_RES, W1_RES_W, W1_RMAX)
WAVE = ["W1"]
_read, _dump, _t, _sha = R0._read, R0._dump, R0._t, R0._sha


def use_wave(wave: str = "W1", plan: Path | None = None) -> None:
    """Переключает модуль на волну (глобальное состояние процесса): W1 — прежние значения; W2 — команды G…J, пути `W2/`, N из `W2-N:` плана (нет плана/строки — SystemExit, модуль остаётся прежним)."""
    global TEAMS, DOCS, OUT, PLAN, W1_BASE_N, W1_BASE_NW, W1_RES, W1_RES_W, W1_RMAX
    if wave != "W1" and wave not in W2.WAVE_TEAMS:
        raise SystemExit("волна %r ∉ W1, %s" % (wave, ", ".join(W2.WAVE_TEAMS)))
    if wave == "W1":
        TEAMS, DOCS, OUT, PLAN, W1_BASE_N, W1_BASE_NW, W1_RES, W1_RES_W, W1_RMAX = _W1
    else:
        t, d, o, p = W2.wave_cfg(wave)
        pl = plan or p
        n, nb, nw, wb, rmax, res = W2.plan_n(pl, wave)
        TEAMS, DOCS, OUT, PLAN = t, d, o, pl
        W1_BASE_N, W1_BASE_NW, W1_RES, W1_RES_W, W1_RMAX = nb, wb, res, nw - wb, rmax
    WAVE[0] = wave


def key_of(team: str) -> str:
    return "S.%s.%s.registered" % (WAVE[0], team)


def _team(team: str) -> str:
    if team not in TEAMS:
        raise SystemExit("команда %r ∉ %s — регистрация отказана" % (team, "A…F" if WAVE[0] == "W1" else "…".join(TEAMS[:1] + TEAMS[-1:]) if len(TEAMS) > 1 else TEAMS[0]))
    return team


def _paths(team: str, docs: Path | None, out: Path | None) -> tuple:
    return (docs or DOCS / team), (out or OUT / team)


def load_reg(team: str, docs: Path) -> tuple:
    """-> (rows, note, sha REG.json, roles); необязательные поля строки role (main/abl/ctrl/var/diag), base, abl; отказ при кривом манифесте или sha карточки."""
    reg, card = docs / "REG.json", docs / "CARD.md"
    if not reg.exists() or not card.exists():
        raise SystemExit("нет %s или %s — регистрация отказана" % (reg.name, card.name))
    m = json.loads(reg.read_text(encoding="utf-8"))
    if m.get("team") != team or not isinstance(m.get("rows"), list) or not m["rows"]:
        raise SystemExit("REG.json: team ≠ %s или нет rows" % team)
    if m.get("card_sha256") != _sha(card):
        raise SystemExit("REG.json: card_sha256 ≠ sha256 CARD.md — регистрация отказана")
    if WAVE[0] in W2.WAVE_TEAMS:
        return W2.rows_roles(m, _sha(reg), team)
    rows, roles = [], {}
    for r in m["rows"]:
        if not isinstance(r, dict) or not set(FIELDS) <= set(r) or set(r) - set(FIELDS) - set(OPT) or any(not isinstance(r[f], str) or not r[f].strip() for f in FIELDS + tuple(o for o in OPT if o in r)):
            raise SystemExit("REG.json: строка %r — нужны непустые строковые поля %s (необязательно %s)" % (r, FIELDS, OPT))
        if r.get("role", "main") not in ROLES:
            raise SystemExit("REG.json: строка %s — role ∈ %s" % (r["id"], ROLES))
        rows.append(tuple(r[f] for f in FIELDS))
        extra = {o: r[o] for o in OPT if o in r}
        if extra:       # только role -> строка; иначе словарь {role, base, abl} (читает w1_eval_cfg.roles)
            roles[r["id"]] = r["role"] if list(extra) == ["role"] else extra
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("REG.json: повторный id %s" % sorted({i for i in ids if ids.count(i) > 1}))
    return rows, str(m.get("note", "")), _sha(reg), roles


def _outs(out: Path) -> list:
    return sorted(p.name for p in out.rglob("*") if p.is_file()) if out.exists() else []


def w1_n(cp: dict, rows: int, key: str = "") -> tuple:
    """(n, n_base, n_wide, n_wide_base) по W1_STAT_PLAN.md разд. 5: единые 933 / 3571 для всех команд (база 885 / 3475 + резерв 48 / 96). При use_wave("W2") — по плану W2."""
    if WAVE[0] in W2.WAVE_TEAMS:
        return W2.w2_n(cp, rows, key, PLAN, WAVE[0])
    if not 1 <= rows <= W1_RMAX:
        raise SystemExit("rows = %d вне 1…%d — регистрация отказана" % (rows, W1_RMAX))
    b = cp.get("S.RR.registered") or {}
    if b.get("n") != W1_BASE_N or b.get("n_wide") != W1_BASE_NW:
        raise SystemExit("база S.RR.registered %s / %s ≠ 885 / 3475 — нужна поправка плана" % (b.get("n"), b.get("n_wide")))
    used = sum(k.get("rows", 0) for n, k in cp.items() if n.startswith("S.W1.") and n.endswith(".registered") and n != key and isinstance(k, dict))
    if used + rows > W1_RES:
        raise SystemExit("резерв волны: уже %d + %d > %d — регистрация отказана" % (used, rows, W1_RES))
    return W1_BASE_N + W1_RES, W1_BASE_N, W1_BASE_NW + W1_RES_W, W1_BASE_NW


def register(team: str, now: str | None = None, trials: Path = TRIALS, ckpt: Path = CKPT, docs: Path | None = None, out: Path | None = None) -> int:
    team, key = _team(team), key_of(team)
    docs, out = _paths(team, docs, out)
    rows, note, reg_sha, roles = load_reg(team, docs)
    if not PLAN.exists():
        raise SystemExit("нет %s — регистрация отказана" % PLAN.name)
    if _outs(out):
        raise SystemExit("реестр позже прогона: в %s уже есть %s — регистрация отказана" % (out, _outs(out)[:5]))
    have = sorted({r[0] for r in rows} & set(_read(trials)["id"]))
    if have:
        raise SystemExit("уже зарегистрированы: %s — повторная регистрация отказана" % have)
    raw = ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if key in cp:
        raise SystemExit("ключ %s уже есть в CHECKPOINT — регистрация отказана" % key)
    n, nb, nw, wb = w1_n(cp, len(rows), key)     # все отказы — выше; дальше запись
    now, prior = now or now_text(), trials.read_bytes()
    with trials.open("a", encoding="utf-8", newline="") as fh:
        fh.write(("" if prior.endswith(b"\n") else "\n") + pd.DataFrame([dict(zip(COLS, (*r, now))) for r in rows])[COLS].to_csv(index=False, header=False, lineterminator="\n"))
    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому
    cp[key] = dict(registered_at=now, n=n, n_wide=nw, n_base=nb, n_wide_base=wb, rows=len(rows), ids=[r[0] for r in rows], card_sha256=_sha(docs / "CARD.md"),
                   reg_sha256=reg_sha, plan_sha256=_sha(PLAN), roles=roles, note=note, prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)
    print("команда %s: n_base = %d, n_wide_base = %d; N = %d, N_wide = %d; строк %d; registered_at %s" % (team, nb, wb, n, nw, len(rows), now))
    return len(rows)


def require(team: str, cfg: str, trials: Path = TRIALS) -> None:
    if cfg not in set(_read(trials)["id"]):
        raise SystemExit("%s: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогона)" % cfg)


def _key_bad(k: dict, rows: list, reg: list, docs: Path, reg_sha: str, roles: dict) -> list:
    ok = k.get("rows") == len(rows) and k.get("ids") == [r[0] for r in rows] and [k.get("registered_at")] == reg and 1 <= len(rows) <= W1_RMAX
    ok = ok and (k.get("n"), k.get("n_base"), k.get("n_wide"), k.get("n_wide_base")) == (W1_BASE_N + W1_RES, W1_BASE_N, W1_BASE_NW + W1_RES_W, W1_BASE_NW)
    bad = [] if ok else ["ключ: %s (ожидается rows, ids, %d / %d / %d / %d, одна registered_at)" % ({a: b for a, b in k.items() if not a.endswith("sha256")}, W1_BASE_N + W1_RES, W1_BASE_N, W1_BASE_NW + W1_RES_W, W1_BASE_NW)]
    bad += [] if k.get("roles") == roles else ["roles ключа ≠ REG.json"]
    bad += [] if isinstance(k.get("plan_sha256"), str) and len(k["plan_sha256"]) == 64 else ["нет plan_sha256 в ключе"]
    card = docs / "CARD.md"
    bad += [] if card.exists() and k.get("card_sha256") == _sha(card) else ["card_sha256 ключа ≠ sha256 CARD.md"]
    return bad + ([] if k.get("reg_sha256") == reg_sha else ["reg_sha256 ключа ≠ sha256 REG.json"])


def check(team: str, trials: Path = TRIALS, ckpt: Path = CKPT, docs: Path | None = None, out: Path | None = None) -> list:
    team = _team(team)
    docs, out = _paths(team, docs, out)
    try:
        rows, _, reg_sha, roles = load_reg(team, docs)
    except SystemExit as e:
        return [str(e)]
    cur = _read(trials)
    got = cur[cur["id"].isin([r[0] for r in rows])]
    bad = []
    if len(got) != len(rows) or got["id"].duplicated().any():
        bad.append("строк в реестре %d из %d (по id)" % (len(got), len(rows)))
    reg = sorted(got["registered_at"].unique())
    bad += ["registered_at не одна: %s" % reg] * (len(reg) != 1)
    by = {r[0]: r for r in rows}
    bad += ["строка %s в реестре ≠ REG.json" % i for i, *f in got[list(COLS[:5])].itertuples(index=False, name=None) if tuple(f) != by[i][1:]]
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k = cp.get(key_of(team)) or {}
    bad += _key_bad(k, rows, reg, docs, reg_sha, roles)
    raw = trials.read_bytes() if trials.exists() else b""
    if "prior_bytes" in k and hashlib.sha256(raw[: k["prior_bytes"]]).hexdigest() != k.get("prior_sha256"):
        bad.append("прежняя часть реестра изменена (sha256 первых %s байт ≠ записанному)" % k["prior_bytes"])
    return bad + (_times(reg[0], cp, team, out) if len(reg) == 1 else [])


def _times(reg: str, cp: dict, team: str, out: Path) -> list:
    t, ps = _t(reg), [p for p in out.rglob("*") if p.is_file()] if out.exists() else []
    bad = ["registered_at не раньше mtime самого раннего выхода команды"] * bool(ps and not t < min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps))
    kt = R0._key_time(cp, "S.%s.%s.eval" % (WAVE[0], team))
    return bad + ([] if kt is None or t < kt else ["registered_at не раньше времени ключа S.%s.%s.eval" % (WAVE[0], team)])


def hashes(team: str) -> dict:
    return {str(p): _sha(p) for p in (CKPT, TRIALS, *((DOCS / team).glob("*") if (DOCS / team).exists() else ()), *((OUT / team).rglob("*") if (OUT / team).exists() else ())) if p.is_file()}


def main(argv) -> int:
    if "--wave" in argv:      # --wave W2: переключение до разбора (нет плана W2 — отказ)
        i = argv.index("--wave")
        use_wave(argv[i + 1] if i + 1 < len(argv) else "")
        argv = argv[:i] + argv[i + 2:]
    team = next((a for a in argv if not a.startswith("--")), "")
    if "--check" in argv:
        before = hashes(_team(team))
        b = check(team) + ["проверка изменила файлы (№ 123)"] * (hashes(team) != before)
        k = json.loads(CKPT.read_text(encoding="utf-8")).get(key_of(team)) or {}
        print("check %s %s: N %s / N_wide %s; файлов в выходах: %d" % (team, "ok" if not b else "FAIL " + "; ".join(b), k.get("n"), k.get("n_wide"), len(_outs(OUT / team))))
        return 1 if b else 0
    if "--dry-run" in argv:
        from models_v2.s18 import w1_reg_dry
        w1_reg_dry.RG.use_wave(WAVE[0], PLAN)      # при запуске `-m w1_reg` сухой прогон импортирует вторую копию модуля — состояние волны передаём ей
        return w1_reg_dry.main(_team(team), "--demo" in argv)
    if "--register" in argv:
        print("реестр %s/%s: добавлено строк %d" % (WAVE[0], team, register(_team(team))))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
