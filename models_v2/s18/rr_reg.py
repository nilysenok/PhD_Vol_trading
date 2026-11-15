"""S-RR-REG (Ж-273; `S_RR_SPEC.md` разд. 7): регистратор четырёх рядов S-RRK, S-RRKl, S-RRKp, S-RRD и сторож «реестр до прогона». По образцу `al_reg`.
API: `ROWS` / `IDS` (4 строки разд. 7); `KEY` = "S.RR.registered"; `ADD` = 4, `ADD_WIDE` = 8; `NOTE`; `OUTS` — прогнозные parquet.
`base_n(cp)` — максимум по ключам `S.*.registered` кроме своего (ожидание 881 / 3467 -> 885 / 3475, печатается).
`register(now, trials, rr_dir, ckpt, spec, audit, days) -> 4`: отказ ДО любой записи: есть `{rrk,rrkl,rrkp,rrd}.parquet`; id уже есть; ключ уже есть; нет `rr_days.parquet` или его `v` ≠ "rr-1";
формат CHECKPOINT чужой. Одна `registered_at`; ключ сливается (n, n_base, n_wide, n_wide_base, rows, spec/audit/rule/days/archive sha256, note, prior_bytes, prior_sha256); реестр только дописывается.
`require(cfg, trials)`; `check(...) -> list` — только чтение, по id, не по позиции (№ 164). Пути подменяются аргументами (сухой прогон — `rr_reg_dry`).
Запуск: python3 -W ignore -m models_v2.s18.rr_reg --check | --dry-run | --register (боевая — только по разрешению дирижёра)"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import r_reg as R0
from models_v2.s18 import rr_data as RD

ROOT, COLS, TRIALS, CKPT, now_text = R0.ROOT, R0.COLS, R0.TRIALS, R0.CKPT, R0.now_text
SPEC, AUDIT = (ROOT / "docs/otchety/harj_struct" / n for n in ("S_RR_SPEC.md", "RR_AUDIT.md"))
RR_DIR = RD.PATH.parent
KEY, ADD, ADD_WIDE = "S.RR.registered", 4, 8
OUTS = ("rrk.parquet", "rrkl.parquet", "rrkp.parquet", "rrd.parquet")
NOTE = "предложено после AC (Ж-273); роль испытана вне гибрида (Д17 F)"
ROWS = [
    ("S-RRK", "S: C-K под R, цель обучения — диапазон баров M10 (Ж-273)", "R без изменений; RV в потере и в x⁰ → ĉ·RR, RR = Σ Паркинсон + Σ межбарных², ĉ — 250 прошлых сессий; валидация по RV", "6; включение 630",
     "кандидат на проверку; " + NOTE),
    ("S-RRKl", "S: контроль RR — медленная калибровка цели", "цель RV·e^{s}, s = ln ĉ + среднее ln(RR/RV) по 250 прошлым", "6; включение 630", "контроль (не кандидат)"),
    ("S-RRKp", "S: контроль RR — перестановка добавки внутри года (PIT)", "цель RV·e^{δ_π}, π среди закрытых сессий года", "6; включение 630", "контроль (не кандидат)"),
    ("S-RRD", "S: C-D под R, цель — диапазон баров (над S-RCD)", "как S-RRK с формой C-D", "6; включение 630", "сравнительный вариант (Ж-273)"),
]
IDS = tuple(r[0] for r in ROWS)
ARCH = ("R/rck.parquet", "RD/*.parquet", "AC/*.parquet")
assert len(ROWS) == ADD and len(set(IDS)) == ADD
_read, _dump, _t, _sha = R0._read, R0._dump, R0._t, R0._sha


def archive_sha() -> dict:
    root = ROOT / "data/regen/harj_struct"
    return {str(p.relative_to(root)): _sha(p) for g in ARCH for p in sorted(root.glob(g))}


def _outs(rr_dir: Path) -> list:
    return [n for n in OUTS if (rr_dir / n).exists()]


def base_n(cp: dict) -> tuple:
    ks = [k for n, k in cp.items() if n.startswith("S.") and n.endswith(".registered") and n != KEY and isinstance(k, dict) and "n" in k and "n_wide" in k]
    if not ks:
        raise SystemExit("в CHECKPOINT нет ключей S.*.registered — N не определить")
    return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)


def _need_days(days: Path) -> None:
    if not days.exists():
        raise SystemExit("нет %s — регистрация отказана (склад RR до реестра)" % days)
    if RD.read_meta(days).get("v") != RD.VERSION:
        raise SystemExit("%s: версия %r ≠ %r — регистрация отказана" % (days.name, RD.read_meta(days).get("v"), RD.VERSION))


def register(now: str | None = None, trials: Path = TRIALS, rr_dir: Path = RR_DIR, ckpt: Path = CKPT, spec: Path = SPEC, audit: Path = AUDIT, days: Path = RD.PATH) -> int:
    if _outs(rr_dir):
        raise SystemExit("реестр позже прогона: в %s уже есть %s — регистрация отказана" % (rr_dir, _outs(rr_dir)))
    have = sorted(set(IDS) & set(_read(trials)["id"]))
    if have:
        raise SystemExit("уже зарегистрированы: %s — повторная регистрация отказана" % have)
    raw = ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if KEY in cp:
        raise SystemExit("ключ %s уже есть в CHECKPOINT — регистрация отказана" % KEY)
    _need_days(days)
    nb, wb = base_n(cp)     # все отказы — выше; дальше запись
    now, prior = now or now_text(), trials.read_bytes()
    with trials.open("a", encoding="utf-8", newline="") as fh:
        fh.write(("" if prior.endswith(b"\n") else "\n") + pd.DataFrame([dict(zip(COLS, (*r, now))) for r in ROWS])[COLS].to_csv(index=False, header=False, lineterminator="\n"))
    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому
    cp[KEY] = dict(spec_sha256=_sha(spec), audit_sha256=_sha(audit), rule_sha256=RD.RULE_SHA, days_sha256=_sha(days), archive_sha256=archive_sha(), registered_at=now, n=nb + ADD, n_wide=wb + ADD_WIDE,
                   n_base=nb, n_wide_base=wb, rows=len(ROWS), note=NOTE, prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)
    print("n_base = %d, n_wide_base = %d; N = %d, N_wide = %d (ожидание 885 / 3475); registered_at %s" % (nb, wb, nb + ADD, wb + ADD_WIDE, now))
    return len(ROWS)


def require(cfg: str, trials: Path = TRIALS) -> None:
    if cfg not in set(_read(trials)["id"]):
        raise SystemExit("%s: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогона)" % cfg)


def _key_bad(k: dict, reg: list, spec: Path, audit: Path, days: Path) -> list:
    ok = k.get("rows") == len(IDS) and [k.get("registered_at")] == reg and isinstance(k.get("n_base"), int) and isinstance(k.get("n_wide_base"), int) and k.get("note") == NOTE
    ok = ok and k.get("n") == k["n_base"] + ADD and k.get("n_wide") == k["n_wide_base"] + ADD_WIDE
    bad = [] if ok else ["ключ %s: %s (ожидается rows = 4, n = n_base + 4, n_wide = n_wide_base + 8, note)" % (KEY, {a: b for a, b in k.items() if not a.endswith("sha256")})]
    for f, p in (("spec_sha256", spec), ("audit_sha256", audit), ("days_sha256", days)):
        bad += [] if p.exists() and k.get(f) == _sha(p) else ["%s ключа ≠ sha256 %s" % (f, p.name)]
    bad += [] if k.get("rule_sha256") == RD.RULE_SHA and RD.RULE_SHA in audit.read_text(encoding="utf-8") else ["rule_sha256 ≠ правилу в RR_AUDIT.md"]
    return bad + ([] if k.get("archive_sha256") == archive_sha() else ["archive_sha256 ключа ≠ текущим sha архивных рядов R, RD, AC"])


def check(trials: Path = TRIALS, rr_dir: Path = RR_DIR, ckpt: Path = CKPT, spec: Path = SPEC, audit: Path = AUDIT, days: Path = RD.PATH) -> list:
    cur = _read(trials)
    rows = cur[cur["id"].isin(IDS)]
    bad = []
    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():
        bad.append("строк S-RR* в реестре %d из %d (ожидаются ровно id разд. 7)" % (len(rows), len(IDS)))
    reg = sorted(rows["registered_at"].unique())
    if len(reg) != 1:
        bad.append("registered_at не одна: %s" % reg)
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k = cp.get(KEY) or {}
    bad += _key_bad(k, reg, spec, audit, days)
    want = {r[0]: r[4] for r in ROWS}
    if any(want.get(i) != s for i, s in zip(rows["id"], rows["status"])):
        bad.append("статус строк не соответствует разд. 7")
    raw = trials.read_bytes() if trials.exists() else b""
    if "prior_bytes" in k and hashlib.sha256(raw[: k["prior_bytes"]]).hexdigest() != k.get("prior_sha256"):
        bad.append("прежняя часть реестра изменена (sha256 первых %s байт ≠ записанному)" % k["prior_bytes"])
    return bad + (_times(reg[0], cp, rr_dir, days) if len(reg) == 1 else [])


def _times(reg: str, cp: dict, rr_dir: Path, days: Path) -> list:
    bad, t = [], _t(reg)
    if days.exists() and t < dt.datetime.fromtimestamp(days.stat().st_mtime):
        bad.append("registered_at раньше mtime склада rr_days.parquet")
    ps = [rr_dir / n for n in _outs(rr_dir)]
    if ps and not t < min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps):
        bad.append("registered_at не раньше mtime самого раннего прогнозного parquet")
    kt = R0._key_time(cp, "S.RR.eval")
    return bad + ([] if kt is None or t < kt else ["registered_at не раньше времени ключа S.RR.eval"])


def _hashes() -> dict:
    return {str(p): _sha(p) for p in (CKPT, TRIALS, RD.PATH, *(RR_DIR / n for n in _outs(RR_DIR))) if p.exists()}


def main(argv) -> int:
    if "--check" in argv:
        before = _hashes()
        b = check()
        b += ["проверка изменила файлы (М9, № 123)"] * (_hashes() != before)
        k = json.loads(CKPT.read_text(encoding="utf-8")).get(KEY) or {}
        print("check %s: N %s / N_wide %s (ожидание 885 / 3475); прогнозных parquet в RR: %d" % ("ok" if not b else "FAIL " + "; ".join(b), k.get("n"), k.get("n_wide"), len(_outs(RR_DIR))))
        return 1 if b else 0
    if "--dry-run" in argv:
        from models_v2.s18 import rr_reg_dry
        return rr_reg_dry.main()
    if "--register" in argv:
        print("реестр S-RR: добавлено строк %d" % register())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
