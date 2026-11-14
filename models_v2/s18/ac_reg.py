"""S-AC-REG (Ж-271/Ж-272; `S_AC_SPEC.md`, разд. 8.1): регистратор четырёх рядов S-AC, S-ACT, S-ACP, S-ACO и сторож «реестр до прогноза». По образцу `al_reg`.
Угол «календарь × старая» — S-RCK без пересчёта: S-ACOT не строится и не регистрируется (4 строки, не 5).
Публичное API:
- `ROWS` / `IDS` — 4 строки разд. 8.1 (допуск пройден); `rows_for(br)`: ветки "ok" | "syn" (допуск AC-SYN не пройден) | "or" (предпроверка AC-OR не пройдена, AC-DEC-0п) — те же строки со статусом
  «не запускалось: <предпроверка AC-OR | допуск AC-SYN> не пройден (Ж-271)». `KEY` = "S.AC.registered"; `OR`, `TUNE`, `FREEZE`, `SYN`; `AC_DIR`; `OUTS`; `ADD` = 4, `ADD_WIDE` = 8; `NOTE`.
- `branch(cp)`: "or" — `S.AC.OR.verdict` ≠ «годен» (остальные ключи не требуются: AC-TUNE/FREEZE/SYN не запускались); иначе нужны `S.AC.TUNE`, `S.AC.FREEZE`, `S.AC.SYN.admitted` (bool):
  "ok" — admitted = True (и TUNE.n1_ok = True), "syn" — admitted = False; иначе отказ.
- `base_n(ckpt)`: максимум по ключам `S.*.registered` кроме своего (ожидание 877 / 3459); отказ, если таких нет.
- `register(now, trials, ac_dir, ckpt, spec) -> 4`: отказ ДО любой записи: есть `{ac,act,acp,aco}.parquet`; id уже есть; ключ уже есть; нет ключей ветки; формат CHECKPOINT чужой.
  Ветка "ok": N = n_base + 4, N_wide = n_wide_base + 8; иначе N = n_base. Одна `registered_at`; ключ сливается; реестр только дописывается (prior_bytes, prior_sha256).
- `require(cfg, trials)`; `check(...) -> list` — только чтение; проверка реестра по id, не по позиции (№ 164).
Пути можно подменить: AC_TRIALS, AC_CKPT, AC_DIR. Запуск: `python3 -W ignore -m models_v2.s18.ac_reg [--check | --register]`."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import r_reg as RR

ROOT, COLS, now_text = RR.ROOT, RR.COLS, RR.now_text
TRIALS = Path(os.environ.get("AC_TRIALS") or RR.TRIALS)
CKPT = Path(os.environ.get("AC_CKPT") or RR.CKPT)
SPEC = ROOT / "docs/otchety/harj_struct/S_AC_SPEC.md"
AC_DIR = Path(os.environ.get("AC_DIR") or ROOT / "data/regen/harj_struct/AC")
KEY, OR, TUNE, FREEZE, SYN, ADD, ADD_WIDE = "S.AC.registered", "S.AC.OR", "S.AC.TUNE", "S.AC.FREEZE", "S.AC.SYN", 4, 8
OUTS = ("ac.parquet", "act.parquet", "acp.parquet", "aco.parquet")
NOTE = "предложено после результатов AL (Ж-270, AL-DEC-0д), Ж-271"
_CTL = "контроль (не кандидат); " + NOTE
ROWS = [
    ("S-AC", "S: память C-K в часах активности при новой процедуре R (К1), после согласованного допуска (Ж-271)", "признаки S-AM; R, ничья по w → min Ḡ; слои X1, W5", "6; включение 630",
     "кандидат на проверку; " + NOTE + "; конструкция после просмотра К2, AMD, TA, AL, AC-DX"),
    ("S-ACT", "S: контроль AC — календарная память при новой процедуре", "признаки S-AMT; R, ничья → min Ḡ", "6; включение 630", _CTL),
    ("S-ACP", "S: контроль AC — активность, сдвинутая на 252 сессии, при новой процедуре", "признаки S-AMP; R, ничья → min Ḡ", "6; включение 630", _CTL),
    ("S-ACO", "S: контроль AC — память по активности при старой процедуре R", "признаки S-AM; R без изменений", "6; включение 630", _CTL),
]
IDS = tuple(r[0] for r in ROWS)
WHY = {"or": "предпроверка AC-OR", "syn": "допуск AC-SYN"}
assert len(ROWS) == 4 and len(set(IDS)) == 4
_read, _dump, _t, _sha = RR._read, RR._dump, RR._t, RR._sha


def rows_for(br: str) -> list:
    if br == "ok":
        return ROWS
    return [(*r[:4], "не запускалось: %s не пройден (Ж-271)" % WHY[br]) for r in ROWS]


def _parquet(ac_dir: Path) -> list:
    return [n for n in OUTS if (ac_dir / n).exists()]


def branch(cp: dict) -> str:
    o = cp.get(OR)
    if not isinstance(o, dict):
        raise SystemExit("нет ключа %s — регистрация отказана" % OR)
    if o.get("verdict") != "годен":
        return "or"
    for k in (TUNE, FREEZE):
        if not isinstance(cp.get(k), dict):
            raise SystemExit("нет ключа %s — регистрация отказана" % k)
    syn = cp.get(SYN)
    if not isinstance(syn, dict) or not isinstance(syn.get("admitted"), bool):
        raise SystemExit("нет ключа %s с допуском — регистрация отказана (допуск AC-SYN до реестра)" % SYN)
    if syn["admitted"] and cp[TUNE].get("n1_ok") is not True:
        raise SystemExit("%s.n1_ok ≠ True при admitted = True — регистрация отказана" % TUNE)
    return "ok" if syn["admitted"] else "syn"


def base_n(cp: dict) -> tuple:
    ks = [k for n, k in cp.items() if n.startswith("S.") and n.endswith(".registered") and n != KEY and isinstance(k, dict) and "n" in k and "n_wide" in k]
    if not ks:
        raise SystemExit("в CHECKPOINT нет ключей S.*.registered — N не определить")
    return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)


def register(now: str | None = None, trials: Path = TRIALS, ac_dir: Path = AC_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> int:
    pq = _parquet(ac_dir)
    if pq:
        raise SystemExit("реестр позже прогноза: в %s уже есть %s — регистрация отказана" % (ac_dir, pq))
    have = sorted(set(IDS) & set(_read(trials)["id"]))
    if have:
        raise SystemExit("уже зарегистрированы: %s — повторная регистрация отказана" % have)
    raw = ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if KEY in cp:
        raise SystemExit("ключ %s уже есть в CHECKPOINT — регистрация отказана" % KEY)
    br = branch(cp)
    nb, wb = base_n(cp)     # отказ здесь — до любой записи
    add, addw = (ADD, ADD_WIDE) if br == "ok" else (0, 0)
    now, prior = now or now_text(), trials.read_bytes()
    with trials.open("a", encoding="utf-8", newline="") as fh:
        fh.write(("" if prior.endswith(b"\n") else "\n") + pd.DataFrame([dict(zip(COLS, (*r, now))) for r in rows_for(br)])[COLS].to_csv(index=False, header=False, lineterminator="\n"))
    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому
    cp[KEY] = dict(spec_sha256=_sha(spec), registered_at=now, n=nb + add, n_wide=wb + addw, n_base=nb, n_wide_base=wb, rows=len(ROWS), branch=br,
                   **{"or": br != "or", "tune": br == "ok", "syn": br == "ok", "freeze": (cp.get(FREEZE) or {}).get("commit")}, note=NOTE,
                   prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)
    print("n_base = %d, n_wide_base = %d; N = %d, N_wide = %d; ветка %s; registered_at %s" % (nb, wb, nb + add, wb + addw, br, now))
    return len(ROWS)


def require(cfg: str, trials: Path = TRIALS) -> None:
    if cfg not in set(_read(trials)["id"]):
        raise SystemExit("%s: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогноза)" % cfg)


def _key_bad(cp: dict, k: dict, reg: list, br: str) -> list:
    add, addw = (ADD, ADD_WIDE) if br == "ok" else (0, 0)
    ok = k.get("rows") == len(IDS) and [k.get("registered_at")] == reg and isinstance(k.get("n_base"), int) and isinstance(k.get("n_wide_base"), int)
    ok = ok and k.get("n") == k["n_base"] + add and k.get("n_wide") == k["n_wide_base"] + addw and k.get("branch") == br and k.get("syn") == (br == "ok") and k.get("note") == NOTE
    ok = ok and k.get("freeze") == (cp.get(FREEZE) or {}).get("commit")
    return [] if ok else ["ключ %s: %s (ожидается rows = 4, n = n_base + %d, n_wide = n_wide_base + %d, ветка %s, note)" % (KEY, k, add, addw, br)]


def check(trials: Path = TRIALS, ac_dir: Path = AC_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> list:
    cur = _read(trials)
    rows = cur[cur["id"].isin(IDS)]
    bad = []
    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():
        bad.append("строк S-AC* в реестре %d из %d (ожидаются ровно id разд. 8.1)" % (len(rows), len(IDS)))
    reg = sorted(rows["registered_at"].unique())
    if len(reg) != 1:
        bad.append("registered_at не одна: %s" % reg)
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k = cp.get(KEY) or {}
    try:
        br = branch(cp)
    except SystemExit as e:
        return bad + [str(e)]
    bad += _key_bad(cp, k, reg, br)
    if k.get("spec_sha256") != _sha(spec):
        bad.append("spec_sha256 ключа ≠ sha256 %s" % spec.name)
    want = {r[0]: r[4] for r in rows_for(br)}
    if any(want.get(i) != s for i, s in zip(rows["id"], rows["status"])):
        bad.append("статус строк не соответствует ветке %s" % br)
    raw = trials.read_bytes() if trials.exists() else b""
    if "prior_bytes" in k and hashlib.sha256(raw[: k["prior_bytes"]]).hexdigest() != k.get("prior_sha256"):
        bad.append("прежняя часть реестра изменена (sha256 первых %s байт ≠ записанному)" % k["prior_bytes"])
    if len(reg) == 1:
        for key in (OR, TUNE, FREEZE, SYN):
            st = RR._key_time(cp, key)
            bad += [] if st is None or _t(reg[0]) > st else ["registered_at не позже времени ключа %s" % key]
        ps = [ac_dir / n for n in _parquet(ac_dir)]
        if ps:
            first = min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps)
            bad += [] if _t(reg[0]) < first else ["registered_at %s не раньше mtime самого раннего parquet %s" % (reg[0], first)]
        kt = RR._key_time(cp, "S.AC.eval")
        bad += [] if kt is None or _t(reg[0]) < kt else ["registered_at не раньше времени ключа S.AC.eval"]
    return bad


def _hashes() -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (CKPT, TRIALS, *(AC_DIR / n for n in _parquet(AC_DIR))) if p.exists()}


if __name__ == "__main__":
    if "--check" in sys.argv:
        before = _hashes()
        b = check()
        if _hashes() != before:
            b.append("проверка изменила файлы (AC-M12)")
        r = _read(TRIALS)
        r = r[r["id"].isin(IDS)]
        k = (json.loads(CKPT.read_text(encoding="utf-8")).get(KEY) or {})
        print("check %s: строк %d; registered_at %s; прогнозных parquet в AC: %d; N %s / N_wide %s" % ("ok" if not b else "FAIL " + "; ".join(b), len(r), sorted(r["registered_at"].unique()), len(_parquet(AC_DIR)), k.get("n"), k.get("n_wide")))
        sys.exit(1 if b else 0)
    if "--register" in sys.argv:
        print("реестр S-AC: добавлено строк %d" % register())
    else:
        print("usage: python3 -W ignore -m models_v2.s18.ac_reg --check | --register")
        sys.exit(2)
