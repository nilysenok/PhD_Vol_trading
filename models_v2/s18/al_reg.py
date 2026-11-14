"""S-AL-REG (Ж-270; `S_AL_SPEC.md`, разд. 7): регистратор пяти рядов S-AL, S-ALT, S-ALP, S-ALO, S-ALOT и сторож «реестр до прогноза». По образцу `am_reg`.
Публичное API:
- `ROWS` / `IDS` — 5 строк разд. 7 (допуск пройден); `rows_for(branch)`: ветки "ok" | "tune" (Н.1/Н.2 не выполнены) | "syn" (допуск AL-SYN не пройден) — те же строки со статусом «не запускалось: … не пройден (Ж-270)».
  `KEY` = "S.AL.registered"; `TUNE` = "S.AL.TUNE"; `SYN` = "S.AL.SYN"; `AL_DIR`; `OUTS` — прогнозные parquet; `ADD` = 5, `ADD_WIDE` = 10; `NOTE`.
- `branch(cp)`: "ok" — Н.1, Н.2 (S.AL.TUNE.n1_ok, n2.passed) и S.AL.SYN.admitted = True; "tune" — настройка не пройдена (S.AL.SYN не требуется); "syn" — admitted = False; иначе отказ.
- `base_n(ckpt)`: максимум по ключам `S.*.registered` кроме своего (ожидание — `S.TA.registered`: 877 / 3459); отказ, если таких нет.
- `register(now, trials, al_dir, ckpt, spec) -> 5`: отказ ДО любой записи: есть `{al,alt,alp,alo,alot}.parquet` (№ 30); id уже есть; ключ уже есть; нет `S.AL.TUNE` / `S.AL.SYN`; формат CHECKPOINT чужой.
  Ветка "ok": N = n_base + 5, N_wide = n_wide_base + 10; иначе N = n_base, N_wide = n_wide_base. Одна `registered_at`; ключ сливается; реестр только дописывается (prior_bytes, prior_sha256).
- `require(cfg, trials)`; `check(...) -> list` — только чтение: 5 id, одна `registered_at`, ключ (rows, n, n_wide, tune, syn, spec_sha256, note), статус по ветке, прежняя часть реестра, время позже `S.AL.SYN` / `S.AL.TUNE`, раньше mtime AL/*.parquet и ключа `S.AL.eval`.
Пути можно подменить: AL_TRIALS, AL_CKPT, AL_DIR. Запуск: `python3 -W ignore -m models_v2.s18.al_reg [--check | --register]`."""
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
TRIALS = Path(os.environ.get("AL_TRIALS", RR.TRIALS))
CKPT = Path(os.environ.get("AL_CKPT", RR.CKPT))
SPEC = ROOT / "docs/otchety/harj_struct/S_AL_SPEC.md"
AL_DIR = Path(os.environ.get("AL_DIR", ROOT / "data/regen/harj_struct/AL"))
KEY, TUNE, SYN, ADD, ADD_WIDE = "S.AL.registered", "S.AL.TUNE", "S.AL.SYN", 5, 10
OUTS = ("al.parquet", "alt.parquet", "alp.parquet", "alo.parquet", "alot.parquet")
NOTE = "предложено после диагностики AMD (Ж-269), Ж-270"
_CTL = "контроль (не кандидат); " + NOTE
ROWS = [
    ("S-AL", "S: память C-K в часах активности при новой процедуре R (тай-брейк по Ḡ) (Ж-270)", "признаки S-AM; R, ничья по w → min Ḡ; слои X1, W5", "6; включение 630",
     "кандидат на проверку; " + NOTE + "; конструкция после просмотра К2, AMD, TA, S-R, S-RCK, S-RCD"),
    ("S-ALT", "S: контроль AL — календарная память при новой процедуре", "признаки S-AMT; R, ничья → min Ḡ", "6; включение 630", _CTL),
    ("S-ALP", "S: контроль AL — активность, сдвинутая на 252 сессии, при новой процедуре", "признаки S-AMP; R, ничья → min Ḡ", "6; включение 630", _CTL),
    ("S-ALO", "S: контроль AL — память по активности при старой процедуре R", "признаки S-AM; R без изменений", "6; включение 630", _CTL),
    ("S-ALOT", "S: контроль AL — календарная память при старой процедуре R (≡ S-RCK)", "признаки S-AMT; R без изменений", "6; включение 630", _CTL),
]
IDS = tuple(r[0] for r in ROWS)
WHY = {"tune": "настройка AL-TUNE", "syn": "допуск AL-SYN"}
assert len(ROWS) == 5 and len(set(IDS)) == 5
_read, _dump, _t, _sha = RR._read, RR._dump, RR._t, RR._sha


def rows_for(br: str) -> list:
    if br == "ok":
        return ROWS
    return [(*r[:4], "не запускалось: %s не пройден (Ж-270)" % WHY[br]) for r in ROWS]


def _parquet(al_dir: Path) -> list:
    return [n for n in OUTS if (al_dir / n).exists()]


def tune_ok(tune) -> bool:
    return isinstance(tune, dict) and tune.get("n1_ok") is True and isinstance(tune.get("n2"), dict) and tune["n2"].get("passed") is True


def branch(cp: dict) -> str:
    tune, syn = cp.get(TUNE), cp.get(SYN)
    if not isinstance(tune, dict):
        raise SystemExit("нет ключа %s (Н.1, Н.2) — регистрация отказана" % TUNE)
    if not tune_ok(tune):
        return "tune"
    if not isinstance(syn, dict) or not isinstance(syn.get("admitted"), bool):
        raise SystemExit("нет ключа %s с допуском — регистрация отказана (допуск AL-SYN до реестра)" % SYN)
    return "ok" if syn["admitted"] else "syn"


def base_n(cp: dict) -> tuple:
    ks = [k for n, k in cp.items() if n.startswith("S.") and n.endswith(".registered") and n != KEY and isinstance(k, dict) and "n" in k and "n_wide" in k]
    if not ks:
        raise SystemExit("в CHECKPOINT нет ключей S.*.registered — N не определить")
    return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)


def register(now: str | None = None, trials: Path = TRIALS, al_dir: Path = AL_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> int:
    pq = _parquet(al_dir)
    if pq:
        raise SystemExit("реестр позже прогноза: в %s уже есть %s — регистрация отказана" % (al_dir, pq))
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
    cp[KEY] = dict(spec_sha256=_sha(spec), registered_at=now, n=nb + add, n_wide=wb + addw, n_base=nb, n_wide_base=wb, rows=len(ROWS), tune=tune_ok(cp[TUNE]), syn=br == "ok", note=NOTE,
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
    ok = ok and k.get("n") == k["n_base"] + add and k.get("n_wide") == k["n_wide_base"] + addw and k.get("syn") == (br == "ok") and k.get("tune") == tune_ok(cp.get(TUNE)) and k.get("note") == NOTE
    return [] if ok else ["ключ %s: %s (ожидается rows = 5, n = n_base + %d, n_wide = n_wide_base + %d, ветка %s, note)" % (KEY, k, add, addw, br)]


def check(trials: Path = TRIALS, al_dir: Path = AL_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> list:
    cur = _read(trials)
    rows = cur[cur["id"].isin(IDS)]
    bad = []
    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():
        bad.append("строк S-AL* в реестре %d из %d (ожидаются ровно id разд. 7)" % (len(rows), len(IDS)))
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
        for key in (TUNE, SYN):
            st = RR._key_time(cp, key)
            bad += [] if st is None or _t(reg[0]) > st else ["registered_at не позже времени ключа %s" % key]
        ps = [al_dir / n for n in _parquet(al_dir)]
        if ps:
            first = min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps)
            bad += [] if _t(reg[0]) < first else ["registered_at %s не раньше mtime самого раннего parquet %s" % (reg[0], first)]
        kt = RR._key_time(cp, "S.AL.eval")
        bad += [] if kt is None or _t(reg[0]) < kt else ["registered_at не раньше времени ключа S.AL.eval"]
    return bad


def _hashes() -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (CKPT, TRIALS, *(AL_DIR / n for n in _parquet(AL_DIR))) if p.exists()}


if __name__ == "__main__":
    if "--check" in sys.argv:
        before = _hashes()
        b = check()
        if _hashes() != before:
            b.append("проверка изменила файлы (AL-M9)")
        r = _read(TRIALS)
        r = r[r["id"].isin(IDS)]
        k = (json.loads(CKPT.read_text(encoding="utf-8")).get(KEY) or {})
        print("check %s: строк %d; registered_at %s; прогнозных parquet в AL: %d; N %s / N_wide %s" % ("ok" if not b else "FAIL " + "; ".join(b), len(r), sorted(r["registered_at"].unique()), len(_parquet(AL_DIR)), k.get("n"), k.get("n_wide")))
        sys.exit(1 if b else 0)
    if "--register" in sys.argv:
        print("реестр S-AL: добавлено строк %d" % register())
    else:
        print("usage: python3 -W ignore -m models_v2.s18.al_reg --check | --register")
        sys.exit(2)
