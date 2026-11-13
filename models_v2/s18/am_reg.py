"""S-AM-REG (Ж-268; `S_AM_SPEC.md`, разд. 9): регистратор четырёх рядов S-AM, S-AMT, S-AMX, S-AMP и сторож «реестр до прогноза». По образцу `iv_reg` / `rd_reg`.
Публичное API:
- `ROWS` / `IDS` — 4 строки разд. 9 (статус «допуск пройден»); `ROWS_NO` — те же со статусом «не запускалось»; `KEY` = "S.AM.registered"; `SYN` = "S.AM.SYN"; `AM_DIR`; `OUTS` — имена прогнозных parquet; `ADD` = 4, `ADD_WIDE` = 8.
- `base_n(ckpt) -> (n, n_wide)`: максимум по ключам `S.*.registered` (кроме своего; ожидание — `S.IV.registered`: 873 / 3451); отказ, если таких нет.
- `register(now=None, trials, am_dir, ckpt, spec) -> 4`: отказ ДО любой записи: есть `{am,amt,amx,amp}.parquet` в `am_dir` (№ 30; `act.parquet`, `feat_*.parquet` — входы, не прогноз); id уже в реестре; ключ уже есть; нет ключа `S.AM.SYN`; формат CHECKPOINT чужой.
  Допуск пройден: N = n_base + 4, N_wide = n_wide_base + 8; не пройден: статус «не запускалось», N = n_base. Одна `registered_at`; ключ сливается (прочие ключи побайтно); печатает n_base.
- `require(cfg, trials)`; `check(trials, am_dir, ckpt) -> list` — только чтение: ровно 4 id, одна `registered_at`, ключ (rows = 4, n, n_wide по допуску, spec_sha256 = sha спецификации), статус строк по `S.AM.SYN`,
  прежняя часть реестра по prior_sha256, `registered_at` позже `S.AM.SYN.written_at`, раньше mtime любого из четырёх parquet и раньше ключа `S.AM.eval`.
Пути можно подменить переменными окружения AM_TRIALS, AM_CKPT, AM_DIR (проверка на копиях). Допуск читается из `S.AM.SYN.admitted` (иначе a и v).
Запуск: `python3 -W ignore -m models_v2.s18.am_reg [--check | --register]`."""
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
TRIALS = Path(os.environ.get("AM_TRIALS", RR.TRIALS))
CKPT = Path(os.environ.get("AM_CKPT", RR.CKPT))
SPEC = ROOT / "docs/otchety/harj_struct/S_AM_SPEC.md"
AM_DIR = Path(os.environ.get("AM_DIR", ROOT / "data/regen/harj_struct/AM"))
KEY, SYN, ADD, ADD_WIDE = "S.AM.registered", "S.AM.SYN", 4, 8
OUTS = ("am.parquet", "amt.parquet", "amx.parquet", "amp.parquet")
NOT_RUN = "не запускалось: допуск AM-SYN не пройден (Ж-268)"
_CTL = "контроль (не кандидат)"
ROWS = [
    ("S-AM", "S: память компонент C-K в часах торговой активности (Ж-268)", "признаки C-K из окон 5/22 в часах a_r = clip(v_r/mean₂₅₀ v; 1/4; 4); C-K под R; слои X1, W5", "6; включение 630",
     "кандидат на проверку; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6, N3.4, N3.6, IV, Г1"),
    ("S-AMT", "S: контроль К2 — тот же модуль, календарные часы", "как S-AM, a ≡ 1", "6; включение 630", _CTL),
    ("S-AMX", "S: контроль К2 — активность как признак", "C-K под R + θ_q·ln(среднее a за 22) в η_c, η_p", "7; включение 630", _CTL),
    ("S-AMP", "S: контроль К2 — активность, сдвинутая на 252 сессии", "как S-AM, a_{r−252}", "6; включение 630", _CTL),
]
IDS = tuple(r[0] for r in ROWS)
ROWS_NO = [(*r[:4], NOT_RUN) for r in ROWS]
assert len(ROWS) == 4 and len(set(IDS)) == 4
_read, _dump, _t, _sha = RR._read, RR._dump, RR._t, RR._sha


def _parquet(am_dir: Path) -> list:
    return [n for n in OUTS if (am_dir / n).exists()]


def admitted(syn) -> bool | None:
    """Допуск из ключа S.AM.SYN; None — ключа нет или поля нет."""
    if not isinstance(syn, dict):
        return None
    if "admitted" in syn:
        return bool(syn["admitted"])
    return bool(syn["a"] and syn["v"]) if "a" in syn and "v" in syn else None


def base_n(cp: dict) -> tuple:
    ks = [k for n, k in cp.items() if n.startswith("S.") and n.endswith(".registered") and n != KEY and isinstance(k, dict) and "n" in k and "n_wide" in k]
    if not ks:
        raise SystemExit("в CHECKPOINT нет ключей S.*.registered — N не определить")
    return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)


def register(now: str | None = None, trials: Path = TRIALS, am_dir: Path = AM_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> int:
    pq = _parquet(am_dir)
    if pq:
        raise SystemExit("реестр позже прогноза: в %s уже есть %s — регистрация отказана" % (am_dir, pq))
    have = sorted(set(IDS) & set(_read(trials)["id"]))
    if have:
        raise SystemExit("уже зарегистрированы: %s — повторная регистрация отказана" % have)
    raw = ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if KEY in cp:
        raise SystemExit("ключ %s уже есть в CHECKPOINT — регистрация отказана" % KEY)
    adm = admitted(cp.get(SYN))
    if adm is None:
        raise SystemExit("нет ключа %s с допуском — регистрация отказана (допуск AM-SYN до реестра)" % SYN)
    nb, wb = base_n(cp)     # отказ здесь — до любой записи
    add, addw = (ADD, ADD_WIDE) if adm else (0, 0)
    now, prior = now or now_text(), trials.read_bytes()
    with trials.open("a", encoding="utf-8", newline="") as fh:
        fh.write(("" if prior.endswith(b"\n") else "\n") + pd.DataFrame([dict(zip(COLS, (*r, now))) for r in (ROWS if adm else ROWS_NO)])[COLS].to_csv(index=False, header=False, lineterminator="\n"))
    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому
    cp[KEY] = dict(spec_sha256=_sha(spec), registered_at=now, n=nb + add, n_wide=wb + addw, n_base=nb, n_wide_base=wb, rows=len(ROWS), syn=adm, prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)
    print("n_base = %d, n_wide_base = %d; N = %d, N_wide = %d; допуск %s; registered_at %s" % (nb, wb, nb + add, wb + addw, adm, now))
    return len(ROWS)


def require(cfg: str, trials: Path = TRIALS) -> None:
    if cfg not in set(_read(trials)["id"]):
        raise SystemExit("%s: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогноза)" % cfg)


def check(trials: Path = TRIALS, am_dir: Path = AM_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> list:
    cur = _read(trials)
    rows = cur[cur["id"].isin(IDS)]
    bad = []
    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():
        bad.append("строк S-AM* в реестре %d из %d (ожидаются ровно id разд. 9)" % (len(rows), len(IDS)))
    reg = sorted(rows["registered_at"].unique())
    if len(reg) != 1:
        bad.append("registered_at не одна: %s" % reg)
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k, syn = cp.get(KEY) or {}, cp.get(SYN) or {}
    adm = bool(admitted(syn))
    ok = k.get("rows") == len(IDS) and [k.get("registered_at")] == reg and isinstance(k.get("n_base"), int) and isinstance(k.get("n_wide_base"), int)
    if not (ok and k.get("n") == k["n_base"] + (ADD if adm else 0) and k.get("n_wide") == k["n_wide_base"] + (ADD_WIDE if adm else 0) and k.get("syn") == adm):
        bad.append("ключ %s: %s (ожидается rows = 4, n = n_base + %d, n_wide = n_wide_base + %d, syn = %s)" % (KEY, k, ADD if adm else 0, ADD_WIDE if adm else 0, adm))
    if k.get("spec_sha256") != _sha(spec):
        bad.append("spec_sha256 ключа ≠ sha256 %s" % spec.name)
    want = {r[0]: r[4] for r in (ROWS if adm else ROWS_NO)}
    if any(want.get(i) != s for i, s in zip(rows["id"], rows["status"])):
        bad.append("статус строк не соответствует допуску %s" % SYN)
    raw = trials.read_bytes() if trials.exists() else b""
    if "prior_bytes" in k and hashlib.sha256(raw[: k["prior_bytes"]]).hexdigest() != k.get("prior_sha256"):
        bad.append("прежняя часть реестра изменена (sha256 первых %s байт ≠ записанному)" % k["prior_bytes"])
    if len(reg) == 1:
        st = RR._key_time(cp, SYN)
        bad += [] if st is None or _t(reg[0]) > st else ["registered_at не позже времени ключа %s" % SYN]
        ps = [am_dir / n for n in _parquet(am_dir)]
        if ps:
            first = min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps)
            bad += [] if _t(reg[0]) < first else ["registered_at %s не раньше mtime самого раннего parquet %s" % (reg[0], first)]
        kt = RR._key_time(cp, "S.AM.eval")
        bad += [] if kt is None or _t(reg[0]) < kt else ["registered_at не раньше времени ключа S.AM.eval"]
    return bad


def _hashes() -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (CKPT, TRIALS, *(AM_DIR / n for n in _parquet(AM_DIR))) if p.exists()}


if __name__ == "__main__":
    if "--check" in sys.argv:
        before = _hashes()
        b = check()
        if _hashes() != before:
            b.append("проверка изменила файлы (AM-M8)")
        r = _read(TRIALS)
        r = r[r["id"].isin(IDS)]
        k = (json.loads(CKPT.read_text(encoding="utf-8")).get(KEY) or {})
        print("check %s: строк %d; registered_at %s; прогнозных parquet в AM: %d; N %s / N_wide %s" % ("ok" if not b else "FAIL " + "; ".join(b), len(r), sorted(r["registered_at"].unique()), len(_parquet(AM_DIR)), k.get("n"), k.get("n_wide")))
        sys.exit(1 if b else 0)
    if "--register" in sys.argv:
        print("реестр S-AM: добавлено строк %d" % register())
    else:
        print("usage: python3 -W ignore -m models_v2.s18.am_reg --check | --register")
        sys.exit(2)
