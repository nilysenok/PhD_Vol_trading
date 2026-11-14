"""S-TA-REG (Ж-269; `S_TA_SPEC.md`, разд. 9): регистратор четырёх рядов S-TA, S-TAC, S-TAX, S-TAP и сторож «реестр до прогноза». По образцу `am_reg`.
Публичное API:
- `ROWS` / `IDS` — 4 строки разд. 9 (статус «допуск пройден»); `ROWS_NO` — те же со статусом «не запускалось»; `KEY` = "S.TA.registered"; `SYN` = "S.TA.SYN"; `TA_DIR`; `OUTS`; `ADD` = 4, `ADD_WIDE` = 8.
- `base_n(ckpt) -> (n, n_wide)`: максимум по ключам `S.*.registered` (кроме своего; ожидание 873 / 3451 → 877 / 3459); отказ, если таких нет.
- `register(now=None, trials, ta_dir, ckpt, spec) -> 4`: отказ ДО любой записи: есть `{ta,tac,tax,tap}.parquet` в `ta_dir` (№ 30); id уже в реестре; ключ уже есть; нет ключа `S.TA.SYN`; формат CHECKPOINT чужой.
  Допуск пройден: N = n_base + 4, N_wide = n_wide_base + 8; не пройден: статус «не запускалось», N = n_base. Одна `registered_at`; ключ сливается (прочие ключи побайтно); печатает n_base.
- `require(cfg, trials)`; `check(trials, ta_dir, ckpt) -> list` — только чтение: ровно 4 id (по id, не по позиции), одна `registered_at`, ключ (rows, n, n_wide по допуску, spec_sha256),
  статус строк по `S.TA.SYN`, прежняя часть реестра по prior_sha256, `registered_at` позже `S.TA.SYN.written_at`, раньше mtime любого из четырёх parquet и раньше ключа `S.TA.eval`.
Пути можно подменить переменными окружения TA_TRIALS, TA_CKPT, TA_DIR (проверка на копиях).
Запуск: `python3 -W ignore -m models_v2.s18.ta_reg [--check | --register]`."""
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
TRIALS = Path(os.environ.get("TA_TRIALS", RR.TRIALS))
CKPT = Path(os.environ.get("TA_CKPT", RR.CKPT))
SPEC = ROOT / "docs/otchety/harj_struct/S_TA_SPEC.md"
TA_DIR = Path(os.environ.get("TA_DIR", ROOT / "data/regen/harj_struct/TA"))
KEY, SYN, ADD, ADD_WIDE = "S.TA.registered", "S.TA.SYN", 4, 8
OUTS = ("ta.parquet", "tac.parquet", "tax.parquet", "tap.parquet")
NOT_RUN = "не запускалось: допуск TA-SYN не пройден (Ж-269)"
_CTL = "контроль (не кандидат)"
ROWS = [
    ("S-TA", "S: доверие X1 в часах торговой активности (Ж-269)", "X1 над C S-RCK; забывание fixed share α_eff = 1 − (1 − α)^{a_{t⁺}}, a = clip(v/mean₂₅₀ v; 1/4; 4); β заморожен", "2 α из сетки; новых 0",
     "кандидат на проверку; конструкция предложена после просмотра X1, NTP, W3, Б10, К2, N3.4, N3.6, S-RCK, S-RCD"),
    ("S-TAC", "S: контроль TA — постоянная скорость того же среднего", "как S-TA, a := среднее a окна выбора α состояния на начало месяца", "2 α из сетки; новых 0", _CTL),
    ("S-TAX", "S: контроль TA — активность как признак доверия", "π S-RCK, сдвиг логита b·ln a_d, b из 5 точек помесячно", "2 α из сетки; новых 1", _CTL),
    ("S-TAP", "S: контроль TA — активность, сдвинутая на 252 сессии", "как S-TA, a_{r−252}", "2 α из сетки; новых 0", _CTL),
]
IDS = tuple(r[0] for r in ROWS)
ROWS_NO = [(*r[:4], NOT_RUN) for r in ROWS]
assert len(ROWS) == 4 and len(set(IDS)) == 4
_read, _dump, _t, _sha = RR._read, RR._dump, RR._t, RR._sha


def _parquet(ta_dir: Path) -> list:
    return [n for n in OUTS if (ta_dir / n).exists()]


def admitted(syn) -> bool | None:
    """Допуск из ключа S.TA.SYN; None — ключа нет или поля нет."""
    if not isinstance(syn, dict):
        return None
    if "admitted" in syn:
        return bool(syn["admitted"])
    return bool(syn["a"] and syn["b"] and syn["c"]) if all(x in syn for x in "abc") else None


def base_n(cp: dict) -> tuple:
    ks = [k for n, k in cp.items() if n.startswith("S.") and n.endswith(".registered") and n != KEY and isinstance(k, dict) and "n" in k and "n_wide" in k]
    if not ks:
        raise SystemExit("в CHECKPOINT нет ключей S.*.registered — N не определить")
    return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)


def register(now: str | None = None, trials: Path = TRIALS, ta_dir: Path = TA_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> int:
    pq = _parquet(ta_dir)
    if pq:
        raise SystemExit("реестр позже прогноза: в %s уже есть %s — регистрация отказана" % (ta_dir, pq))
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
        raise SystemExit("нет ключа %s с допуском — регистрация отказана (допуск TA-SYN до реестра)" % SYN)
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


def check(trials: Path = TRIALS, ta_dir: Path = TA_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> list:
    cur = _read(trials)
    rows = cur[cur["id"].isin(IDS)]
    bad = []
    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():
        bad.append("строк S-TA* в реестре %d из %d (ожидаются ровно id разд. 9)" % (len(rows), len(IDS)))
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
        ps = [ta_dir / n for n in _parquet(ta_dir)]
        if ps:
            first = min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps)
            bad += [] if _t(reg[0]) < first else ["registered_at %s не раньше mtime самого раннего parquet %s" % (reg[0], first)]
        kt = RR._key_time(cp, "S.TA.eval")
        bad += [] if kt is None or _t(reg[0]) < kt else ["registered_at не раньше времени ключа S.TA.eval"]
    return bad


def _hashes() -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (CKPT, TRIALS, *(TA_DIR / n for n in _parquet(TA_DIR))) if p.exists()}


if __name__ == "__main__":
    if "--check" in sys.argv:
        before = _hashes()
        b = check()
        if _hashes() != before:
            b.append("проверка изменила файлы (TA-M10)")
        r = _read(TRIALS)
        r = r[r["id"].isin(IDS)]
        k = (json.loads(CKPT.read_text(encoding="utf-8")).get(KEY) or {})
        print("check %s: строк %d; registered_at %s; прогнозных parquet в TA: %d; N %s / N_wide %s" % ("ok" if not b else "FAIL " + "; ".join(b), len(r), sorted(r["registered_at"].unique()), len(_parquet(TA_DIR)), k.get("n"), k.get("n_wide")))
        sys.exit(1 if b else 0)
    if "--register" in sys.argv:
        print("реестр S-TA: добавлено строк %d" % register())
    else:
        print("usage: python3 -W ignore -m models_v2.s18.ta_reg --check | --register")
        sys.exit(2)
