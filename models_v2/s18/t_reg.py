"""S-T-REG (Ж-262; `S_T_SPEC.md`, разд. 10, 11.2): регистратор пяти строк N1.6 (S-RCKT, S-RCKTp, S-RCKTs, S-RCKT0, S-RCDT) и сторож «реестр до прогноза». По образцу `rd_reg`.
Публичное API:
- `ROWS(c0)` / `IDS` — 5 строк разд. 10; `KEY` = "S.T.registered"; `C0KEY` = "S.T.C0"; `SPEC`, `T_DIR`; `ADD` = 5, `ADD_WIDE` = 10.
- `register(now=None, trials=TRIALS, t_dir=T_DIR, ckpt=CKPT, spec=SPEC) -> 5`: отказ ДО любой записи: есть `{rckt,rcktp,rckts,rckt0,rcdt}.parquet` в `t_dir` (№ 30); id уже в реестре; ключ уже есть; нет ключа S.T.C0;
  нет ключей `S.*.registered`; формат CHECKPOINT чужой. 5 строк с одной `registered_at`; ключ сливается (прочие ключи не меняются). C0 истинно: N = n_base + 5, N_wide = n_wide_base + 10; ложно: N = n_base, статус «не запускалось».
- `check(trials, t_dir, ckpt) -> list`, только чтение: 5 id (по id), одна `registered_at`, ключ (rows = 5, c0 = S.T.C0, n, n_wide), статус по C0, прежняя часть реестра по prior_sha256,
  `registered_at` раньше mtime самого раннего parquet рядов и раньше ключа `S.T.eval`.
Запуск: `python3 -W ignore -m models_v2.s18.t_reg [--register | --check]`; без флага — справка."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import r_reg as RR

ROOT, TRIALS, COLS, now_text, CKPT = RR.ROOT, RR.TRIALS, RR.COLS, RR.now_text, RR.CKPT
SPEC = ROOT / "docs/otchety/harj_struct/S_T_SPEC.md"
T_DIR = ROOT / "data/regen/harj_struct/T"
KEY, C0KEY, ADD, ADD_WIDE = "S.T.registered", "S.T.C0", 5, 10
OUT = ("rckt", "rcktp", "rckts", "rckt0", "rcdt")
HYP = "гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10"
NOT_RUN = "не запускалось: условие C0 ложно (Ж-262)"
_BASE = "ŝ_L, z_L — лаговая часть ℓ = ‖P1 r‖² − ‖P0 r‖², P1 на [f_k, f_{k−1}, f_{k−2}]; θ_R S-RCK заморожен; процедура R S-RCK"
_FORM = [
    ("S-RCKT", "S: лаговая передача рыночного фактора N1.6 поверх S-RCK (Ж-262)", "C = cfg8·[𝓜_R + ŝ_L(expm1(η_p + δ0 + δ1 z_L) − expm1(η_p))]; " + _BASE, "2; включение 630", "кандидат на проверку; " + HYP),
    ("S-RCKTp", "S: контроль (б) N1.6 — лаг из перестановки фактора в сессии", "как S-RCKT, g = f_{σ_s}, seed SeedSequence([20261112, s])", "2; включение 630", "контроль (не кандидат)"),
    ("S-RCKTs", "S: контроль (б) N1.6 — лаг из сессии s − 252 без переноса", "как S-RCKT, g = f_{s−252}", "2; включение 630", "контроль (не кандидат)"),
    ("S-RCKT0", "S: контроль (а) N1.6 — постоянная PIT-доля", "cfg8·[𝓜_R + s̄_L(expm1(η_p + δ0) − expm1(η_p))]", "1; включение 630", "контроль (не кандидат)"),
    ("S-RCDT", "S: абляция N1.6 без структуры", "C_R·exp(θ0 ŝ_L + θ1 z_L)", "2; включение 630", "абляция (не кандидат)"),
]
IDS = tuple(r[0] for r in _FORM)
assert len(_FORM) == 5 and len(set(IDS)) == 5
_read, _dump, _t, _sha = RR._read, RR._dump, RR._t, RR._sha


def ROWS(c0: bool) -> list:
    return [r if c0 else (*r[:4], NOT_RUN) for r in _FORM]


def _parquet(t_dir: Path) -> list:
    return sorted(n + ".parquet" for n in OUT if (t_dir / (n + ".parquet")).exists())


def base_n(cp: dict) -> tuple:
    ks = [k for n, k in cp.items() if n.startswith("S.") and n.endswith(".registered") and n != KEY and isinstance(k, dict) and "n" in k and "n_wide" in k]
    if not ks:
        raise SystemExit("в CHECKPOINT нет ключей S.*.registered — N не определить")
    return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)


def c0_of(cp: dict) -> bool:
    k = cp.get(C0KEY)
    if not isinstance(k, dict) or not isinstance(k.get("c0"), bool):
        raise SystemExit("нет ключа %s с булевым c0 — регистрация отказана (порядок: T-DATA → T-REG)" % C0KEY)
    return k["c0"]


def register(now: str | None = None, trials: Path = TRIALS, t_dir: Path = T_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> int:
    pq = _parquet(t_dir)
    if pq:
        raise SystemExit("реестр позже прогноза: в %s уже есть %s — регистрация отказана" % (t_dir, pq))
    have = sorted(set(IDS) & set(_read(trials)["id"]))
    if have:
        raise SystemExit("уже зарегистрированы: %s — повторная регистрация отказана" % have)
    raw = ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if KEY in cp:
        raise SystemExit("ключ %s уже есть в CHECKPOINT — регистрация отказана" % KEY)
    c0 = c0_of(cp)
    nb, wb = base_n(cp)     # отказы выше и здесь — до любой записи
    add, addw = (ADD, ADD_WIDE) if c0 else (0, 0)
    now, prior = now or now_text(), trials.read_bytes()
    with trials.open("a", encoding="utf-8", newline="") as fh:
        fh.write(("" if prior.endswith(b"\n") else "\n") + pd.DataFrame([dict(zip(COLS, (*r, now))) for r in ROWS(c0)])[COLS].to_csv(index=False, header=False, lineterminator="\n"))
    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому: ключи других листов не теряются
    cp[KEY] = dict(spec_sha256=_sha(spec), registered_at=now, n=nb + add, n_wide=wb + addw, n_base=nb, n_wide_base=wb, rows=len(IDS), c0=c0, prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)
    print("C0 %s; N = %d (%d + %d), N_wide = %d (%d + %d); registered_at %s" % (c0, nb + add, nb, add, wb + addw, wb, addw, now))
    return len(IDS)


def check(trials: Path = TRIALS, t_dir: Path = T_DIR, ckpt: Path = CKPT) -> list:
    cur = _read(trials)
    rows = cur[cur["id"].isin(IDS)]
    bad = []
    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():
        bad.append("строк N1.6 в реестре %d из %d (ожидаются ровно id разд. 10)" % (len(rows), len(IDS)))
    reg = sorted(rows["registered_at"].unique())
    if len(reg) != 1:
        bad.append("registered_at не одна: %s" % reg)
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k, c0 = cp.get(KEY) or {}, (cp.get(C0KEY) or {}).get("c0")
    add, addw = (ADD, ADD_WIDE) if c0 else (0, 0)
    ok = k.get("rows") == len(IDS) and [k.get("registered_at")] == reg and isinstance(k.get("n_base"), int) and isinstance(k.get("n_wide_base"), int) and k.get("c0") is c0 and isinstance(c0, bool)
    if not (ok and k.get("n") == k["n_base"] + add and k.get("n_wide") == k["n_wide_base"] + addw):
        bad.append("ключ %s в CHECKPOINT: %s (ожидается rows = 5, c0 = %s из %s, n = n_base + %s, n_wide = n_wide_base + %s, registered_at строк реестра)" % (KEY, k, c0, C0KEY, add, addw))
    want = {r[0]: r[4] for r in ROWS(bool(c0))}
    st = dict(zip(rows["id"], rows["status"]))
    if any(st.get(i) != s for i, s in want.items()):
        bad.append("статус строк не соответствует S.T.C0 = %s" % c0)
    raw = trials.read_bytes() if trials.exists() else b""
    if "prior_bytes" in k and hashlib.sha256(raw[: k["prior_bytes"]]).hexdigest() != k.get("prior_sha256"):
        bad.append("прежняя часть реестра изменена (sha256 первых %s байт ≠ записанному)" % k["prior_bytes"])
    ps = [t_dir / n for n in _parquet(t_dir)]
    if ps and len(reg) == 1:
        first = min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps)
        bad += [] if _t(reg[0]) < first else ["registered_at %s не раньше mtime самого раннего parquet %s" % (reg[0], first)]
    kt = RR._key_time(cp, "S.T.eval")
    if len(reg) == 1 and kt is not None and not _t(reg[0]) < kt:
        bad.append("registered_at не раньше времени ключа S.T.eval")
    return bad


if __name__ == "__main__":
    if "--check" in sys.argv:
        b = check()
        r = _read(TRIALS)
        r = r[r["id"].isin(IDS)]
        k = (json.loads(CKPT.read_text(encoding="utf-8")).get(KEY) or {})
        print("check %s: строк %d; registered_at %s; parquet в T: %d; N %s / N_wide %s" % ("ok" if not b else "FAIL " + "; ".join(b), len(r), sorted(r["registered_at"].unique()), len(_parquet(T_DIR)), k.get("n"), k.get("n_wide")))
        sys.exit(1 if b else 0)
    if "--register" in sys.argv:
        print("реестр N1.6: добавлено строк %d" % register())
    else:
        raise SystemExit("укажите --register (однократно) или --check")
