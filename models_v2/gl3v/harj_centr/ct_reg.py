"""HARJ-CENTR: регистрация круга (`--reg`) и условия счёта. Отказ ДО записи, если `K<N>/KARTOCHKA.md`, `SETKA.json`, `KLETKI.csv` не закоммичены без изменений в HEAD (git), и если код пакета изменён после записи `code_sha`
(`K<N>/KARTA.json`, пишется при регистрации), если правку не принял `--krug N --perekod` (запись `perekod` реестра). Регистрация пишет sha карточки, кода и параметров и ВСЕ пары (id, h) и (id.T2019, h) в реестр до счёта; частичной регистрации нет. Счёт (`need_registered`) запрещён,
пока не зарегистрированы все пары, и после правки счётного кода или карточки."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime

from . import ct_reestr as RE, ct_spec as S

CARD = ("KARTOCHKA.md", "SETKA.json", "KLETKI.csv")


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=S.ROOT, capture_output=True, text=True)


def need_committed(n: int) -> None:
    """Файлы карточки круга закоммичены и совпадают с HEAD (не изменены, не в индексе, не новые); иначе отказ."""
    for name in CARD:
        f = S.docs(n) / name
        rel = str(f.relative_to(S.ROOT))
        if not f.exists():
            S.die(f"{rel}: файла нет")
        if git("ls-files", "--error-unmatch", "--", rel).returncode != 0:
            S.die(f"{rel}: не закоммичен (не под git) — регистрация только после коммита карточки")
        if git("status", "--porcelain", "--untracked-files=all", "--", rel).stdout.strip() or git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:
            S.die(f"{rel}: изменён относительно HEAD — регистрация только после коммита карточки")


def karta_file(n: int):
    return S.docs(n) / "KARTA.json"


def pairs_done(cells) -> bool:
    rows = RE.read()
    return all(RE.has_reg(i, h, rows) for i, h in S.pairs(cells))


def cmd_reg(n: int) -> list:
    cells = S.read_cells(n)
    need_committed(n)
    sha, code, f = S.card_sha(n), S.code_sha(), karta_file(n)
    if f.exists():
        k = json.loads(f.read_text(encoding="utf-8"))
        if k["code_sha"] != code and code not in RE.perekod_codes(n):
            S.die("код пакета изменён после записи code_sha — регистрация отказана")
        if k["card_sha"] != sha:
            S.die("карточка изменена после записи sha — регистрация отказана")
        if pairs_done(cells):
            return ["регистрация уже выполнена"]
    done = RE.register(n, cells, sha, code)
    f.write_text(json.dumps({"card_sha": sha, "code_sha": code, "time": datetime.now().isoformat(timespec="seconds"), "kletok": len(cells), "par": len(done)}, ensure_ascii=False), encoding="utf-8")
    RE.write_schet()
    return [f"зарегистрировано пар: {len(done)} (клеток {len(cells)}); sha карточки {sha[:16]}; sha кода {code[:16]}"]


def need_registered(n: int, cells, probe: bool = False) -> None:
    """Расчёт запрещён, пока не зарегистрированы все пары карточки, и после правки счётного кода или карточки; правка кода, принятая перерегистрацией (`--perekod`), не останавливает (`probe` — идёт сама перерегистрация)."""
    rows = RE.read()
    miss = [f"{i}.h{h}" for i, h in S.pairs(cells) if not RE.has_reg(i, h, rows)]
    if miss:
        S.die(f"не зарегистрированы до счёта: {miss[:5]}{'…' if len(miss) > 5 else ''} (всего {len(miss)})")
    reg = RE.accept_code([r for r in rows if r["kind"] == "reg" and r["krug"] == str(n)], n, rows, probe)
    if any(r["code_sha"] != S.code_sha() for r in reg):
        S.die("sha счётного кода изменился после регистрации — расчёт остановлен")
    if any(r["card_sha"] != S.card_sha(n) for r in reg):
        S.die("карточка изменена после регистрации — расчёт остановлен")


def check(n: int, cells, probe: bool = False) -> list:
    """Только чтение: каждая пара зарегистрирована ровно один раз; sha карточки равен текущему; sha кода равен записанному при регистрации или принятому перерегистрацией (`probe` — идёт сама перерегистрация); регистрация раньше любого ряда клетки."""
    bad, rows = [], RE.read()
    code, ok = S.code_sha(), RE.code_accepted(n, rows, probe)
    for i, h in S.pairs(cells):
        k = [r for r in rows if r["kind"] == "reg" and r["id"] == i and r["h"] == str(h)]
        if len(k) != 1:
            bad.append(f"{i} h{h}: регистраций {len(k)}")
        elif k[0]["card_sha"] != S.card_sha(n):
            bad.append(f"{i} h{h}: sha карточки не совпадает с регистрацией")
        elif k[0]["code_sha"] != code and not ok:
            bad.append(f"{i} h{h}: sha кода не совпадает с регистрацией")
    t0 = min((datetime.fromisoformat(r["time"]).timestamp() for r in rows if r["kind"] == "reg" and r["krug"] == str(n)), default=None)
    ps = [p for c in cells for h in S.HORIZONS for p in (S.series_path(c, h, "full", n), S.test_path(c, h, n)) if p.exists()]
    if t0 is not None and ps and min(p.stat().st_mtime for p in ps) < t0:
        bad.append("ряд записан раньше регистрации")
    return bad
