"""S-AL-DOC, тестировщик: общие помощники (тестов здесь нет). API автора: `al_doc.load(rep, ckpt, trials, rck)`, `current(rep, ckpt, **kw) -> str`, `problems(txt, d) -> list`, `check(rep, ckpt, **kw) -> list`.
Мир — КОПИЯ боевых входов в tmp (S_AL_SYN.csv, S_AL_TUNE.csv, AL_AUDIT.md, CHECKPOINT.json читаются, не пишутся); реестр и ключ `S.AL.registered` — настоящим `al_reg.register` на копиях,
таблица DEC и ключ `S.AL.eval` — настоящим `al_eval.write_dec0` на копиях; отчёт — `al_doc.current`. Боевые файлы не пишутся (фикстура `untouched`)."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

import test_s18_al_reg_h as H
from models_v2.s18 import al_doc as D
from models_v2.s18 import al_eval as E
from models_v2.s18 import al_reg as G

BOEVOE = [D.REP / n for n in ("S_AL_SYN.csv", "S_AL_TUNE.csv", "S_AL_DEC.csv", "S_AL_REPORT.md")] + [E.CKPT, G.TRIALS]
HEAD = "# реестр\nid,name,formula,params,status,registered_at\nY1,имя,формула,пар,зарегистрирована,10.11.2026 04:21:03\n"
TXT = "S_AL_REPORT.md"


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def untouched():
    before = [sha(p) if p.exists() else "" for p in BOEVOE]
    yield
    assert [sha(p) if p.exists() else "" for p in BOEVOE] == before, "боевые файлы изменены тестом"


def world(tp) -> dict:
    """Копия входов + регистрация и запись DEC-0 боевым кодом; отчёт ещё не записан."""
    rep, ck, t, d = tp / "rep", tp / "CHECKPOINT.json", tp / "ALL_TRIALS.csv", tp / "AL"
    rep.mkdir(parents=True)
    for n in ("S_AL_SYN.csv", "S_AL_TUNE.csv", "AL_AUDIT.md", "S_AL_SYN_VERIFY.md"):
        if (D.REP / n).exists():
            shutil.copy(D.REP / n, rep / n)
    cp = json.loads(E.CKPT.read_text(encoding="utf-8"))
    for k in (G.KEY, E.KEY):
        cp.pop(k, None)
    H.dump(ck, cp)
    t.write_text(HEAD, encoding="utf-8")
    G.register(now="14.11.2026 13:30:00", trials=t, al_dir=d, ckpt=ck, spec=G.SPEC)
    E.write_dec0(rep, ck)
    return dict(tp=tp, rep=rep, ck=ck, t=t)


def kw(w) -> dict:
    return dict(trials=w["t"])


def write_report(w) -> str:
    txt = D.current(w["rep"], w["ck"], **kw(w))
    (w["rep"] / TXT).write_text(txt, encoding="utf-8")
    return txt


def check(w, mod=D) -> list:
    return mod.check(w["rep"], w["ck"], **kw(w))


def probs(w, mod=D, txt=None) -> list:
    """problems отчёта (по умолчанию — свежая сборка из копий) на данных копии."""
    d = mod.load(w["rep"], w["ck"], **kw(w))
    return mod.problems(mod.build(d) if txt is None else txt, d)


def edit(p: Path, old: str, new: str) -> None:
    s = p.read_text(encoding="utf-8")
    assert s.count(old) >= 1, "нет %r в %s" % (old, p.name)
    p.write_text(s.replace(old, new, 1), encoding="utf-8")


def resync(w) -> None:
    """Согласованная подмена (№ 182 б): sha таблиц в ключах копии = sha изменённых файлов."""
    j = json.loads(w["ck"].read_text(encoding="utf-8"))
    j[E.KEY]["outputs"] = {n: sha(w["rep"] / n) for n in j[E.KEY]["outputs"]}
    j[D.R.SYN]["csv_sha256"] = j[E.KEY]["syn_csv_sha256"] = sha(w["rep"] / "S_AL_SYN.csv")
    H.dump(w["ck"], j)


def num_tokens(s: str) -> list:
    return re.findall(r"(?<![\w.,])[+\-−]?\d+[.,]\d+(?![\w]|[.,]\d)", s)
