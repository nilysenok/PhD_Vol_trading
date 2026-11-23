"""UE: заморозка, замок и единственный скрипт допуска (карточка `docs/otchety/harj_struct/DRE/UE/CARD.md` разд. 8–9, 11; гейты `UE/GATES_KB.md`; seeds — `UE/SEEDS.md`). Образец — `drg_syn_chk`.
Только синтетика над RG^syn / W9: RV_syn = Y (миры `due_syn`); реальная RV t⁺ — NaN (`wdr_walk.syn_frame`). Проверки `--pre` — `due_syn_pre` (сверка сохранённых копий входов — только `inputs`).
- `--pre` (seeds 49300…49305): inputs, frame, nest, kkt, fix, pit, seeds, scan, reg. `--smoke` — код условий допуска на seeds разработки 49310…49394 (не допуск, ничего не пишет);
  `--lock-test` — заморозка, замок, единственность на путях scratchpad `ue/lock/` (seeds 49395…49397).
- `--freeze` — **координатор**: `UE/FREEZE.json` (`"v": "due-freeze-1"`); повтор — отказ. `--admit` — **один запуск координатора после «зафиксировано»**: нет FREEZE или sha ≠ FREEZE — отказ до замка (сверка по каждому файлу, № 192);
  замок `UE/ADMIT.lock` (`"v": "due-lock-1"`) до первого расчёта, не снимается; результат `UE/ADMIT.json` (`"v": "due-admit-1"`); seeds 49600…49694.
Условия допуска (A-B8, A-B8w, A-NZ, A-FP, A-RG, A-F) и диагностика — `due_syn.syn` (пороги там же; CARD разд. 8). Запуск: python3 -W ignore -m models_v2.s18.due_syn_chk --pre | --smoke | --lock-test | --freeze | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from models_v2.s18 import due_syn as SY  # noqa: E402
from models_v2.s18 import due_syn_pre as PR  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wdr_data as WDD  # noqa: E402
from models_v2.s18 import wdr_walk as DW  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402

ROOT, OUTD, CFG, PRE, DEV, ADM = PR.ROOT, PR.OUTD, PR.CFG, PR.PRE, PR.DEV, PR.ADM
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
UE_OUT = ROOT / "data/regen/harj_struct/DRE/UE"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/ue")
_sha, SHA_IN, FILES_FIX, _cfg_bad = PR._sha, PR.SHA_IN, PR.FILES_FIX, PR._cfg_bad
_D = PR._D


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name, FREEZE.name)) -> dict:
    """sha реестра и ключей, rck, рядов W9/X и W15/DR, рядов и документов RG, документов UE (кроме ADMIT.*, FREEZE и файлов GATES*, в которые авторы пишут EVIDENCE); существование выходов UE."""
    rgd, rgo = ROOT / "docs/otchety/harj_struct/DRE/RG", ROOT / "data/regen/harj_struct/DRE/RG"
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in (DW.W9_PATH.parent, DW.OUT, rgo) if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for d in (rgd, outd) if d.exists() for p in sorted(d.glob("*")) if p.is_file() and p.name not in skip and not p.name.startswith("GATES")]
    out = {str(p): _sha(p) for p in fs}
    out["выходы UE существуют"] = str(UE_OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов (модули `models_v2/**` в sys.modules) + rck, W9-U1n, бары SBER, IMOEX + sha массивов склада."""
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): _sha(f) for f in fs}
    src = WDD.Src().p
    out.update({os.path.relpath(p, ROOT): _sha(p) for p in (WFD.RCK, DW.W9_PATH, src.bars_dir / "SBER.parquet", src.new_sber, src.imoex_archive)})
    out["store_sha256"] = DW.STORE_SHA
    return out


def _shas() -> dict:
    return {"files": {f: _sha(ROOT / f) for f in FILES_FIX}, "inputs": {f: _sha(ROOT / f) for f in SHA_IN}, "closure": closure()}


def syn(cfg: dict, admit: bool = False) -> tuple:
    return SY.syn(_D(), cfg, admit)


def freeze(path: Path, out: Path, lock: Path) -> dict:
    if path.exists() or out.exists() or lock.exists():
        raise SystemExit("%s, %s или %s уже есть — заморозка одна, повтор отказан" % (path.name, out.name, lock.name))
    rec = {"v": "due-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": _shas()}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s: файлов %d, входов %d, модулей и входов замыкания %d" % (path.name, len(rec["sha256"]["files"]), len(rec["sha256"]["inputs"]), len(rec["sha256"]["closure"])))
    return rec


def frozen_bad(path: Path) -> list:
    """Сверка по каждому файлу, входу и модулю отдельно (не через `{**files, **closure}`, № 192)."""
    if not path.exists():
        return ["нет %s (заморозка до допуска)" % path.name]
    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()
    return ["%s: %s ≠ FREEZE" % (g, k) for g in ("files", "inputs", "closure") for k in sorted(set(fr.get(g, {})) | set(now[g])) if fr.get(g, {}).get(k) != now[g].get(k)]


def _seeds_rec(cfg: dict) -> dict:
    return {k: ([v[0], v[-1]] if v else []) for k, v in cfg.items()}


def admit(cfg: dict, out: Path, lock: Path, frz: Path, pre=None) -> int:
    """Единственный допуск. До замка: FREEZE есть и sha каждого файла, входа и модуля = FREEZE; нет замка и результата. Замок — до первого расчёта, не снимается."""
    fb = frozen_bad(frz)
    if fb:
        raise SystemExit("заморозка не сверяется — допуск отказан до замка: %s" % "; ".join(fb[:5]))
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    t0 = time.time()
    lock.write_text(json.dumps({"v": "due-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": _seeds_rec(cfg), "sha256": _shas()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name, frz.name))
    bad = (pre or PR.pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items() if v})
    b, res = syn(cfg, admit=True)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before
    ok = ro and not any(bad.values())
    rec = {"v": "due-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "elapsed_sec": round(time.time() - t0, 1), "admitted": ok, "fail": {k: x for k, x in bad.items() if x},
           "read_only": ro, "sha256": _shas(), "seeds": _seeds_rec(cfg), "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("только чтение: %s; записан %s; admit: %s" % (ro, out.name, "ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    """Заморозка, замок и единственность на временных путях scratchpad `ue/lock/` (seeds `CFG["lock"]`); проверки `--pre` заменены пустым набором (их проверяет `--pre`)."""
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, frz, bad = d / "ADMIT.json", d / "ADMIT.lock", d / "FREEZE.json", []
    for p in (out, lock, frz):
        if p.exists():
            p.unlink()
    try:
        admit(CFG["lock"], out, lock, frz, pre=lambda: bad.append("расчёт без заморозки") or {})
        bad.append("допуск без FREEZE не отказан")
    except SystemExit as e:
        print("lock-test: без FREEZE отказ до замка (замка нет: %s): %s" % (not lock.exists(), e))
    freeze(frz, out, lock)
    rec = json.loads(frz.read_text(encoding="utf-8"))
    rec["sha256"]["files"][next(iter(rec["sha256"]["files"]))] = "0" * 64
    frz2 = d / "FREEZE_bad.json"
    frz2.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    try:
        admit(CFG["lock"], out, lock, frz2, pre=lambda: bad.append("расчёт при чужом sha") or {})
        bad.append("допуск при sha ≠ FREEZE не отказан")
    except SystemExit as e:
        print("lock-test: sha файла ≠ FREEZE — отказ до замка (замка нет: %s): %s" % (not lock.exists(), str(e)[:90]))
    bad += [] if not lock.exists() else ["замок записан при отказе заморозки"]
    frz2.unlink()
    order = []
    rc = admit(CFG["lock"], out, lock, frz, pre=lambda: order.append(lock.exists()) or {})
    r1, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "due-lock-1" and lk["seeds"]["null"] == [49395, 49395] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if r1["v"] == "due-admit-1" and "null_x" in r1["result"] and "ue" in r1["result"] and "rev" in r1["result"] else ["содержимое результата"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        try:
            admit(CFG["lock"], out, lock, frz, pre=lambda: bad.append("расчёт при существующем %s" % what) or {})
            bad.append("повтор при существующем %s не отказан" % what)
        except SystemExit as e:
            print("lock-test: повтор при существующем %s отказан до расчёта: %s" % (what, e))
    try:
        freeze(frz, out, lock)
        bad.append("повторная заморозка не отказана")
    except SystemExit:
        print("lock-test: повторная заморозка отказана: True")
    for p in (out, lock):
        if p.exists():
            p.unlink()
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, frz, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, frz, pre=lambda: bad.append("расчёт после исключения") or {})
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения замок остался, результата нет, повтор отказан: True")
    for p in (lock2, frz):
        p.unlink()
    live = FREEZE.exists() or ADMIT.exists() or LOCK.exists()
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые FREEZE.json / ADMIT.* существуют: %s" % (rc, order == [True], live))
    return bad + (["боевой FREEZE.json или ADMIT.* существует"] if live else [])


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "lock-test", "freeze", "admit") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK, FREEZE)
    if mode == "freeze":
        freeze(FREEZE, ADMIT, LOCK)
        return 0
    key = "lock" if mode == "lock-test" else mode
    if key in CFG and _cfg_bad(CFG[key], *DEV, key):
        raise SystemExit("режим %s: seeds вне 49300…49399 — отказ" % mode)
    before = snapshot()
    if mode == "pre":
        bad = PR.pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad = {"syn": syn(CFG[mode])[0]}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра и ключей, rck, рядов W9/X и W15/DR, рядов и документов RG, документов UE кроме FREEZE/ADMIT.* и GATES*; выходов UE нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
