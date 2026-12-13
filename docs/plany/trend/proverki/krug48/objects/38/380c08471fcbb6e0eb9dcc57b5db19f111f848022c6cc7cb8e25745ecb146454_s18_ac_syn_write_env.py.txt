"""AC-SYN-T, тестировщик: стенд записи `ac_syn.write` на копиях в tmp (боевой CHECKPOINT / `S_AC_SYN.csv` не трогаются). `Env` — копия CHECKPOINT с честным `S.AC.FREEZE` (замыкание модулей — реальное, `AF.modules` подменён на готовый список,
чтобы не запускать процесс на каждый `pre`), подменённый `multiprocessing.get_context` (пул не запускается: `FakePool` отдаёт построенные повторы), журнал создания пула и запросов.
`patch(mod)` направляет модуль (боевой или мутант) на tmp-файлы. Проверочный сид не вызывается, флаг `ac_world._flag` сбрасывается после каждого теста."""
import json
import multiprocessing

import s18_ac_syn_helpers as H

R = 96


class FakePool:
    created: list = []
    tasks: list = []
    canned: dict = {}
    side = None
    tweak = None

    def __init__(self, n, initializer=None, initargs=()):
        FakePool.created.append(dict(n=n, initializer=initializer, initargs=initargs))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def imap_unordered(self, fn, tasks):
        FakePool.tasks = list(tasks)
        FakePool.fn = fn
        if FakePool.side:
            FakePool.side()
        for s, r, _name in FakePool.tasks:
            o = {k: (dict(v) if isinstance(v, dict) else v) for k, v in FakePool.canned[(s, r)].items()}
            if FakePool.tweak:
                FakePool.tweak(o)
            yield o


class Env:
    def __init__(self, tmp, mp, closure, mutate_cp=None):
        from models_v2.s18 import ac_freeze as AF
        from models_v2.s18 import ac_world as AC
        from models_v2.s18 import r_reg as RR
        self.AF, self.AC, self.RR, self.tmp, self.mp = AF, AC, RR, tmp, mp
        cp = json.loads(H.CKPT.read_text(encoding="utf-8"))
        cp.pop("S.AC.SYN", None)
        cp.pop("S.AC.FREEZE", None)
        cp["S.AC.FREEZE"] = AF.key_of(cp, closure, "c" * 40, "14.11.2026 18:00:00")
        if mutate_cp:
            mutate_cp(cp)
        self.ck, self.csv = tmp / "CHECKPOINT.json", tmp / "S_AC_SYN.csv"
        self.csv.unlink(missing_ok=True)
        self.ck.write_text(RR._dump(cp), encoding="utf-8")
        self.cp, self.closure = cp, closure
        FakePool.created, FakePool.tasks, FakePool.side, FakePool.tweak = [], [], None, None
        F = H.make_syn_F(H.good_share, R, damp=0.001)
        FakePool.canned = {k: dict(scen=k[0], r=k[1], f=f, bad=[], bad_calls=0, leaked=0, wall=0.0) for k, f in F.items()}
        mp.setattr(multiprocessing, "get_context", lambda name: type("C", (), {"Pool": FakePool}))
        mp.setattr(AF, "modules", lambda: list(closure))
        self.before_flag = AC._flag["valid"]

    def patch(self, mod):
        self.mp.setattr(mod, "CKPT", self.ck)
        self.mp.setattr(mod, "CSV", self.csv)
        return mod

    def sha(self):
        return H.sha(self.ck)

    def untouched(self, before) -> bool:
        return self.sha() == before and not self.csv.exists() and not self.ck.with_suffix(".json.tmp").exists()

    def close(self):
        self.AC.set_valid_flag(False)
