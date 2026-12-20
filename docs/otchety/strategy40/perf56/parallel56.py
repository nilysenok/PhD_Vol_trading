"""Private, ordered process pool per calculation and role. No inherited process state."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
import pickle


def _initialize(factory, name, size):
    global _worker
    # Only the parent creates this payload. Each process owns its decoded copy.
    block = SharedMemory(name=name)
    try:
        args = pickle.loads(block.buf[:size])
    finally:
        block.close()
    _worker = factory(*args)


def _call(request):
    method, arg = request
    return getattr(_worker, method)(arg)


@contextmanager
def dispatch(workers, factory, *args):
    if workers < 1:
        raise ValueError("at least one worker required")
    if workers == 1:
        local = factory(*args)
        yield lambda method, items: map(getattr(local, method), items)
        return
    # A large initializer in the spawn pipe makes imports effectively serial.
    # Transfer it once and let all workers start with just the shared block name.
    payload = pickle.dumps(args, protocol=5)
    size = len(payload)
    block = SharedMemory(create=True, size=size)
    try:
        block.buf[:size] = payload
        del payload
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                 initializer=_initialize, initargs=(factory, block.name, size)) as pool:
            yield lambda method, items: pool.map(_call, ((method, arg) for arg in items))
    finally:
        block.close()
        block.unlink()
