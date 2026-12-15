"""S16 public interface check after successful inventory."""
from models_v2.gl3v.gibrid import markets573 as m

if __name__ == '__main__':
    for end in m.ENDS:
        g=m.grid(end)
        assert set(g)==set(m.NAMES)
        for x in g.values():
            assert x.index.is_monotonic_increasing and x.index.is_unique
            assert x.index.equals(x.index.normalize())
            assert x.notna().any(axis=0).size==51
            assert list(x.columns)==list(range(51))
            assert x.notna().any(axis=1).all()
            assert x.dtypes.eq(float).all()
        print(end,'PASS',flush=True)
