from pathlib import Path
import os
import pytest
import flow8


def test_three_exact(tmp_path,monkeypatch):
    import retry327
    pins={'retry327.py':flow8.digest(flow8.SEVEN/'retry327.py')}
    prefix={}
    for name in retry327.PREFIX:
        p=tmp_path/name
        p.write_text(name)
        prefix[name]=pins[os.path.relpath(p,flow8.SEVEN)]=flow8.digest(p)
    monkeypatch.setattr(retry327,'PREFIX',prefix)
    assert flow8.archived(pins,tmp_path)==set(tmp_path.iterdir())
    for name in prefix:
        p=tmp_path/name
        key=os.path.relpath(p,flow8.SEVEN)
        error=(ValueError,RuntimeError,AssertionError,KeyError)
        with pytest.raises(error):
            flow8.archived({k:v for k,v in pins.items() if k!=key},tmp_path)
        with pytest.raises(error):
            flow8.archived(dict(pins,**{key:'0'*64}),tmp_path)
        p.write_text(name+'x')
        with pytest.raises(error):
            flow8.archived(pins,tmp_path)
        p.write_text(name)
    (tmp_path/'fourth').touch()
    with pytest.raises(error):
        flow8.archived(pins,tmp_path)
