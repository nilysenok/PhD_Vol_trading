from models_v2.gl3v.gibrid.svod150_254 import collect


def test_all():
    a = collect()
    assert a.groupby('round').size().eq(3).all()
    assert (a.better+a.worse+a.equal).eq(6).all()
    assert (a.goals_full+a.goals_test).eq(a.targets).all()
    assert a.improve_all.eq(a.improve_full&a.improve_test).all()
    assert a.loc[a.rule=='H152_P22','equal'].item()==6
    assert a.level3.eq(a.targets==6).all()
