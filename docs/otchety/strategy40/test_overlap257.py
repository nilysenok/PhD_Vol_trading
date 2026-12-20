from audit_overlap257 import match


def test_edge_does_not_count_as_shared_exposure():
    m=match([(0,3,7,10)],[(0,7,9,10),(1,3,7,5)])
    assert m['pairs']==0 and m['touching']==1 and m['left']['shared_cents']==0


def test_two_partial_matches_count_money_once():
    m=match([(0,10,200,30)],[(0,9,11,-4),(0,56,200,22),(0,350,410,-1)])
    assert m['pairs']==2 and m['same_exits']==1
    assert m['left']['shared_cents']==30 and m['right']['shared_cents']==18
    assert m['right']['other_cents']==-1 and m['left']['shared']==1
