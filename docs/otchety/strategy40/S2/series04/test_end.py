"""Small calendars with known outcomes and no external inputs."""
import numpy as np


def test_calendar_collision_keeps_first_and_uses_previous_gaps():
    from .rules211 import schedule
    m=np.repeat(np.arange(6),20)
    d=np.array([2,8,15,24,31,42])
    assert schedule(d,m,'C')==[(2,20),(24,40),(42,60)]
    assert schedule(d,m,'B')==[(42,49)]
    assert len(schedule(d,m,'A'))==6
