"""Re-estimate and certify primary weights independently, replay in separate directory."""
import krug556 as m
m.EARLY_APPROVED=True
m.FINAL_APPROVED=False
m.VERIFY=True
m.REPLAY=True
m.OUT=m.ROOT/'proverka/early_replay_556'
m.early()
