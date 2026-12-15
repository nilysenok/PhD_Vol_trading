"""Minimal task-specific resource check; no machine inventory is saved."""
import os
from pathlib import Path
import re
import subprocess


def resources():
    here = Path(__file__).resolve().parent
    disk = os.statvfs(here)
    text = subprocess.run(['vm_stat'],capture_output=True,text=True,check=True).stdout
    page = int(re.search(r'page size of (\d+) bytes',text).group(1))
    def pages(name):
        match = re.search(r'^'+re.escape(name)+r':\s+(\d+)',text,re.M)
        return int(match.group(1)) if match else 0
    available = (pages('Pages free')+pages('Pages inactive')+pages('Pages speculative'))*page
    result = dict(disk_free_bytes=disk.f_bavail*disk.f_frsize,
                  reclaimable_memory_estimate_bytes=available,
                  memory_method='free+inactive+speculative pages; not a guaranteed reservation',
                  additional_memory_budget_bytes=4*1024**3,disk_budget_bytes=32*1024**2)
    result['resource_gate_passed'] = available >= 4*1024**3 and result['disk_free_bytes'] >= 32*1024**2
    return result
