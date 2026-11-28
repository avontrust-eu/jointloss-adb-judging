"""Small explicit compatibility adapter. ru_maxrss is always KiB here.
Never substitute current RSS for peak RSS. Only RUSAGE_SELF is supported.
This module does not shadow Python's standard-library resource module.
"""
import sys
from types import SimpleNamespace
RUSAGE_SELF=0

def peak_rss_bytes():
 if sys.platform!='win32':
  import resource
  peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  return int(peak if sys.platform=='darwin' else peak*1024)
 import psutil
 info=psutil.Process().memory_info()
 peak=getattr(info,'peak_wset',None)
 if peak is None:raise RuntimeError('Peak working-set memory unavailable; current RSS is not a peak measurement')
 return int(peak)

def getrusage(who):
 if who!=RUSAGE_SELF:raise ValueError('Only RUSAGE_SELF is supported by this adapter')
 return SimpleNamespace(ru_maxrss=peak_rss_bytes()/1024)
