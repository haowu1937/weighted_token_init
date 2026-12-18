"""The fixed worker wrapper accepts only an already checked Python entrypoint."""
import os
import runpy
import sys

sys.argv=sys.argv[1:]
if os.environ['CUDA_VISIBLE_DEVICES']:
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Expected exactly one usable CUDA device')
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
sys.path.insert(0,os.getcwd())
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as exc:
    if exc.code not in (0,None): raise
if os.environ['CUDA_VISIBLE_DEVICES'] and torch.cuda.max_memory_allocated()==0:
    raise RuntimeError('GPU workload made no PyTorch CUDA allocation')
