from pathlib import Path
import numpy as np
from prepare import files
from experiment import K
import shutil
for name in K:
    list(files(name,Path('data')))
    with np.load('data/'+name+'.npz') as data:
        assert len(data['cuts'])==3
        assert np.all(data['cuts'][1:]>data['cuts'][:-1])
        assert (np.bincount(data['part'])>0).all()
assert shutil.disk_usage('.').free>=3*2**30
