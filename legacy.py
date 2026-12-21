"""Restricted reader exclusively for the SHA-256 pinned legacy FinBERT checkpoint."""
import pickle
from collections import OrderedDict
import torch

class Unpickler(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2,
                 ('collections','OrderedDict'):OrderedDict,
                 ('torch','LongStorage'):torch.LongStorage,
                 ('torch','FloatStorage'):torch.FloatStorage}
        if (module,name) not in allowed:
            raise pickle.UnpicklingError('Unexpected checkpoint class')
        return allowed[module,name]

def load(stream,**kwargs):
    return Unpickler(stream,**kwargs).load()
