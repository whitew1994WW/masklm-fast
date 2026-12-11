import os
import sys

try:
    import torch
except ImportError:   # only the tests of the build need PyTorch
    torch = None
if torch is not None:
    torch.set_num_threads(2)
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":   # a CUDA build of torch with the GPU hidden: keep torch.export's Triton probes off it
        from masklm_fast.build import hide_cuda_probes
        hide_cuda_probes(torch)
sys.path.insert(0, os.path.dirname(__file__))
