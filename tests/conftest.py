import os

import torch

torch.set_num_threads(2)
if os.environ.get("CUDA_VISIBLE_DEVICES") == "":   # a CUDA build of torch with the GPU hidden: keep torch.export's Triton probes off it
    from masklm_fast.build import hide_cuda_probes
    hide_cuda_probes(torch)
