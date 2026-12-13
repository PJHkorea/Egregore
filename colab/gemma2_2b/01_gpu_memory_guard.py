import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.15"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


