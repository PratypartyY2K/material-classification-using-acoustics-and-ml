"""Print system and PyTorch accelerator information."""
import platform
import sys
import numpy as np
import torch

print('Python:', sys.version.split()[0])
print('OS:', platform.system(), platform.release())
print('Machine architecture:', platform.machine())
print('NumPy:', np.__version__)
print('PyTorch:', torch.__version__)
print('CUDA built:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA GPU:', torch.cuda.get_device_name(0))
print('MPS built:', torch.backends.mps.is_built())
print('MPS available:', torch.backends.mps.is_available())

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
x = torch.randn(4, 8, device=device)
print('Tensor calculation:', (x @ x.T).shape, 'on', device)
