import platform
import sys
import torch
import numpy as np

print('Python:', sys.version.split()[0])
print('Machine architecture:', platform.machine())
print('macOS:', platform.mac_ver()[0] or 'not macOS')
print('NumPy:', np.__version__)
print('PyTorch:', torch.__version__)
print('MPS built:', torch.backends.mps.is_built())
print('MPS available:', torch.backends.mps.is_available())
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
x = torch.randn(4, 8, device=device)
print('Tensor calculation:', (x @ x.T).shape, 'on', device)
