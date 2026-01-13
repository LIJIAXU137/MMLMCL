import torch
# 输出为 False 对应 abiFALSE，True 对应 abiTRUE
print(torch._C._GLIBCXX_USE_CXX11_ABI)