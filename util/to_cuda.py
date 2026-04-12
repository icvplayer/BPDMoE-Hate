import torch
# 在文件顶部 import 之后增加
from typing import Any, Dict, List, Tuple, Union
from transformers.tokenization_utils_base import BatchEncoding

# 替换原来的 to_cuda 函数
def to_cuda(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    elif isinstance(obj, BatchEncoding):                      # ① 先判断 BatchEncoding
        return {k: to_cuda(v, device) for k, v in obj.items()}
    elif isinstance(obj, dict):                               # ② 普通 dict
        return {k: to_cuda(v, device) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return type(obj)(to_cuda(x, device) for x in obj)
    else:
        return obj