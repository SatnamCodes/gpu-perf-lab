import torch 
from swiglu_ext import swiglu_forward

@torch.library.custom_op("swiglu::forward_fp32",mutates_args=(),device_types="cuda")
def swiglu_forward_op(a:torch.Tensor , b: torch.Tensor) -> torch.Tensor:
    return swiglu_forward(a,b)
@swiglu_forward_op.register_fake
def _swiglu_forward_fake(a:torch.Tensor , b: torch.Tensor)->torch.Tensor:
    torch._check(a.shape == b.shape)
    return torch.empty_like(a)