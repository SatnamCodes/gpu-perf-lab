import sys
import torch
import torch.nn.functional as F

def swiglu(gate,up):
    return F.silu(gate)*up
def time_ms(fn , warmup = 20 , iters = 100):
    for _ in range (warmup):
        fn()
    torch.cuda.synchronize()
    start , stop = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range (iters):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop)/iters

def main():
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    variants  = {"torch_eager":swiglu}
    try:
        from swiglu_ext import swiglu_forward
        # kernel computes A * silu(B): A=up, B=gate
        variants["custom_cuda"] = lambda gate, up: swiglu_forward(up, gate)
    except Exception as e:
        print(f"custom kernel unavailable : {e}", file=sys.stderr)
    try:
        variants["torch_compile"] = torch.compile(swiglu)
    except Exception as e:
        print(f"torch.compile unavailable : {e}",file=sys.stderr)


    print("variant , n , ms , gbps")

    for p in range (16,27):
        n=1<<p
        gate = torch.randn(n,device="cuda")
        up = torch.randn(n,device="cuda")
        ref = swiglu(gate, up)
        for name , fn in variants.items():
            torch.testing.assert_close(fn(gate, up), ref, rtol=1e-5, atol=1e-5)
            ms = time_ms(lambda: fn(gate,up))
            gbps = 3*n*4/(ms*1e6)
            print(f"{name} , {n} , {ms:.6f} , {gbps: .2f}")
        del gate,up 
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
