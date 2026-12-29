"""Bidirectional encoder attention. Input and output layout: B,S,H,D."""
import argparse
import json
import os
import sys


def select(torch, device, flash):
    if device == "cpu" and not flash:
        return "cpu", "eager"
    if device in ("auto", "npu"):
        try:
            import torch_npu
            if torch.npu.is_available():
                if flash:
                    raise RuntimeError("FlashAttention requires CUDA. Select cuda explicitly on mixed hosts.")
                return "npu", "npu_fusion_attention"
        except (ImportError, OSError) as error:
            print(error, file=sys.stderr)
        if device == "npu":
            raise RuntimeError("NPU unavailable")
    if device != "cpu" and torch.cuda.is_available():
        if flash and torch.cuda.get_device_capability()[0] < 8:
            raise RuntimeError("Repository FA2 requires sm80+")
        return "cuda", "flash_attn" if flash else "xformers"
    if flash or device != "auto":
        raise RuntimeError("Requested accelerator unavailable")
    return "cpu", "eager"


def attention(q, k, v, valid, dropout, backend):
    """Equal heads, standard scale, bool valid[B,S], at least one valid key/row."""
    import torch
    batch, seq, heads, dim = q.shape
    if k.shape != q.shape or v.shape != q.shape or valid.shape != (batch, seq):
        raise ValueError("Expected equal QKV shapes and [B,S] validity mask")
    if valid.dtype != torch.bool or not valid.any(dim=1).all():
        raise ValueError("Expected boolean mask with nonempty sequences")
    blocked = ~valid[:, None, None, :]
    if backend == "npu_fusion_attention":
        import torch_npu
        return torch_npu.npu_fusion_attention(
            q, k, v, head_num=heads, input_layout="BSND",
            atten_mask=blocked.expand(batch, 1, seq, seq).contiguous(),
            scale=dim ** -0.5, keep_prob=1.0 - dropout)[0]
    if backend == "xformers":
        from xformers.ops import memory_efficient_attention
        width = (seq + 7) // 8 * 8
        bias = q.new_zeros(batch, 1, 1, width)[..., :seq]
        bias.masked_fill_(blocked, float("-inf"))
        return memory_efficient_attention(q, k, v, attn_bias=bias.expand(batch, heads, seq, seq), p=dropout)
    if backend == "flash_attn":
        from flash_attn import flash_attn_varlen_func
        lengths = valid.sum(1, dtype=torch.int32)
        offsets = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        packed = flash_attn_varlen_func(q[valid], k[valid], v[valid], offsets, offsets, seq, seq, dropout)
        return torch.zeros_like(q).masked_scatter(valid[..., None, None], packed)
    if backend == "eager":
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) * dim ** -0.5
        probabilities = scores.masked_fill(blocked, float("-inf")).softmax(-1)
        probabilities = torch.nn.functional.dropout(probabilities, p=dropout, training=dropout > 0)
        return (probabilities @ v.transpose(1, 2)).transpose(1, 2)
    raise ValueError(backend)


def probe():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cuda", "npu", "cpu"], default="auto")
    parser.add_argument("--flash", action="store_true")
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    args = parser.parse_args()
    import torch
    device, backend = select(torch, args.device, args.flash)
    report = dict(device=device, backend=backend, torch=torch.__version__, tested=False)
    print(json.dumps(report), flush=True)
    if device == "cpu":
        return
    index = int(os.environ.get("LOCAL_RANK", "0"))
    getattr(torch, device).set_device(index)
    valid = torch.arange(32, device=device)[None, :] < torch.tensor([[32], [17]], device=device)
    inputs = [torch.randn(2, 32, 2, args.head_dim, device=device,
                          dtype=getattr(torch, args.dtype), requires_grad=True) for _ in range(3)]
    out = attention(*inputs, valid, 0.0, backend)
    q, k, v = [x.float().transpose(1, 2) for x in inputs]
    scores = (q @ k.transpose(-1, -2)) * args.head_dim ** -0.5
    ref = (scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1) @ v).transpose(1, 2)
    torch.testing.assert_close(out[valid].float(), ref[valid], atol=0.03, rtol=0.03)
    out[valid].float().square().mean().backward()
    if not all(x.grad is not None and torch.isfinite(x.grad).all() for x in inputs):
        raise RuntimeError("Invalid gradients")
    print(json.dumps(dict(report, tested=True, dtype=args.dtype, head_dim=args.head_dim)))


if __name__ == "__main__":
    probe()
