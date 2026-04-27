import torch

def _fit_length(x, n, pad_mode="repeat_last"):
    """x: tensor with shape [B,...]"""
    b = x.shape[0]
    if b == n:
        return x
    if b > n:
        return x[:n]
    # b < n -> pad
    if pad_mode == "repeat_last":
        last = x[-1:].repeat(n - b, *([1] * (x.ndim - 1)))
        return torch.cat([x, last], dim=0)
    elif pad_mode == "loop":
        idx = torch.arange(n, device=x.device) % b
        return x[idx]
    else:
        raise ValueError(f"Unknown pad_mode: {pad_mode}")

class ScalarMaskBlend:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "a": ("IMAGE",),
                "b": ("IMAGE",),
                "mask": ("MASK",),
                "length_mode": (["trim_to_min", "match_a", "match_b"],),
                "pad_mode": (["repeat_last", "loop"],),
                "clamp_mask": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "blend"
    CATEGORY = "video"

    def blend(self, a, b, mask, length_mode="trim_to_min", pad_mode="repeat_last", clamp_mask=True):
        # Ensure same device/dtype
        device = a.device
        dtype = a.dtype
        b = b.to(device=device, dtype=dtype)
        mask = mask.to(device=device, dtype=dtype)

        Ba, Bb, Bm = a.shape[0], b.shape[0], mask.shape[0]

        # Decide target length
        if length_mode == "trim_to_min":
            n = min(Ba, Bb, Bm)
        elif length_mode == "match_a":
            n = Ba
        elif length_mode == "match_b":
            n = Bb
        else:
            raise ValueError(f"Unknown length_mode: {length_mode}")

        if n <= 0:
            raise RuntimeError("Empty batch after alignment.")

        # Broadcast 1-frame mask to n frames (common case)
        if Bm == 1 and n > 1:
            mask = mask.repeat(n, 1, 1)

        # Fit lengths
        a = _fit_length(a, n, pad_mode=pad_mode)
        b = _fit_length(b, n, pad_mode=pad_mode)
        mask = _fit_length(mask, n, pad_mode=pad_mode)

        # Per-frame scalar weight w: [B,1,1,1]
        w = mask.mean(dim=(1, 2), keepdim=True).unsqueeze(-1)

        if clamp_mask:
            w = torch.clamp(w, 0.0, 1.0)

        out = a * (1.0 - w) + b * w
        return (out,)

NODE_CLASS_MAPPINGS = {
    "ScalarMaskBlend": ScalarMaskBlend
}
