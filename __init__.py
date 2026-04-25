import torch

class ScalarMaskBlend:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "a": ("IMAGE",),   # LatentSync
                "b": ("IMAGE",),   # Original
                "mask": ("MASK",), # shape [B,H,W]，允许 1x1
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "blend"
    CATEGORY = "video"

    def blend(self, a, b, mask):
        # mask ->  w，shape [B,1,1,1]
        w = mask.mean(dim=(1,2), keepdim=True).unsqueeze(-1)
        # out = a*(1-w) + b*w
        out = a * (1.0 - w) + b * w
        return (out,)

NODE_CLASS_MAPPINGS = {
    "ScalarMaskBlend": ScalarMaskBlend
}
