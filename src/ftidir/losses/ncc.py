# Third Party
import torch as t

# Normalized cross-correlation, from Bob de Vos's TorchIR:
# https://github.com/BDdeVos/TorchIR


class StableStd(t.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        assert tensor.numel() > 1
        ctx.tensor = tensor.detach()
        result = t.std(tensor).detach()
        ctx.result = result.detach()
        return result

    @staticmethod
    def backward(ctx, grad_output):
        tensor, result = ctx.tensor, ctx.result
        return (
            (2.0 / (tensor.numel() - 1.0))
            * (grad_output.detach() / (result * 2 + 1e-6))
            * (tensor - tensor.mean())
        )


def loss(fixed: t.Tensor, warped: t.Tensor, e=1e-10) -> t.Tensor:
    """Negative normalized cross-correlation of two sample vectors."""
    assert fixed.shape == warped.shape, "Inputs are not of similar shape"
    cc = ((fixed - fixed.mean()) * (warped - warped.mean())).mean()
    return -cc / (StableStd.apply(fixed) * StableStd.apply(warped) + e)
