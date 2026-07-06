from __future__ import annotations

from lightning.pytorch.callbacks import Callback


class GradientStatsCallback(Callback):
    def __init__(self, every_n_steps: int = 1):
        self.every_n_steps = max(int(every_n_steps), 1)

    @staticmethod
    def _grad_rms(module) -> float:
        numel = 0
        sq_sum = 0.0
        for p in module.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            sq_sum += g.pow(2).sum().item()
            numel += g.numel()
        return (sq_sum / max(numel, 1)) ** 0.5

    def on_after_backward(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        if trainer.global_step % self.every_n_steps != 0:
            return
        if not trainer.is_global_zero:
            return

        total_norm_sq = 0.0
        max_abs = 0.0
        num_none = 0
        num_params = 0

        for p in pl_module.parameters():
            num_params += 1
            if p.grad is None:
                num_none += 1
                continue
            g = p.grad.detach()
            total_norm_sq += g.pow(2).sum().item()
            max_abs = max(max_abs, g.abs().max().item())

        total_norm = total_norm_sq**0.5
        pl_module.log("grad/total_l2", total_norm, on_step=True, prog_bar=False, rank_zero_only=True)
        pl_module.log("grad/max_abs", max_abs, on_step=True, prog_bar=False, rank_zero_only=True)
        pl_module.log(
            "grad/none_frac", num_none / max(num_params, 1), on_step=True, prog_bar=False, rank_zero_only=True
        )

        if hasattr(pl_module, "model") and hasattr(pl_module.model, "encoder"):
            pl_module.log(
                "grad_rms/encoder",
                self._grad_rms(pl_module.model.encoder),
                on_step=True,
                prog_bar=False,
                rank_zero_only=True,
            )
        if hasattr(pl_module, "model") and hasattr(pl_module.model, "decoder"):
            pl_module.log(
                "grad_rms/decoder",
                self._grad_rms(pl_module.model.decoder),
                on_step=True,
                prog_bar=False,
                rank_zero_only=True,
            )
        if hasattr(pl_module, "model") and hasattr(pl_module.model, "prior"):
            pl_module.log(
                "grad_rms/prior",
                self._grad_rms(pl_module.model.prior),
                on_step=True,
                prog_bar=False,
                rank_zero_only=True,
            )
