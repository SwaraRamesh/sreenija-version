import torch
import torch.nn as nn
import torch.nn.functional as F

def signed_log(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


class Loss(nn.Module):
    def __init__(self, visibility_weight=0.1,
                 confidence_weight=0.2, eps=1e-6,
                 displacement_weight=0.1):
        super().__init__()
        self.visibility_weight = visibility_weight
        self.confidence_weight = confidence_weight
        self.displacement_weight = displacement_weight
        self.eps = eps

    def forward(self, predictions: dict, batch: dict):
        confidence = predictions["confidence"]
        visibility = predictions["visibility"]
        coordinates = predictions["coordinates"]

        target = batch["xyz_target"]
        visibility_target = batch["visibility"].float()

        # normalization
        pred_scale = coordinates.norm(dim=-1).mean(
            dim=1, keepdim=True
        ).clamp(min=self.eps)

        tgt_scale = target.norm(dim=-1).mean(
            dim=1, keepdim=True
        ).clamp(min=self.eps)

        pred_n = coordinates / pred_scale.unsqueeze(-1)
        tgt_n = target / tgt_scale.unsqueeze(-1)

        err = (signed_log(pred_n) - signed_log(tgt_n)).abs().mean(dim=-1)

        loss_3d = (confidence * err).mean()
        loss_conf = -torch.log(confidence).mean()

        loss_vis = F.binary_cross_entropy_with_logits(
            visibility, visibility_target
        )

        # displacement loss
        if "xyz_source" in batch:
            displacement = predictions["displacement"]
            displacement_target = target - batch["xyz_source"]

            displacement_n = displacement / pred_scale.unsqueeze(-1)
            displacement_target_n = displacement_target / tgt_scale.unsqueeze(-1)

            loss_disp = F.l1_loss(
                signed_log(displacement_n),
                signed_log(displacement_target_n)
            )
        else:
            loss_disp = coordinates.new_zeros(())

        # total loss
        total = (
            loss_3d
            + self.confidence_weight * loss_conf
            + self.visibility_weight * loss_vis
            + self.displacement_weight * loss_disp
        )

        parts = {
            "total": total.detach(),
            "l3d": loss_3d.detach(),
            "conf": loss_conf.detach(),
            "vis": loss_vis.detach(),
            "disp": loss_disp.detach(),
            "err": err.mean().detach(),
            "conf_mean": confidence.mean().detach()
        }

        return total, parts

if __name__ == "__main__":
    B, Q = 2, 64
    target = torch.randn(B, Q, 3) + torch.tensor([0., 0., 3.])
    batch = {"xyz_target": target, "visibility": (torch.rand(B, Q) > 0.3).float()}
    crit = Loss()

    def make(pred, c = 1.0):
        return {
            "coordinates": pred, 
            "confidence": torch.full((B, Q), c), 
            "visibility": torch.zeros(B, Q)
        }

    _, perfect = crit(make(target.clone()), batch)
    _, noisy = crit(make(target + 0.5 * torch.randn_like(target)), batch)
    _, scaled = crit(make(target * 7.0), batch)
    assert perfect["err"] < 1e-5, perfect["err"]
    assert noisy["err"] > perfect["err"] + 1e-3, "noise should raise the error"
    assert scaled["err"] < 1e-5, "scaling should not raise the error"
    p = make(target.clone() + 0.1)
    p["coordinates"].requires_grad_(True)
    crit(p, batch)[0].backward()
    assert p["coordinates"].grad is not None
    print("loss tests passed:", {k: round(v.item(), 4) for k, v in noisy.items()})
