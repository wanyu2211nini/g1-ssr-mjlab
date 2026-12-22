"""Training-only Gaussian touchdown prediction and sole support."""
import torch
from torch import nn
from mjlab.utils.lab_api.math import yaw_quat, quat_apply_inverse
from ..mdp.foot_rewards import _contact_mask


class Footholds:
    def __init__(self, env, dim, horizon):
        self.horizon = horizon
        self.env = env
        self.robot = env.scene["robot"]
        self.sites = self.robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.ELU(), nn.Linear(256, 128),
                                 nn.ELU(), nn.Linear(128, 6)).to(env.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=3e-4)
        axis = torch.arange(-1, 2, device=env.device).float()
        self.samples = torch.cartesian_prod(axis, axis)
        self.weights = (-self.samples.square().sum(-1)/2).softmax(0)
        self.patch = torch.cartesian_prod(torch.arange(-4, 5, device=env.device),
                                         torch.arange(-2, 3, device=env.device)) * .025
        self.scale = torch.tensor([1.2, .7], device=env.device)
        self.history = []
        self.updates = 0

    def predict(self, x):
        out = self.net(x).view(-1, 2, 3)
        return out[..., :2], .015 + .35 * out[..., 2].sigmoid()

    def contact(self):
        return _contact_mask(self.env.scene["feet_ground_contact"], 5.)

    def begin(self, state, actions):
        data = self.robot.data
        origin = data.root_link_pos_w.clone()
        rotation = yaw_quat(data.root_link_quat_w)
        x = torch.cat((state, actions), -1)
        mu, sigma = self.predict(x)
        centers = mu.unsqueeze(2) + sigma[..., None, None] * self.samples
        grid = (centers.unsqueeze(3) + self.patch) / self.scale
        # MJLab's xy grid is flattened with x varying fastest. Distances grow down.
        scan = self.env.scene["terrain_scan"].data.distances.view(-1, 1, 29, 49)
        height = nn.functional.grid_sample(
            torch.where(scan < 0, -6., -scan), grid.flatten(1, 2),
            mode="nearest", align_corners=True, padding_mode="border"
        ).view(*grid.shape[:-1])
        supported = (height.amax(-1, keepdim=True) - height < .025) & (height > -6)
        supported &= (grid.abs() <= 1).all(-1)
        swing = 1 - (supported.float().mean(-1) * self.weights).sum(-1)
        rays = torch.stack([self.env.scene[f"{s}_sole_rays"].data.distances
                            for s in ("left", "right")], 1)
        stance = 1 - ((rays >= 0) & (rays <= .035)).float().mean(-1)
        contact = self.contact()
        self.before = (x, origin, rotation, ~contact)
        enabled = (self.env.scene.terrain.terrain_levels >= 2) & (self.updates >= 100)
        rho = torch.where(contact, stance, swing * enabled[:, None])
        return torch.exp(-rho.sum(-1).square() / .25)

    def end(self, dones):
        self.history.append((*self.before, self.contact(), dones.bool().reshape(-1),
                             self.robot.data.site_pos_w[:, self.sites]))

    def update(self):
        # Walk back to the first contact, never crossing an episode reset.
        # Keep one rollout of unresolved swings for labels from the next rollout.
        future = torch.zeros_like(self.history[-1][-1])
        valid = torch.zeros_like(self.history[-1][3])
        xs, targets, masks = [], [], []
        for x, origin, rotation, air, contact, done, feet in reversed(self.history):
            future = torch.where(contact[..., None], feet, future)
            valid = (valid | contact) & ~done[:, None]
            relative = quat_apply_inverse(rotation[:, None].expand(-1, 2, -1).contiguous(),
                                          future - origin[:, None])
            xs.append(x)
            targets.append(relative[..., :2])
            masks.append(air & valid)
            with torch.inference_mode():
                air &= ~valid & ~done[:, None]
        self.history = self.history[-self.horizon:]
        x, target, mask = map(torch.cat, (xs, targets, masks))
        ids = mask.any(-1).nonzero().flatten()
        total = 0.
        for idx in ids[torch.randperm(len(ids), device=x.device)].split(2048):
            if not len(idx):
                continue
            mu, sigma = self.predict(x[idx])
            nll = .5 * (target[idx] - mu).square().sum(-1) / sigma.square() + 2 * sigma.log()
            loss = (nll * mask[idx]).sum() / mask[idx].sum()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
            self.optimizer.step()
            self.updates += 1
            total += loss.item() * len(idx)
        return {"touchdown_nll": total / max(1, len(ids)), "swing_labels": mask.sum().item()}
