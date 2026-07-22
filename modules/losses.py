import torch
import torch.nn as nn
import torch.nn.functional as F


class HLGaussLoss(nn.Module):
    def __init__(self, v_min=0.0, v_max=1.0, n_classes=10, sigma_over_width=0.75):
        super(HLGaussLoss, self).__init__()
        self.v_min = v_min
        self.v_max = v_max
        self.n_classes = n_classes

        # Calculate spacing
        self.bin_width = (v_max - v_min) / (n_classes - 1)
        self.sigma = sigma_over_width * self.bin_width

        # Generate support centers
        bin_centers = torch.linspace(v_min, v_max, n_classes)
        self.register_buffer("bin_centers", bin_centers)

        # Compute the edges between bins to integrate over
        # For 10 centers, we get 9 internal edges
        bin_edges = bin_centers[:-1] + self.bin_width / 2.0
        self.register_buffer("bin_edges", bin_edges)

    def _compute_target_distribution(self, target):
        # target shape: (batch_size, 1)
        # self.bin_edges shape: (n_classes - 1,)

        # 1. Compute standard normal scaling: (edges - mu) / sigma
        # Broadcasting turns this into shape: (batch_size, n_classes - 1)
        scaled_edges = (self.bin_edges.unsqueeze(0) - target) / self.sigma

        # 2. Evaluate the Normal CDF at the edges
        cdf_values = 0.5 * (
            1.0
            + torch.erf(
                scaled_edges / torch.sqrt(torch.tensor(2.0, device=target.device))
            )
        )

        # 3. Construct probabilities by subtracting consecutive CDF values
        batch_size = target.size(0)
        probs = torch.zeros(batch_size, self.n_classes, device=target.device)

        # First bin integrates from -infinity to the first edge
        probs[:, 0] = cdf_values[:, 0]

        # Internal bins integrate between consecutive edges
        if self.n_classes > 2:
            probs[:, 1:-1] = cdf_values[:, 1:] - cdf_values[:, :-1]

        # Last bin integrates from the last edge to +infinity
        probs[:, -1] = 1.0 - cdf_values[:, -1]

        return probs

    def forward(self, pred, target, from_logits=True):
        # pred: (batch_size, n_classes)
        # target: (batch_size, 1) or (batch_size,)
        target = target.view(-1, 1)

        # Dynamic value mapping handling clipping if target leaks past bounds
        target = torch.clamp(target, self.v_min, self.v_max)

        # Generate the soft targets using the CDF method
        with torch.no_grad():
            target_dist = self._compute_target_distribution(target)

        if from_logits:
            pred = F.log_softmax(pred, dim=1)

        # Categorical cross-entropy
        loss = -torch.sum(target_dist * pred, dim=1).mean()
        return loss
