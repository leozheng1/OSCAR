"""Distributional Double DQN TD loss (Eqs. 10-12) and CRR policy loss (Eqs. 13-14)."""

from typing import Dict, Optional, Tuple
import torch


class CategoricalTDLoss:
    """Distributional Double DQN Bellman projection loss (Eqs. 10-12).

    Uses online critic to select greedy next action a* and target critic to evaluate
    the corresponding return distribution p_target(s', a*), then projects
    T z_j = clip(r + gamma * z_j, v_min, v_max) onto the N=51 discrete atoms.
    """

    def __init__(self, gamma: float = 0.99):
        self.gamma = float(gamma)

    def __call__(
        self,
        q_dist: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_q_dist_target: torch.Tensor,
        dones: torch.Tensor,
        support: torch.Tensor,
        next_q_dist_online: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        batch_size, _, num_atoms = q_dist.shape
        actions_idx = actions.view(-1, 1, 1).expand(-1, 1, num_atoms)
        q_dist_a = q_dist.gather(1, actions_idx).squeeze(1)

        with torch.no_grad():
            # Double DQN: online network selects a*, target network evaluates p(s', a*)
            selector_dist = next_q_dist_online if next_q_dist_online is not None else next_q_dist_target
            selector_q = (selector_dist * support.view(1, 1, -1)).sum(dim=-1)
            next_actions = selector_q.argmax(dim=-1)

            next_idx = next_actions.view(-1, 1, 1).expand(-1, 1, num_atoms)
            next_p_a = next_q_dist_target.gather(1, next_idx).squeeze(1)
            mean_next_q = float(selector_q.max(dim=-1).values.mean().item())

            # Eq. (10): Clipped distributional Bellman projection
            v_min, v_max = support[0], support[-1]
            delta_z = (v_max - v_min) / (num_atoms - 1)
            tz = rewards.unsqueeze(1) + (1.0 - dones.unsqueeze(1)) * self.gamma * support.unsqueeze(0)
            tz = tz.clamp(v_min, v_max)

            # Eq. (11): Linear projection onto nearest discrete support atoms
            b = (tz - v_min) / delta_z
            lower = b.floor().long()
            upper = b.ceil().long()

            eq_mask = upper == lower
            lower_w = torch.where(eq_mask, torch.ones_like(b), upper.float() - b)
            upper_w = torch.where(eq_mask, torch.zeros_like(b), b - lower.float())

            m = torch.zeros_like(next_p_a)
            offset = (
                torch.arange(batch_size, device=q_dist.device, dtype=torch.long) * num_atoms
            ).unsqueeze(1).expand(batch_size, num_atoms)

            m.view(-1).index_add_(0, (lower + offset).view(-1), (next_p_a * lower_w).view(-1))
            m.view(-1).index_add_(0, (upper + offset).view(-1), (next_p_a * upper_w).view(-1))

        # Eq. (12): Cross-entropy between target projection m and predicted distribution
        td_loss = -(m * torch.log(q_dist_a.clamp(min=1e-8))).sum(dim=-1).mean()
        info = {
            "td_loss": float(td_loss.item()),
            "mean_next_q": mean_next_q,
            "critic_ent": float(
                (-(q_dist_a.detach() * torch.log(q_dist_a.detach().clamp(min=1e-8))).sum(dim=-1)).mean().item()
            ),
        }
        return td_loss, info


class CRRLoss:
    """Critic-Regularized Regression loss (Eqs. 13-14 & 17-19).

    Computes V(s) = (1/|A|) sum_a Q(s, a), A(s, a) = Q(s, a) - V(s) (Eq. 13),
    and advantage-weighted negative log-likelihood (Eq. 14).

    Supported advantage weighting functions:
      - 'binary'  (Eq. 17, default): w_bin(s, a) = I[A(s, a) > 0]
      - 'exp'     (Eq. 18):          w_exp(s, a) = min(exp(A(s, a) / beta), w_max)
      - 'sigmoid' (Eq. 19):          w_sig(s, a) = sigmoid(A(s, a) / beta)
    """

    def __init__(
        self,
        mode: str = "binary",
        beta: float = 1.0,
        max_weight: float = 20.0,
    ):
        if mode not in ("binary", "exp", "sigmoid"):
            raise ValueError(f"Unsupported CRR mode: {mode!r}")
        self.mode = mode
        self.beta = float(beta)
        self.max_weight = float(max_weight)

    def compute_weights(self, q_values: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        v_s = q_values.mean(dim=1)  # Eq. (13): V(s) = (1/|A|) sum_a Q(s, a)
        advantage = q_sa - v_s

        if self.mode == "binary":
            weights = (advantage > 0.0).float()
        elif self.mode == "exp":
            weights = torch.clamp(torch.exp(advantage / self.beta), max=self.max_weight)
        else:  # sigmoid
            weights = torch.sigmoid(advantage / self.beta)
        return weights.detach()

    def __call__(
        self,
        q_values: torch.Tensor,
        action_probs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        weights = self.compute_weights(q_values, actions)
        log_probs = torch.log(action_probs.clamp(min=1e-8))
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = -(weights * action_log_probs).mean()  # Eq. (14)
        return loss, {
            "policy_loss": float(loss.item()),
            "mean_weight": float(weights.mean().item()),
            "positive_frac": float((weights > 0.0).float().mean().item()),
        }
