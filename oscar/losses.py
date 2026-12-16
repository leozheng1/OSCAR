"""Distributional Double DQN TD loss (Eqs. 10-12) and CRR losses (Eqs. 13-15, 17-19)."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F


class CategoricalTDLoss:
    """Distributional Double DQN Bellman projection loss (Eqs. 10-12).

    Supports:
    - True Double DQN action selection: online critic selects a*, target critic evaluates p(s', a*).
    - Optional empirical support mask (Table 4: 'OSCAR w/ support-constrained critic'),
      restricting a* to actions whose empirical dataset frequency >= threshold (e.g., 0.05).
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
        action_support_mask: Optional[torch.Tensor] = None,
        gamma_n: Optional[torch.Tensor] = None,
        next_policy_probs: Optional[torch.Tensor] = None,
        cql_alpha: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        batch_size, _, num_atoms = q_dist.shape
        actions_idx = actions.view(-1, 1, 1).expand(-1, 1, num_atoms)
        q_dist_a = q_dist.gather(1, actions_idx).squeeze(1)

        with torch.no_grad():
            if next_policy_probs is not None:
                # Expected-policy distributional backup (standard CRR: E_{a'~pi}[p_target(s', a')])
                # Eliminates OOD max-Q overestimation on rare unsupported actions
                next_p_a = (next_policy_probs.unsqueeze(-1) * next_q_dist_target).sum(dim=1)
                mean_next_q = float((next_p_a * support.view(1, -1)).sum(dim=-1).mean().item())
            else:
                # Double DQN: choose a* with online network if provided, else target network
                selector_dist = next_q_dist_online if next_q_dist_online is not None else next_q_dist_target
                selector_q = (selector_dist * support.view(1, 1, -1)).sum(dim=-1)
                if action_support_mask is not None:
                    mask = action_support_mask.to(selector_q.device).bool().view(1, -1)
                    selector_q = selector_q.masked_fill(~mask, -1e9)
                next_actions = selector_q.argmax(dim=-1)

                next_idx = next_actions.view(-1, 1, 1).expand(-1, 1, num_atoms)
                next_p_a = next_q_dist_target.gather(1, next_idx).squeeze(1)
                mean_next_q = float(selector_q.max(dim=-1).values.mean().item())

            # Eq. (10): Clipped (n-step) distributional Bellman projection
            v_min, v_max = support[0], support[-1]
            delta_z = (v_max - v_min) / (num_atoms - 1)
            disc = gamma_n.unsqueeze(1) if gamma_n is not None else self.gamma
            tz = rewards.unsqueeze(1) + (1.0 - dones.unsqueeze(1)) * disc * support.unsqueeze(0)
            tz = tz.clamp(v_min, v_max)

            # Eq. (11): Linear projection onto nearest discrete support atoms
            b = (tz - v_min) / delta_z
            lower = b.floor().long()
            upper = b.ceil().long()

            # Handle exact integer boundary case lower == upper cleanly
            eq_mask = (upper == lower)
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
        loss = td_loss
        info = {
            "td_loss": float(td_loss.item()),
            "mean_next_q": mean_next_q,
            "critic_ent": float((-(q_dist_a.detach() * torch.log(q_dist_a.detach().clamp(min=1e-8))).sum(dim=-1)).mean().item()),
        }
        if cql_alpha > 0.0:
            q_vals = (q_dist * support.view(1, 1, -1)).sum(dim=-1)
            q_data = q_vals.gather(1, actions.unsqueeze(1)).squeeze(1)
            cql_reg = (torch.logsumexp(q_vals, dim=-1) - q_data).mean()
            loss = td_loss + float(cql_alpha) * cql_reg
            info["cql_reg"] = float(cql_reg.item())
        return loss, info


class CRRLoss:
    """Critic-Regularized Regression loss (Eqs. 13-14 & 17-19, Table 7).

    Supports all three advantage weighting functions evaluated in Section 3.6.4:
      - 'binary'  (Eq. 17): w_bin(s,a) = I[A(s,a) > 0]  (OSCAR default)
      - 'exp'     (Eq. 18): w_exp(s,a) = min(exp(A(s,a)/beta), w_max)
      - 'sigmoid' (Eq. 19): w_sig(s,a) = sigmoid(A(s,a)/beta)

    Value baseline V(s) modes:
      - 'policy': V(s) = sum_a pi(a|s) Q(s, a) (CRR expectation under current policy; prevents OOD drift)
      - 'mean':   V(s) = (1/|A|) sum_a Q(s, a) (uniform action average, Eq. 13 approximation)
    """

    def __init__(
        self,
        mode: str = "binary",
        beta: float = 1.0,
        max_weight: float = 20.0,
        value_mode: str = "policy",
    ):
        if mode not in ("binary", "exp", "sigmoid"):
            raise ValueError(f"Unsupported CRR mode: {mode!r}")
        if value_mode not in ("policy", "mean"):
            raise ValueError(f"Unsupported value_mode: {value_mode!r}")
        self.mode = mode
        self.beta = float(beta)
        self.max_weight = float(max_weight)
        self.value_mode = value_mode

    def compute_weights(
        self,
        q_values: torch.Tensor,
        actions: torch.Tensor,
        action_probs: Optional[torch.Tensor] = None,
        advantage_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if advantage_override is not None:
            advantage = advantage_override
        else:
            q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            if self.value_mode == "policy" and action_probs is not None:
                v_s = (action_probs.detach() * q_values).sum(dim=1)
            else:
                v_s = q_values.mean(dim=1)  # Eq. (13)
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
        advantage_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        weights = self.compute_weights(
            q_values, actions, action_probs=action_probs, advantage_override=advantage_override
        )
        log_probs = torch.log(action_probs.clamp(min=1e-8))
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = -(weights * action_log_probs).mean()  # Eq. (14)
        return loss, {
            "policy_loss": float(loss.item()),
            "mean_weight": float(weights.mean().item()),
            "positive_frac": float((weights > 0.0).float().mean().item()),
        }
