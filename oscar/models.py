"""OSCAR neural network architecture (2-layer LSTM backbone + Distributional Critic + CRR Policy Head)."""

import copy
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNormResidualMLP(nn.Module):
    """Projection layer + N residual blocks with LayerNorm and LeakyReLU."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, num_blocks: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
        )
        for _ in range(num_blocks):
            block = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.LeakyReLU(0.2),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.blocks.append(block)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        for block in self.blocks:
            x = self.activation(block(x) + x)
        return x


class TemporalFeatureExtractor(nn.Module):
    """2-layer LSTM temporal feature extractor."""

    def __init__(
        self,
        input_dim: int = 52,
        encoder_dim: int = 128,
        lstm_hidden: int = 128,
        num_lstm_layers: int = 2,
        backbone_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.lstm_hidden = lstm_hidden
        self.num_layers = num_lstm_layers

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, encoder_dim),
            nn.LayerNorm(encoder_dim),
            nn.LeakyReLU(0.2),
        )
        self.lstm = nn.LSTM(
            encoder_dim,
            lstm_hidden,
            num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.decoder = LayerNormResidualMLP(lstm_hidden, hidden_dim=backbone_dim, num_blocks=1)

    def forward(self, x: torch.Tensor, hidden=None, return_all_steps: bool = False):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        bsz, seq_len, _ = x.shape
        encoded = self.encoder(x.reshape(-1, x.size(-1))).reshape(bsz, seq_len, -1)
        lstm_out, hidden = self.lstm(encoded) if hidden is None else self.lstm(encoded, hidden)
        if return_all_steps:
            feats = self.decoder(lstm_out.reshape(bsz * seq_len, -1)).reshape(bsz, seq_len, -1)
            return feats, hidden
        features = self.decoder(lstm_out[:, -1, :])
        return features, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        h0 = torch.zeros(self.num_layers, batch_size, self.lstm_hidden, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.lstm_hidden, device=device)
        return (h0, c0)


class DistributionalCritic(nn.Module):
    """Categorical Distributional Critic (51 atoms over [-100, 100])."""

    def __init__(
        self,
        state_dim: int = 256,
        num_actions: int = 16,
        num_atoms: int = 51,
        v_min: float = -100.0,
        v_max: float = 100.0,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_atoms = num_atoms
        self.num_actions = num_actions
        self.v_min = v_min
        self.v_max = v_max
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms))
        self.delta_z = (v_max - v_min) / (num_atoms - 1)

        self.feature_net = LayerNormResidualMLP(state_dim, hidden_dim=hidden_dim, num_blocks=2)
        self.output_layer = nn.Linear(hidden_dim, num_actions * num_atoms)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.feature_net(state)
        logits = self.output_layer(features).view(-1, self.num_actions, self.num_atoms)
        return F.softmax(logits, dim=-1)

    def get_q_values(self, state: torch.Tensor) -> torch.Tensor:
        probs = self.forward(state)
        return (probs * self.support.view(1, 1, -1)).sum(dim=-1)


class PolicyNetwork(nn.Module):
    """CRR Policy Head pi_phi(a|s_t) retained for lightweight deployment."""

    def __init__(self, state_dim: int = 256, num_actions: int = 16, hidden_dim: int = 256):
        super().__init__()
        self.num_actions = num_actions
        self.feature_net = LayerNormResidualMLP(state_dim, hidden_dim=hidden_dim, num_blocks=2)
        self.output_layer = nn.Linear(hidden_dim, num_actions)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        logits = self.output_layer(self.feature_net(state))
        return F.softmax(logits, dim=-1)

    def get_logits(self, state: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.feature_net(state))

    def get_log_prob(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(self.get_logits(state), dim=-1)
        return log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)


class DeployedOSCARPolicy(nn.Module):
    """Pruned deployment OSCAR policy (shared temporal backbone + CRR policy head)."""

    def __init__(self, temporal_extractor: nn.Module, policy: PolicyNetwork):
        super().__init__()
        self.temporal_extractor = temporal_extractor
        self.policy = policy

    def forward(self, state: torch.Tensor, hidden=None):
        features, hidden = self.temporal_extractor(state, hidden)
        action_probs = self.policy(features)
        return action_probs, hidden

    @torch.no_grad()
    def select_action(self, state: torch.Tensor, hidden=None, deterministic: bool = True):
        action_probs, hidden = self.forward(state, hidden)
        if deterministic:
            action = int(action_probs.argmax(dim=-1).item())
        else:
            action = int(torch.distributions.Categorical(probs=action_probs).sample().item())
        return action, hidden


class OSCARNetwork(nn.Module):
    """Complete dual-branch OSCAR network (shared temporal backbone + Critic + Policy + Targets)."""

    def __init__(
        self,
        input_dim: int = 52,
        num_actions: int = 16,
        encoder_dim: int = 128,
        lstm_hidden: int = 128,
        num_lstm_layers: int = 2,
        backbone_dim: int = 256,
        critic_hidden: int = 256,
        policy_hidden: int = 256,
        num_atoms: int = 51,
        v_min: float = -100.0,
        v_max: float = 100.0,
    ):
        super().__init__()
        self.num_actions = num_actions

        self.temporal_extractor = TemporalFeatureExtractor(
            input_dim=input_dim,
            encoder_dim=encoder_dim,
            lstm_hidden=lstm_hidden,
            num_lstm_layers=num_lstm_layers,
            backbone_dim=backbone_dim,
        )
        self.critic = DistributionalCritic(
            state_dim=backbone_dim,
            num_actions=num_actions,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=critic_hidden,
        )
        self.policy = PolicyNetwork(
            state_dim=backbone_dim,
            num_actions=num_actions,
            hidden_dim=policy_hidden,
        )

        # Frozen target networks for stable Bellman backups
        self.target_temporal_extractor = copy.deepcopy(self.temporal_extractor)
        self.target_critic = copy.deepcopy(self.critic)
        self.target_policy = copy.deepcopy(self.policy)
        for net in (self.target_temporal_extractor, self.target_critic, self.target_policy):
            for p in net.parameters():
                p.requires_grad = False

    def forward(self, state: torch.Tensor, hidden=None):
        features, hidden = self.temporal_extractor(state, hidden)
        q_dist = self.critic(features)
        action_probs = self.policy(features)
        return q_dist, action_probs, hidden

    @torch.no_grad()
    def select_action(
        self,
        state: torch.Tensor,
        hidden=None,
        deterministic: bool = True,
        use_critic_argmax: bool = False,
    ) -> Tuple[int, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Select action using the CRR policy head pi_phi(a|s_t)."""
        features, hidden = self.temporal_extractor(state, hidden)
        if use_critic_argmax:
            q_values = self.critic.get_q_values(features)
            return int(q_values.argmax(dim=-1).item()), hidden
        action_probs = self.policy(features)
        if deterministic:
            action = int(action_probs.argmax(dim=-1).item())
        else:
            action = int(torch.distributions.Categorical(probs=action_probs).sample().item())
        return action, hidden

    def export_deployed_policy(self) -> DeployedOSCARPolicy:
        """Return pruned deployment model containing only shared backbone + policy head."""
        return DeployedOSCARPolicy(
            copy.deepcopy(self.temporal_extractor),
            copy.deepcopy(self.policy),
        ).eval()

    def count_deployed_policy_params(self) -> Tuple[int, float]:
        """Return (parameter_count, fp32_mib) of the deployed policy (backbone + policy head)."""
        n_params = sum(p.numel() for p in self.temporal_extractor.parameters()) + sum(
            p.numel() for p in self.policy.parameters()
        )
        fp32_mib = n_params * 4.0 / (1024.0 * 1024.0)
        return n_params, fp32_mib

    def soft_update_target(self, tau: float = 0.005) -> None:
        for tgt, src in (
            (self.target_temporal_extractor, self.temporal_extractor),
            (self.target_critic, self.critic),
            (self.target_policy, self.policy),
        ):
            for tp, sp in zip(tgt.parameters(), src.parameters()):
                tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str = "cpu", strict: bool = True) -> "OSCARNetwork":
        """Infer exact architecture dimensions from checkpoint and load weights cleanly."""
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        state = checkpoint.get("model_state_dict", checkpoint)
        support = state["critic.support"]
        model = cls(
            input_dim=int(state["temporal_extractor.encoder.0.weight"].shape[1]),
            num_actions=int(state["policy.output_layer.weight"].shape[0]),
            encoder_dim=int(state["temporal_extractor.encoder.3.weight"].shape[0]),
            lstm_hidden=int(state["temporal_extractor.lstm.weight_ih_l0"].shape[0] // 4),
            num_lstm_layers=sum(
                k.startswith("temporal_extractor.lstm.weight_ih_l") for k in state.keys()
            ),
            backbone_dim=int(state["temporal_extractor.decoder.input_layer.0.weight"].shape[0]),
            critic_hidden=int(state["critic.feature_net.input_layer.0.weight"].shape[0]),
            policy_hidden=int(state["policy.feature_net.input_layer.0.weight"].shape[0]),
            num_atoms=int(support.numel()),
            v_min=float(support[0]),
            v_max=float(support[-1]),
        )
        model.load_state_dict(state, strict=strict)
        return model.to(device)
