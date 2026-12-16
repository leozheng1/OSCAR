"""Stage 2b (Section 2.4 & Table 1): Full-sequence offline RL training for OSCAR.

Trains an LSTM-integrated 51-atom distributional Double DQN critic (Eqs. 10-12)
jointly with Critic-Regularized Regression (CRR) policy extraction (Eqs. 13-15)
over consecutive L_seq=20 decision-step blocks.
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from oscar.config import OSCARConfig
from oscar.dataset import FullSequenceDataset, load_episodes_jsonl
from oscar.losses import CRRLoss, CategoricalTDLoss
from oscar.models import OSCARNetwork


def train(args):
    cfg = OSCARConfig.from_json(args.config) if args.config else OSCARConfig()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device(args.device)

    episodes = load_episodes_jsonl(args.data)
    seq_len = args.seq_len if args.seq_len is not None else cfg.sequence_length
    batch_size = args.batch_size if args.batch_size is not None else cfg.batch_size
    total_steps = args.steps if args.steps is not None else cfg.total_gradient_updates
    lr_init = args.lr if args.lr is not None else cfg.lr_init
    tau_soft = args.tau_soft if args.tau_soft is not None else cfg.tau_soft
    crr_mode = args.crr_mode if args.crr_mode is not None else cfg.crr_weighting
    crr_beta = args.crr_beta if args.crr_beta is not None else cfg.crr_beta

    dataset = FullSequenceDataset(
        episodes=episodes,
        sequence_length=seq_len,
        input_dim=cfg.input_dim,
        stride=args.stride,
        n_step=1,
        gamma=cfg.discount_gamma,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model = OSCARNetwork(
        input_dim=cfg.input_dim,
        num_actions=cfg.num_actions,
        encoder_dim=cfg.encoder_dim,
        lstm_hidden=cfg.lstm_hidden,
        num_lstm_layers=cfg.num_lstm_layers,
        backbone_dim=cfg.backbone_dim,
        critic_hidden=cfg.critic_hidden,
        policy_hidden=cfg.policy_hidden,
        num_atoms=cfg.num_atoms,
        v_min=cfg.v_min,
        v_max=cfg.v_max,
    ).to(device)

    params = (
        list(model.temporal_extractor.parameters())
        + list(model.critic.parameters())
        + list(model.policy.parameters())
    )
    optimizer = torch.optim.Adam(params, lr=lr_init)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=cfg.lr_min
    )

    td_loss_fn = CategoricalTDLoss(gamma=cfg.discount_gamma)
    crr_loss_fn = CRRLoss(mode=crr_mode, beta=crr_beta, max_weight=cfg.crr_max_weight)

    print(
        f"Training OSCAR on {len(episodes)} episodes ({len(dataset)} blocks, "
        f"L_seq={seq_len}, batch_size={batch_size}, steps={total_steps}, "
        f"lr={lr_init}->{cfg.lr_min}, tau_soft={tau_soft}, crr={crr_mode}, gamma={cfg.discount_gamma})",
        flush=True,
    )

    step = 0
    model.train()
    while step < total_steps:
        for batch in loader:
            if step >= total_steps:
                break

            s_ext, actions, rewards, dones, _gammas_n, _mc_ret, npos, mask = [b.to(device) for b in batch]
            valid = mask.reshape(-1) > 0.5

            # Zero-initialized LSTM hidden states per sequence block (Table 1)
            feat_ext, _ = model.temporal_extractor(s_ext, return_all_steps=True)
            feat_seq = feat_ext[:, :seq_len, :]
            features = feat_seq.reshape(-1, feat_seq.size(-1))[valid]
            actions_f = actions.reshape(-1)[valid]
            rewards_f = rewards.reshape(-1)[valid]
            dones_f = dones.reshape(-1)[valid]

            with torch.no_grad():
                idx_exp = npos.unsqueeze(-1).expand(-1, -1, feat_ext.size(-1))
                nf_on = feat_ext.detach().gather(1, idx_exp).reshape(-1, feat_ext.size(-1))[valid]
                nf_tg_ext, _ = model.target_temporal_extractor(s_ext, return_all_steps=True)
                nf_tg = nf_tg_ext.gather(1, idx_exp).reshape(-1, nf_tg_ext.size(-1))[valid]
                next_q_dist_online = model.critic(nf_on)
                next_q_dist_target = model.target_critic(nf_tg)

            q_dist = model.critic(features)
            q_values = (q_dist * model.critic.support.view(1, 1, -1)).sum(dim=-1)
            action_probs = model.policy(features)

            # Eqs. (10)-(12): 1-step distributional Double DQN loss
            td_loss, td_info = td_loss_fn(
                q_dist,
                actions_f,
                rewards_f,
                next_q_dist_target,
                dones_f,
                model.critic.support,
                next_q_dist_online=next_q_dist_online,
            )
            # Eqs. (13)-(14): Critic-Regularized Regression (CRR) policy loss
            pi_loss, pi_info = crr_loss_fn(q_values.detach(), action_probs, actions_f)

            # Eq. (15): Joint training objective L_total = L_TD + L_pi
            total_loss = td_loss + pi_loss
            info = {**td_info, **pi_info, "total_loss": float(total_loss.item())}

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            model.soft_update_target(tau=tau_soft)

            step += 1
            if step == 1 or step % max(1, args.log_every) == 0 or step == total_steps:
                print(f"[step {step}/{total_steps}] lr={scheduler.get_last_lr()[0]:.2e} {info}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg.to_dict()}, args.output)
    n_params, fp32_mib = model.count_deployed_policy_params()
    print(f"Saved checkpoint to {args.output} (deployed policy: {n_params:,} params, {fp32_mib:.3f} MiB FP32)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "oscar_default.json")
    parser.add_argument("--crr-mode", choices=["binary", "exp", "sigmoid"], default=None)
    parser.add_argument("--crr-beta", type=float, default=None)
    parser.add_argument("--tau-soft", type=float, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "logs" / "trained_oscar.pt")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
