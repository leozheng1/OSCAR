"""Stage 2b (Section 2.4): Full-sequence offline RL training for OSCAR.

Trains over consecutive L_seq=20 step recurrent blocks with a 51-atom distributional
critic and Critic-Regularized Regression (CRR) policy extraction.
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


def _warmup_nll_loss(action_probs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log(action_probs.clamp(min=1e-8))
    return -log_probs.gather(1, actions.unsqueeze(1)).squeeze(1).mean()


def train(args):
    cfg = OSCARConfig.from_json(args.config) if args.config else OSCARConfig()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device(args.device)

    episodes = load_episodes_jsonl(args.data)
    seq_len = args.seq_len or cfg.sequence_length
    dataset = FullSequenceDataset(
        episodes=episodes,
        sequence_length=seq_len,
        input_dim=cfg.input_dim,
        stride=args.stride,
        n_step=args.n_step,
        gamma=cfg.discount_gamma,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size or cfg.batch_size, shuffle=True, drop_last=False)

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
    lr_init = args.lr if args.lr is not None else cfg.lr_init
    optimizer = torch.optim.Adam(params, lr=lr_init, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.steps), eta_min=cfg.lr_min
    )

    td_loss_fn = CategoricalTDLoss(gamma=cfg.discount_gamma)
    crr_loss_fn = CRRLoss(
        mode=args.crr_mode, beta=args.crr_beta, max_weight=cfg.crr_max_weight, value_mode=args.v_mode
    )

    tau_soft = args.tau_soft if args.tau_soft is not None else cfg.tau_soft
    print(
        f"Training OSCAR (crr={args.crr_mode}, v_mode={args.v_mode}, backup={args.backup_mode}, "
        f"adv={args.adv_mode}, n_step={args.n_step}, tau={tau_soft}) on {len(episodes)} episodes "
        f"({len(dataset)} blocks, seq_len={seq_len}, steps={args.steps}, warmup={args.critic_warmup}, lr={lr_init})",
        flush=True,
    )

    step = 0
    model.train()
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break

            s_ext, actions, rewards, dones, gammas_n, mc_ret, npos, mask = [b.to(device) for b in batch]
            valid = mask.reshape(-1) > 0.5
            feat_ext, _ = model.temporal_extractor(s_ext, return_all_steps=True)
            feat_seq = feat_ext[:, :seq_len, :]
            features = feat_seq.reshape(-1, feat_seq.size(-1))[valid]
            actions_f = actions.reshape(-1)[valid]
            rewards_f = rewards.reshape(-1)[valid]
            dones_f = dones.reshape(-1)[valid]
            gammas_f = gammas_n.reshape(-1)[valid]
            mc_ret_f = mc_ret.reshape(-1)[valid]

            with torch.no_grad():
                idx_exp = npos.unsqueeze(-1).expand(-1, -1, feat_ext.size(-1))
                nf_on = feat_ext.detach().gather(1, idx_exp).reshape(-1, feat_ext.size(-1))[valid]
                nf_tg_ext, _ = model.target_temporal_extractor(s_ext, return_all_steps=True)
                nf_tg = nf_tg_ext.gather(1, idx_exp).reshape(-1, nf_tg_ext.size(-1))[valid]
                next_q_dist_online = model.critic(nf_on)
                next_q_dist_target = model.target_critic(nf_tg)
                next_pi_probs = model.policy(nf_on) if args.backup_mode == "expected_pi" else None

            q_dist = model.critic(features)
            q_values = (q_dist * model.critic.support.view(1, 1, -1)).sum(dim=-1)
            action_probs = model.policy(features)

            td_loss, td_info = td_loss_fn(
                q_dist, actions_f, rewards_f, next_q_dist_target, dones_f,
                model.critic.support, next_q_dist_online=next_q_dist_online,
                gamma_n=gammas_f, next_policy_probs=next_pi_probs,
            )
            if args.adv_mode == "mc_td":
                mc_loss, _ = td_loss_fn(
                    q_dist, actions_f, mc_ret_f, next_q_dist_target,
                    torch.ones_like(dones_f), model.critic.support,
                    next_q_dist_online=next_q_dist_online,
                    next_policy_probs=next_pi_probs,
                )
                td_loss = 0.5 * td_loss + 0.5 * mc_loss
                td_info["mc_loss"] = float(mc_loss.item())

            if step < args.critic_warmup:
                warmup_loss = _warmup_nll_loss(action_probs, actions_f)
                total_loss = td_loss + 0.5 * warmup_loss
                info = {**td_info, "warmup_loss": float(warmup_loss.item()), "phase": "warmup"}
            else:
                adv_override = None
                if args.adv_mode in ("td_residual", "mc_td"):
                    with torch.no_grad():
                        v_curr = (action_probs.detach() * q_values.detach()).sum(dim=1)
                        next_q_tg = (next_q_dist_target * model.critic.support.view(1, 1, -1)).sum(dim=-1)
                        v_next = (
                            (next_pi_probs * next_q_tg).sum(dim=1)
                            if next_pi_probs is not None
                            else next_q_tg.mean(dim=1)
                        )
                        td_adv = rewards_f + (1.0 - dones_f) * gammas_f * v_next - v_curr
                        adv_override = 0.5 * (mc_ret_f - v_curr) + 0.5 * td_adv if args.adv_mode == "mc_td" else td_adv
                pi_loss, pi_info = crr_loss_fn(
                    q_values.detach(), action_probs, actions_f, advantage_override=adv_override
                )
                total_loss = td_loss + pi_loss
                info = {**td_info, **pi_info, "total_loss": float(total_loss.item())}

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            model.soft_update_target(tau=tau_soft)

            step += 1
            if step == 1 or step % max(1, args.log_every) == 0 or step == args.steps:
                print(f"[step {step}/{args.steps}] lr={scheduler.get_last_lr()[0]:.2e} {info}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg.to_dict()}, args.output)
    n_params, fp32_mib = model.count_deployed_policy_params()
    print(f"Saved checkpoint to {args.output} (deployed policy: {n_params:,} params, {fp32_mib:.3f} MiB FP32)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "oscar_default.json")
    parser.add_argument("--crr-mode", choices=["binary", "exp", "sigmoid"], default="sigmoid")
    parser.add_argument("--v-mode", choices=["policy", "mean"], default="policy")
    parser.add_argument("--crr-beta", type=float, default=1.5)
    parser.add_argument("--adv-mode", choices=["q_minus_v", "td_residual", "mc_td"], default="td_residual")
    parser.add_argument("--backup-mode", choices=["double_dqn", "expected_pi"], default="expected_pi")
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument("--tau-soft", type=float, default=0.03)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--critic-warmup", type=int, default=400)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--log-every", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "logs" / "trained_oscar.pt")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
