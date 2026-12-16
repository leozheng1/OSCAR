"""Deployed OSCAR streaming controller for the MMGC2022 multi-video simulator.

Executes ONLY the shared temporal backbone and CRR policy head pi_phi(a|s_t)
during online inference (discarding the offline distributional critic branch
as described in Fig. 5 and Section 3.5).
"""

from pathlib import Path
from typing import Optional, Tuple
import torch

from .models import DeployedOSCARPolicy, OSCARNetwork
from .state_action import (
    NUM_BITRATES,
    PAUSE_ACTION_ID,
    PAUSE_DURATION_MS,
    PLAYER_NUM,
    StateTracker,
    decode_action,
)


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "oscar" / "oscar_best.pt"


class OSCARAgent:
    """MMGC2022-compatible OSCAR controller (Initialize + run)."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        device: str = "cpu",
        deterministic: bool = True,
        pause_duration_ms: float = PAUSE_DURATION_MS,
    ):
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT
        self.device = torch.device(device)
        self.deterministic = bool(deterministic)
        self.pause_duration_ms = float(pause_duration_ms)

        full_net = OSCARNetwork.from_checkpoint(str(ckpt), device=device, strict=True)
        self.param_count, self.fp32_mib = full_net.count_deployed_policy_params()
        # Strip offline critic & target networks for lightweight deployment
        self.policy_net: DeployedOSCARPolicy = full_net.export_deployed_policy().to(self.device)
        self.tracker = StateTracker()
        self.Initialize()

    def Initialize(self) -> None:
        """Reset per-session state tracker and LSTM hidden state."""
        self.hidden = self.policy_net.temporal_extractor.init_hidden(1, self.device)
        self.tracker.reset()
        self.last_sleep_ms = 0.0

    reset = Initialize

    def run(
        self,
        delay: float,
        rebuf: float,
        video_size: float,
        end_of_video: bool,
        play_video_id: int,
        Players,
        first_step: bool = False,
    ) -> Tuple[int, int, float]:
        """Select (download_video_id, bitrate_level, sleep_time_ms) for the next step."""
        if first_step:
            self.Initialize()

        state_np = self.tracker.update_and_extract(
            delay_ms=delay,
            rebuf_ms=rebuf,
            video_size_bytes=video_size,
            was_pause=(self.last_sleep_ms > 0.0),
            players=Players,
        )
        state_t = torch.from_numpy(state_np).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_probs, self.hidden = self.policy_net(state_t, hidden=self.hidden)
            probs = action_probs[0].clone()

            # Physical action validity mask:
            # 1) Cannot download from a video slot that does not exist or has no remaining chunks.
            for idx in range(PLAYER_NUM):
                if idx >= len(Players) or Players[idx].get_remain_video_num() == 0:
                    probs[idx * NUM_BITRATES : (idx + 1) * NUM_BITRATES] = 0.0
            # 2) Liveness invariant: cannot PAUSE while actively stalled at 0 ms buffer with chunks remaining.
            if (
                len(Players) > 0
                and Players[0].get_buffer_size() <= 0.0
                and Players[0].get_remain_video_num() > 0
            ):
                probs[PAUSE_ACTION_ID] = 0.0

            if float(probs.sum().item()) > 0.0:
                if self.deterministic:
                    action_id = int(probs.argmax(dim=-1).item())
                else:
                    probs = probs / probs.sum()
                    action_id = int(torch.distributions.Categorical(probs=probs).sample().item())
            else:
                action_id = PAUSE_ACTION_ID

        decoded = decode_action(action_id, pause_ms=self.pause_duration_ms)

        if decoded.is_pause:
            self.last_sleep_ms = decoded.sleep_time_ms
            return int(play_video_id), 0, float(decoded.sleep_time_ms)

        self.last_sleep_ms = 0.0
        return int(play_video_id + decoded.video_offset), int(decoded.bitrate_level), 0.0
