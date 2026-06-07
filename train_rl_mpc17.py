"""
train_rl_mpc14.py
=================
آموزش SAC روی MotorcycleEnvMPC (mpc14).

تفاوت با v13:
  - import از motorcycle_env_mpc15 (دینامیک جدا شده)
  - نام‌های فایل/path آپدیت شد (v15)
  - بقیه کاملاً مثل v13
"""

import os
import csv
import argparse
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv

from motorcycle_env_mpc17 import MotorcycleEnvMPC


# ═══════════════════════════════════════════════════════════════════════════
# Shared Episode Stats Buffer
# ═══════════════════════════════════════════════════════════════════════════

class EpisodeStatsBuffer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.ep_count    = 0
        self.trunc_count = 0
        self.term_count  = 0
        self.reward_components: dict = {}
        self.rc_count    = 0
        # ── diagnostics ──────────────────────────────────────────────────
        self.u_norm_sum         = 0.0
        self.state_norm_sum     = 0.0
        self.u_sat_count        = 0
        self.solve_time_sum     = 0.0
        self.reward_raw_sum     = 0.0
        self.reward_clipped_sum = 0.0
        self.diag_count         = 0

    def record_episode(self, info: dict):
        self.ep_count += 1
        if info.get("TimeLimit.truncated", False):
            self.trunc_count += 1
        else:
            self.term_count += 1

    def record_reward_components(self, rc: dict):
        self.rc_count += 1
        for k, v in rc.items():
            self.reward_components[k] = self.reward_components.get(k, 0.0) + float(v)

    def record_diagnostics(self, info: dict):
        if "u_norm" not in info:
            return
        self.diag_count     += 1
        self.u_norm_sum     += info["u_norm"]
        self.state_norm_sum += info["state_norm"]
        self.u_sat_count    += int(info.get("u_sat", False))
        # solve time
        self.solve_time_sum += info.get("solve_time_ms", 0.0)
        # reward scale: raw vs clipped — clip얼마나 active한지
        self.reward_raw_sum     += info.get("reward_raw",     0.0)
        self.reward_clipped_sum += info.get("reward_clipped", 0.0)

    @property
    def trunc_rate(self) -> float:
        return self.trunc_count / self.ep_count if self.ep_count > 0 else 0.0

    def mean_components(self) -> dict:
        if self.rc_count == 0:
            return {}
        return {k: v / self.rc_count for k, v in self.reward_components.items()}

    def mean_diagnostics(self) -> dict:
        if self.diag_count == 0:
            return {}
        raw     = self.reward_raw_sum     / self.diag_count
        clipped = self.reward_clipped_sum / self.diag_count
        return {
            "u_norm_mean":       self.u_norm_sum     / self.diag_count,
            "state_norm_mean":   self.state_norm_sum / self.diag_count,
            "u_sat_rate":        self.u_sat_count    / self.diag_count,
            "solve_time_ms_mean": self.solve_time_sum / self.diag_count,
            "reward_raw_mean":    raw,
            "reward_clipped_mean": clipped,
            # clip_ratio: 1.0 = هیچ clip نشد، <1 = scale فشرده شد
            "reward_clip_ratio":  clipped / raw if abs(raw) > 1e-6 else 1.0,
        }


# ═══════════════════════════════════════════════════════════════════════════
# Callbacks
# ═══════════════════════════════════════════════════════════════════════════

class ThroughputCallback(BaseCallback):
    def __init__(self, log_freq=5000, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self._t0 = None
        self._n0 = 0
        import time
        self._time = time

    def _on_training_start(self):
        self._t0 = self._time.perf_counter()
        self._n0 = self.num_timesteps

    def _on_step(self):
        if self.num_timesteps % self.log_freq == 0:
            dt    = self._time.perf_counter() - self._t0
            steps = self.num_timesteps - self._n0
            if dt > 0:
                print(f"  [throughput] {steps/dt:.0f} steps/sec  "
                      f"({self.num_timesteps:,} total)")
            self._t0 = self._time.perf_counter()
            self._n0 = self.num_timesteps
        return True


class StatsCollectorCallback(BaseCallback):
    def __init__(self, shared_stats: EpisodeStatsBuffer, verbose=0):
        super().__init__(verbose)
        self.stats = shared_stats

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.stats.record_episode(info)
            rc = info.get("reward_components")
            if rc is not None:
                self.stats.record_reward_components(rc)
            self.stats.record_diagnostics(info)
        return True


class AdaptiveExplorationCallback(BaseCallback):
    def __init__(
        self,
        shared_stats: EpisodeStatsBuffer,
        check_freq: int = 10_000,
        target_entropy_explore: float = -2.5,
        target_entropy_exploit: float = -4.0,
        verbose=1,
    ):
        super().__init__(verbose)
        self.stats                  = shared_stats
        self.check_freq             = check_freq
        self.target_entropy_explore = target_entropy_explore
        self.target_entropy_exploit = target_entropy_exploit
        self._last_check = 0

    def _on_training_start(self):
        if hasattr(self.model, "target_entropy"):
            self.model.target_entropy = self.target_entropy_explore
            if self.verbose:
                print(f"  [adaptive_explore] init target_entropy={self.target_entropy_explore:.1f}")

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_check) < self.check_freq:
            return True
        self._last_check = self.num_timesteps

        if self.stats.ep_count == 0:
            return True

        trunc_rate = self.stats.trunc_rate
        t          = np.clip(trunc_rate, 0.0, 1.0)
        new_target = (1 - t) * self.target_entropy_explore + t * self.target_entropy_exploit

        if hasattr(self.model, "target_entropy"):
            self.model.target_entropy = float(new_target)

        if self.verbose:
            print(
                f"  [adaptive_explore] step={self.num_timesteps:,}  "
                f"trunc_rate={trunc_rate:.2%}  "
                f"-> target_entropy={new_target:.2f}  "
                f"(cur ent_coef={float(self.model.log_ent_coef.exp()):.4f})"
            )
        return True


class RewardDiagnosticsCallback(BaseCallback):
    def __init__(self, shared_stats: EpisodeStatsBuffer, log_freq: int = 10_000, verbose=0):
        super().__init__(verbose)
        self.stats    = shared_stats
        self.log_freq = log_freq
        self._last_check = 0

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_check) < self.log_freq:
            return True
        self._last_check = self.num_timesteps

        s = self.stats
        if s.ep_count == 0:
            return True

        print(
            f"  [diagnostics] episodes={s.ep_count}  "
            f"truncated(survived)={s.trunc_count}({s.trunc_rate:.1%})  "
            f"terminated(crashed)={s.term_count}"
        )
        return True


class CurriculumCallback(BaseCallback):
    def __init__(
        self,
        shared_stats: EpisodeStatsBuffer,
        promote_threshold: float = 0.70,
        promote_every: int       = 100_000,
        demote_threshold: float  = 0.30,
        max_level: int           = 8,
        verbose: int             = 1,
    ):
        super().__init__(verbose)
        self.stats             = shared_stats
        self.promote_threshold = promote_threshold
        self.promote_every     = promote_every
        self.demote_threshold  = demote_threshold
        self.max_level         = max_level
        self._current_level    = 0
        self._last_check       = 0

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_check) < self.promote_every:
            return True
        self._last_check = self.num_timesteps

        s = self.stats
        if s.ep_count == 0:
            return True

        trunc_rate = s.trunc_rate
        new_level  = self._current_level

        if trunc_rate >= self.promote_threshold:
            new_level = min(self._current_level + 1, self.max_level)
            action    = "PROMOTE ^"
        elif trunc_rate < self.demote_threshold and self._current_level > 0:
            new_level = self._current_level - 1
            action    = "DEMOTE  v"
        else:
            action    = "HOLD    -"

        if self.verbose >= 1:
            print(
                f"  [curriculum] step={self.num_timesteps:,}  "
                f"level={self._current_level}->{new_level}  "
                f"trunc_rate={trunc_rate:.2%}  {action}"
            )

        self.logger.record("curriculum/level",      self._current_level)
        self.logger.record("curriculum/trunc_rate", trunc_rate)
        # promotion / demotion events — discrete spike در TensorBoard
        self.logger.record("curriculum/promoted", int(new_level > self._current_level))
        self.logger.record("curriculum/demoted",  int(new_level < self._current_level))

        if new_level != self._current_level:
            self._current_level = new_level
            self.training_env.env_method(
                "set_curriculum_level", self._current_level, indices=None)

        s.reset()
        return True


class RewardComponentCallback(BaseCallback):
    def __init__(self, shared_stats: EpisodeStatsBuffer, log_freq: int = 10_000, verbose=0):
        super().__init__(verbose)
        self.stats    = shared_stats
        self.log_freq = log_freq
        self._last_log = 0

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_log) < self.log_freq:
            return True
        self._last_log = self.num_timesteps

        means = self.stats.mean_components()
        if not means:
            return True

        for k, v in means.items():
            self.logger.record(f"reward/{k}", v)

        # ── diagnostics: u_norm, state_norm, u_sat ────────────────────
        diag = self.stats.mean_diagnostics()
        for k, v in diag.items():
            self.logger.record(f"diag/{k}", v)

        trk  = means.get("tracking",  0.0)
        stb  = means.get("stability", 0.0)
        dng  = means.get("danger",    0.0)
        raw  = means.get("raw_total", 0.0)
        u_n  = diag.get("u_norm_mean",        0.0)
        s_n  = diag.get("state_norm_mean",     0.0)
        sat  = diag.get("u_sat_rate",          0.0)
        slv  = diag.get("solve_time_ms_mean",  0.0)
        cr   = diag.get("reward_clip_ratio",   1.0)
        print(
            f"  [rew_comp] tracking={trk:.3f}  stability={stb:.3f}  "
            f"danger={dng:.3f}  raw={raw:.3f}  clip_ratio={cr:.3f}\n"
            f"             u_norm={u_n:.2f}  state_norm={s_n:.2f}  "
            f"u_sat={sat:.1%}  solve={slv:.1f}ms"
            f"  (n={self.stats.rc_count})"
        )
        return True


class VecNormalizeSaveCallback(BaseCallback):
    def __init__(self, venv: VecNormalize, save_freq: int, save_path: str,
                 filename: str = "vec_normalize_v15.pkl", verbose=0):
        super().__init__(verbose)
        self.venv      = venv
        self.save_freq = save_freq
        self.save_path = save_path
        self.filename  = filename

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_path, self.filename)
            self.venv.save(path)
            if self.verbose:
                print(f"  [vecnorm_save] saved -> {path}")
        return True


class CSVLoggerCallback(BaseCallback):
    """
    هر episode: timestep, ep_len, ep_reward, survived(0/1), curriculum_level,
    و تمام reward components رو در یه CSV ذخیره میکنه.
    """
    def __init__(self, save_path: str, seed: int, verbose=0):
        super().__init__(verbose)
        self.save_path = save_path
        self.seed      = seed
        self._file     = None
        self._writer   = None
        self._header_written = False

    def _on_training_start(self):
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        self._file   = open(self.save_path, "w", newline="", buffering=1)
        self._writer = csv.writer(self._file)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" not in info:
                continue

            rc       = info.get("reward_components", {})
            survived = int(info.get("TimeLimit.truncated", False))

            row_data = {
                "seed":             self.seed,
                "timestep":         self.num_timesteps,
                "ep_len":           info["episode"]["l"],
                "ep_reward":        info["episode"]["r"],
                "survived":         survived,
                "curriculum_level": info.get("curriculum_level", 0),
                "u_norm":           info.get("u_norm",         0.0),
                "state_norm":       info.get("state_norm",     0.0),
                "u_sat":            int(info.get("u_sat",      False)),
                "solve_time_ms":    info.get("solve_time_ms",  0.0),
                "reward_raw":       info.get("reward_raw",     0.0),
                "reward_clipped":   info.get("reward_clipped", 0.0),
                "solve_status":     info.get("solve_status",   ""),
            }
            row_data.update(rc)

            if not self._header_written:
                self._writer.writerow(row_data.keys())
                self._header_written = True

            self._writer.writerow(row_data.values())

        return True

    def _on_training_end(self):
        if self._file:
            self._file.close()


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",        type=int, default=3_000_000)
    parser.add_argument("--envs",         type=int, default=4)
    parser.add_argument("--device",       default="cuda")
    parser.add_argument("--load_model",   default="rl_mpc_cvxpy_v14_motorcycle_sac")
    parser.add_argument("--load_vecnorm", default="vec_normalize_v14.pkl")
    parser.add_argument("--seed",         type=int, default=0)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"

    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"\nDevice: {args.device}")
    print(f"Parallel envs: {args.envs}")
    print(f"Seed: {args.seed}")
    print(f"MPC horizon: N={MotorcycleEnvMPC.MPC_N}")
    print(f"Max episode steps: {MotorcycleEnvMPC.MAX_STEPS}")

    print("\nChecking environment...")
    check_env(MotorcycleEnvMPC(), warn=True)
    print("Environment OK\n")

    N_ENVS = args.envs

    RUN_TAG      = f"seed{args.seed}"
    TB_LOG_DIR = r"C:\Users\Moein\Desktop\Paper\RL-MPC\MY WORK\Implementation\rl_mpc_motorcycle _ Basic\tb_logs"    
    os.makedirs(os.path.join(TB_LOG_DIR, "SAC_0"), exist_ok=True)
    CKPT_DIR     = f"./checkpoints_v16_{RUN_TAG}/"
    BEST_DIR     = f"./best_model_v16_{RUN_TAG}/"
    EVAL_LOG_DIR = f"./eval_logs_v16_{RUN_TAG}/"
    MODEL_SAVE   = f"rl_mpc_v16_{RUN_TAG}_sac"
    VECNORM_SAVE = f"vec_normalize_v16_{RUN_TAG}.pkl"

    # ── build envs ─────────────────────────────────────────────────────────
    raw_env = make_vec_env(
        MotorcycleEnvMPC,
        n_envs=N_ENVS,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
    )

    vecnorm_path = args.load_vecnorm
    if os.path.exists(vecnorm_path):
        print(f"Loading VecNormalize stats from: {vecnorm_path}")
        env = VecNormalize.load(vecnorm_path, raw_env)
        env.norm_obs    = False
        env.norm_reward = True
        env.clip_reward = 10.0
        env.gamma       = 0.99
        env.training    = True
    else:
        print(f"Starting fresh VecNormalize (no file at: {vecnorm_path})")
        env = VecNormalize(
            raw_env,
            norm_obs    = False,
            norm_reward = True,
            clip_reward = 10.0,
            gamma       = 0.99,
        )

    eval_raw = DummyVecEnv([lambda: Monitor(MotorcycleEnvMPC())])
    eval_env = VecNormalize(
        eval_raw,
        norm_obs    = False,
        norm_reward = False,
        clip_reward = 10.0,
        gamma       = 0.99,
        training    = False,
    )

    # ── load or build model ────────────────────────────────────────────────
    model_path = args.load_model
    if os.path.exists(model_path + ".zip"):
        print(f"Loading existing model from: {model_path}.zip -> continuing training")
        model = SAC.load(model_path, env=env, device=args.device)
        model.tensorboard_log = TB_LOG_DIR
        print(f"  Model loaded. Steps so far: {model.num_timesteps:,}")
    else:
        print(f"Starting from scratch (no model at: {model_path}.zip)")
        model = SAC(
            policy          = "MlpPolicy",
            env             = env,
            learning_rate   = 1e-4,
            buffer_size     = 400_000,
            batch_size      = 256,
            gamma           = 0.99,
            tau             = 0.003,
            ent_coef        = "auto",
            target_entropy  = -3.0,
            train_freq      = (4, "step"),
            gradient_steps  = 2,
            learning_starts = 20_000,
            seed            = args.seed,
            policy_kwargs   = dict(
                net_arch         = [256, 256, 128],
                log_std_init     = 0.0,
                optimizer_kwargs = dict(eps=1e-5),
            ),
            device          = args.device,
            verbose         = 1,
            tensorboard_log = TB_LOG_DIR,
        )

    print(f"\nModel device: {model.device}")
    print(f"Action space (normalised [-1,1]^4): {env.action_space}")
    print(f"  Mapped inside env: [Q_phi, Q_phidot, Q_joint, R_tau]")
    print(f"  Physical ranges   : {MotorcycleEnvMPC._A_LOW} - {MotorcycleEnvMPC._A_HIGH}")
    print(f"  Obs space (10-dim): [phi, phi_dot, d1, d2, d1dot, d2dot, v, alpha, phi_d, err]\n")

    os.makedirs(CKPT_DIR,     exist_ok=True)
    os.makedirs(BEST_DIR,     exist_ok=True)
    os.makedirs(EVAL_LOG_DIR, exist_ok=True)
    os.makedirs(TB_LOG_DIR,   exist_ok=True)   # fix: باید قبل از model.learn وجود داشته باشه

    # ── callbacks ─────────────────────────────────────────────────────────
    shared_stats       = EpisodeStatsBuffer()
    stats_collector_cb = StatsCollectorCallback(shared_stats, verbose=0)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = BEST_DIR,
        log_path             = EVAL_LOG_DIR,
        eval_freq            = max(10_000 // N_ENVS, 1),
        n_eval_episodes      = 10,
        deterministic        = True,
        verbose              = 1,
    )
    checkpoint_cb = CheckpointCallback(
        save_freq   = max(50_000 // N_ENVS, 1),
        save_path   = CKPT_DIR,
        name_prefix = f"sac_mpc_v16_{RUN_TAG}",
    )
    throughput_cb = ThroughputCallback(log_freq=5000)

    adaptive_explore_cb = AdaptiveExplorationCallback(
        shared_stats           = shared_stats,
        check_freq             = 10_000,
        target_entropy_explore = -2.5,
        target_entropy_exploit = -4.0,
        verbose                = 1,
    )
    diagnostics_cb = RewardDiagnosticsCallback(shared_stats, log_freq=10_000)
    curriculum_cb  = CurriculumCallback(
        shared_stats       = shared_stats,
        promote_threshold  = 0.60,
        promote_every      = 50_000,
        demote_threshold   = 0.20,
        max_level          = len(MotorcycleEnvMPC.CURRICULUM) - 1,
        verbose            = 1,
    )
    reward_comp_cb = RewardComponentCallback(shared_stats, log_freq=10_000)

    CSV_PATH = f"./csv_logs_v16_{RUN_TAG}/episodes.csv"
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    csv_logger_cb = CSVLoggerCallback(save_path=CSV_PATH, seed=args.seed)

    vecnorm_cb = VecNormalizeSaveCallback(
        venv      = env,
        save_freq = max(50_000 // N_ENVS, 1),
        save_path = CKPT_DIR,
        filename  = VECNORM_SAVE,
        verbose   = 1,
    )

    print(f"Starting training: {args.steps:,} additional steps")
    print(f"TensorBoard: tensorboard --logdir {TB_LOG_DIR}\n")

    model.learn(
        total_timesteps     = args.steps,
        reset_num_timesteps = False,
        callback            = [
            stats_collector_cb,
            eval_cb,
            checkpoint_cb,
            throughput_cb,
            adaptive_explore_cb,
            diagnostics_cb,
            curriculum_cb,
            reward_comp_cb,
            vecnorm_cb,
            csv_logger_cb,
        ],
        progress_bar = True,
    )

    model.save(MODEL_SAVE)
    env.save(VECNORM_SAVE)
    print(f"\nSaved: {MODEL_SAVE}.zip + {VECNORM_SAVE}")
    env.close()


if __name__ == "__main__":
    main()