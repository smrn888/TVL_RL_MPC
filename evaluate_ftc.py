"""
evaluate_ftc.py
===============
ارزیابی Fault-Tolerant Control (FTC) مدل SAC ترین‌شده روی موتورسیکلت CMG.

خطاهای سنسوری شبیه‌سازی‌شده:
  ● BIAS        — آفست ثابت روی یه یا چند کانال
  ● NOISE       — نویز گاوسی additive با sigma متغیر
  ● DRIFT       — ramp تدریجی روی خروجی سنسور
  ● STUCK       — سنسور در یه مقدار ثابت می‌ماند (stuck-at fault)
  ● DROPOUT     — با احتمال p اندازه‌گیری ناگهانی صفر می‌شه
  ● SCALE       — ضریب gain اشتباه (calibration error)
  ● INTERMITTENT— بین‌الملل: چک می‌کنه که آیا سنسور درست کار می‌کنه یا نه

معیارهای ارزیابی:
  ● Survival Rate       : درصد اپیزودهای بدون crash
  ● Mean Episode Length : طول متوسط اپیزودها (max=500)
  ● RMSE φ              : ریشه میانگین مربع خطای roll angle
  ● Max |φ|             : حداکثر زاویه roll در اپیزود
  ● Graceful Degradation: افت نسبی عملکرد نسبت به baseline سالم

خروجی:
  ftc_results.csv   — نتایج کامل همه سناریوها
  ftc_results.png   — نمودار radar chart خلاصه

استفاده:
  python evaluate_ftc.py --model rl_mpc_v16_seed0_sac.zip \\
                         --n_episodes 50 \\
                         --curriculum 8
"""

from __future__ import annotations

import os
import sys
import csv
import time
import argparse
import numpy as np
import warnings
from dataclasses import dataclass, field, asdict
from typing import Callable, List, Optional, Tuple
from copy import deepcopy

# ── وارد کردن محیط ────────────────────────────────────────────────────────
# اگه فایل‌های پروژه در همین دایرکتوری هستن:
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from motorcycle_env_mpc17 import MotorcycleEnvMPC
    from motorcycle_dynamics import PARAMS, Ts
except ImportError as e:
    print(f"[ERROR] نمی‌تونم ماژول‌های محیط رو import کنم: {e}")
    print("  اطمینان حاصل کن که motorcycle_env_mpc17.py و motorcycle_dynamics.py")
    print("  در همین پوشه یا PYTHONPATH هستن.")
    sys.exit(1)

try:
    from stable_baselines3 import SAC
except ImportError:
    print("[ERROR] stable-baselines3 نصب نیست.")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════
# ۱. تعریف انواع خطاهای سنسوری
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class FaultScenario:
    """یه سناریوی خطای سنسوری."""
    name: str
    description: str
    fault_fn: Callable[[np.ndarray, int, dict], np.ndarray]
    # کانال‌های متاثر (None = همه)
    channels: Optional[List[int]] = None
    # پارامترهای extra برای fault_fn
    params: dict = field(default_factory=dict)


def _apply_channel_mask(obs_orig, obs_corrupted, channels):
    """فقط کانال‌های مشخص‌شده رو corrupt می‌کنه."""
    if channels is None:
        return obs_corrupted
    result = obs_orig.copy()
    for ch in channels:
        result[ch] = obs_corrupted[ch]
    return result


# ── obs channels ─────────────────────────────────────────────────────────
# [0]=φ  [1]=φ̇  [2]=δ_f  [3]=δ_r  [4]=δ̇_f  [5]=δ̇_r  [6]=v  [7]=α  [8]=φ_d  [9]=err
OBS_NAMES = ["φ", "φ̇", "δ_f", "δ_r", "δ̇_f", "δ̇_r", "v", "α", "φ_d", "err"]

# گروه‌بندی کانال‌ها
CH_ROLL   = [0, 1]           # سنسورهای roll (IMU)
CH_GIMBAL = [2, 3, 4, 5]     # گیمبال encoders
CH_NAV    = [6, 7]           # سرعت و زاویه راه (GPS/wheel speed)
CH_ALL    = list(range(10))


def make_fault_scenarios() -> List[FaultScenario]:
    """فهرست کامل سناریوهای خطا."""

    scenarios = []

    # ── ۰. Healthy Baseline ────────────────────────────────────────────────
    scenarios.append(FaultScenario(
        name="healthy",
        description="بدون خطا — baseline",
        fault_fn=lambda obs, step, state: obs.copy(),
    ))

    # ── ۱. BIAS روی سنسور roll ────────────────────────────────────────────
    for bias_deg in [2.0, 5.0, 10.0]:
        b = np.deg2rad(bias_deg)
        scenarios.append(FaultScenario(
            name=f"bias_roll_{bias_deg:.0f}deg",
            description=f"آفست ثابت {bias_deg}° روی φ",
            channels=CH_ROLL,
            params={"bias": b},
            fault_fn=lambda obs, step, state, _b=b: _apply_channel_mask(
                obs,
                obs + np.array([_b, _b*0.1] + [0]*8, dtype=np.float32),
                CH_ROLL,
            ),
        ))

    # ── ۲. NOISE گاوسی روی IMU ────────────────────────────────────────────
    for sigma_deg in [1.0, 3.0, 7.0]:
        sigma = np.deg2rad(sigma_deg)
        scenarios.append(FaultScenario(
            name=f"noise_imu_{sigma_deg:.0f}deg",
            description=f"نویز گاوسی σ={sigma_deg}° روی φ,φ̇",
            channels=CH_ROLL,
            params={"sigma": sigma},
            fault_fn=lambda obs, step, state, _s=sigma: (
                lambda o: _apply_channel_mask(
                    o,
                    o + np.array([
                        np.random.normal(0, _s),
                        np.random.normal(0, _s * 5),
                        0, 0, 0, 0, 0, 0, 0, 0,
                    ], dtype=np.float32),
                    CH_ROLL,
                )
            )(obs),
        ))

    # ── ۳. DRIFT تدریجی روی φ ─────────────────────────────────────────────
    for drift_rate_deg in [0.5, 2.0]:  # درجه در ثانیه
        rate = np.deg2rad(drift_rate_deg) * Ts
        scenarios.append(FaultScenario(
            name=f"drift_phi_{drift_rate_deg:.1f}dps",
            description=f"drift {drift_rate_deg}°/s روی φ",
            channels=[0],
            params={"rate": rate},
            fault_fn=lambda obs, step, state, _r=rate: _apply_channel_mask(
                obs,
                obs + np.array([_r * step] + [0]*9, dtype=np.float32),
                [0],
            ),
        ))

    # ── ۴. STUCK — سنسور φ در یه مقدار ثابت می‌ماند ──────────────────────
    for stuck_deg in [0.0, 5.0, 15.0]:
        stuck_val = np.deg2rad(stuck_deg)
        # fault از step 50 شروع می‌شه (sudden onset)
        scenarios.append(FaultScenario(
            name=f"stuck_phi_{stuck_deg:.0f}deg",
            description=f"φ stuck در {stuck_deg}° از step 50",
            channels=[0],
            params={"val": stuck_val, "onset": 50},
            fault_fn=lambda obs, step, state, _v=stuck_val, _on=50: (
                _apply_channel_mask(
                    obs,
                    obs * np.array([0]+[1]*9, dtype=np.float32)
                    + np.array([_v]+[0]*9, dtype=np.float32),
                    [0],
                ) if step >= _on else obs.copy()
            ),
        ))

    # ── ۵. DROPOUT — با احتمال p مقدار خوانده‌نشده (آخرین مقدار hold می‌شه) ─
    for p_drop in [0.1, 0.3, 0.5]:
        scenarios.append(FaultScenario(
            name=f"dropout_imu_p{p_drop:.1f}",
            description=f"dropout احتمال={p_drop} روی IMU",
            channels=CH_ROLL,
            params={"p": p_drop},
            fault_fn=lambda obs, step, state, _p=p_drop: (
                state.get("last_valid_obs", obs).copy()
                if np.random.random() < _p
                else (
                    lambda x: (state.update({"last_valid_obs": x.copy()}) or x)
                )(obs)
            ),
        ))

    # ── ۶. SCALE — calibration error روی گیمبال encoder ─────────────────
    for gain_err in [0.7, 1.3, 0.5]:
        scenarios.append(FaultScenario(
            name=f"scale_gimbal_{gain_err:.1f}",
            description=f"gain خطا {gain_err}x روی گیمبال",
            channels=CH_GIMBAL,
            params={"gain": gain_err},
            fault_fn=lambda obs, step, state, _g=gain_err: (
                lambda o: _apply_channel_mask(
                    o,
                    o * np.array([1, 1, _g, _g, _g, _g, 1, 1, 1, 1], dtype=np.float32),
                    CH_GIMBAL,
                )
            )(obs),
        ))

    # ── ۷. INTERMITTENT — سنسور به‌صورت متناوب قطع می‌شه ─────────────────
    for burst_len in [5, 20]:
        scenarios.append(FaultScenario(
            name=f"intermittent_imu_burst{burst_len}",
            description=f"قطع {burst_len}step‌ای متناوب روی IMU",
            channels=CH_ROLL,
            params={"burst": burst_len},
            fault_fn=lambda obs, step, state, _b=burst_len: (
                state.get("last_valid_obs", obs).copy()
                if (step // _b) % 2 == 1
                else (
                    lambda x: (state.update({"last_valid_obs": x.copy()}) or x)
                )(obs)
            ),
        ))

    # ── ۸. MULTI-FAULT — ترکیب noise + bias ─────────────────────────────
    scenarios.append(FaultScenario(
        name="multifault_noise5_bias3",
        description="ترکیب noise 5° + bias 3° روی IMU",
        channels=CH_ROLL,
        fault_fn=lambda obs, step, state: _apply_channel_mask(
            obs,
            obs + np.array([
                np.deg2rad(3.0) + np.random.normal(0, np.deg2rad(5.0)),
                np.random.normal(0, np.deg2rad(25.0)),
                0, 0, 0, 0, 0, 0, 0, 0,
            ], dtype=np.float32),
            CH_ROLL,
        ),
    ))

    return scenarios


# ══════════════════════════════════════════════════════════════════════════
# ۲. حلقه ارزیابی
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class EvalResult:
    scenario_name: str
    description: str
    n_episodes: int
    survival_rate: float        # [0,1]
    mean_ep_length: float
    std_ep_length: float
    rmse_phi: float             # [rad]
    rmse_phi_deg: float         # [deg]
    max_phi_deg: float          # [deg]  — حداکثر |φ| در همه اپیزودها
    mean_reward: float
    std_reward: float
    mean_u_norm: float          # نرم متوسط کنترل
    degradation: float          # نسبت به baseline — 1=کامل، 0=کامل خراب


def evaluate_scenario(
    model,
    env_factory: Callable,
    scenario: FaultScenario,
    n_episodes: int,
    curriculum_level: int,
    seed_base: int = 42,
    verbose: bool = False,
) -> EvalResult:
    """یه سناریو رو روی n_episodes اپیزود ارزیابی می‌کنه."""

    survivals   = []
    ep_lengths  = []
    ep_rewards  = []
    phi_errors  = []    # همه |φ - φ_d| در همه step‌ها
    max_phis    = []    # max |φ| هر اپیزود
    u_norms     = []    # میانگین ||u|| هر اپیزود

    rng = np.random.default_rng(seed_base)

    for ep in range(n_episodes):
        env = env_factory()
        env.set_curriculum_level(curriculum_level)
        ep_seed = int(rng.integers(0, 2**31))
        obs, _ = env.reset(seed=ep_seed)

        ep_reward  = 0.0
        ep_phi_err = []
        ep_phi_abs = []
        ep_u_norm  = []
        fault_state = {}    # state برای fault_fn‌های stateful (dropout, intermittent)

        for step in range(500):
            # اعمال خطای سنسوری روی obs قبل از پیش‌بینی مدل
            obs_corrupted = scenario.fault_fn(obs, step, fault_state).astype(np.float32)

            action, _ = model.predict(obs_corrupted, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            ep_reward += reward
            phi        = info["phi"]
            phi_d      = info["phi_d"]
            ep_phi_err.append(abs(phi - phi_d))
            ep_phi_abs.append(abs(phi))
            ep_u_norm.append(info.get("u_norm", 0.0))

            done = terminated or truncated
            if done:
                survivals.append(0 if terminated else 1)
                break
        else:
            survivals.append(1)   # اگه loop تموم شد بدون done

        ep_len = step + 1
        ep_lengths.append(ep_len)
        ep_rewards.append(ep_reward)
        phi_errors.extend(ep_phi_err)
        max_phis.append(np.max(ep_phi_abs) if ep_phi_abs else 0.0)
        u_norms.append(np.mean(ep_u_norm) if ep_u_norm else 0.0)

        if verbose:
            print(f"  ep {ep+1:3d}/{n_episodes}  "
                  f"len={ep_len:3d}  surv={'✓' if survivals[-1] else '✗'}  "
                  f"max|φ|={np.rad2deg(max_phis[-1]):5.1f}°  "
                  f"reward={ep_reward:7.1f}")

        env.close()

    phi_arr = np.array(phi_errors)
    rmse    = float(np.sqrt(np.mean(phi_arr ** 2))) if len(phi_arr) else 0.0

    return EvalResult(
        scenario_name=scenario.name,
        description=scenario.description,
        n_episodes=n_episodes,
        survival_rate=float(np.mean(survivals)),
        mean_ep_length=float(np.mean(ep_lengths)),
        std_ep_length=float(np.std(ep_lengths)),
        rmse_phi=rmse,
        rmse_phi_deg=float(np.rad2deg(rmse)),
        max_phi_deg=float(np.rad2deg(np.max(max_phis))) if max_phis else 0.0,
        mean_reward=float(np.mean(ep_rewards)),
        std_reward=float(np.std(ep_rewards)),
        mean_u_norm=float(np.mean(u_norms)),
        degradation=0.0,   # بعداً normalize می‌شه
    )


# ══════════════════════════════════════════════════════════════════════════
# ۳. ذخیره نتایج و رسم نمودار
# ══════════════════════════════════════════════════════════════════════════

def save_csv(results: List[EvalResult], path: str):
    if not results:
        return
    fields = list(asdict(results[0]).keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))
    print(f"[✓] نتایج ذخیره شد: {path}")


def plot_results(results: List[EvalResult], out_path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[!] matplotlib نصب نیست — نمودار رسم نمی‌شه.")
        return

    # ── ۳.۱ bar chart: survival rate ─────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Fault-Tolerant Control Evaluation — RL-MPC Motorcycle",
                 fontsize=14, fontweight="bold")

    names = [r.scenario_name for r in results]
    colors = ["#2ecc71" if r.scenario_name == "healthy" else
              "#e74c3c" if r.survival_rate < 0.5 else
              "#f39c12" if r.survival_rate < 0.8 else "#3498db"
              for r in results]

    ax = axes[0, 0]
    bars = ax.barh(names, [r.survival_rate * 100 for r in results], color=colors)
    ax.axvline(x=100, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Survival Rate (%)")
    ax.set_title("Survival Rate per Fault Scenario")
    ax.set_xlim(0, 110)
    for bar, r in zip(bars, results):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{r.survival_rate*100:.0f}%", va="center", fontsize=8)

    ax = axes[0, 1]
    ax.barh(names, [r.mean_ep_length for r in results], color=colors, alpha=0.8)
    ax.set_xlabel("Mean Episode Length (steps)")
    ax.set_title("Mean Episode Length (max=500)")

    ax = axes[1, 0]
    ax.barh(names, [r.rmse_phi_deg for r in results], color=colors, alpha=0.8)
    ax.set_xlabel("RMSE φ (degrees)")
    ax.set_title("Roll Angle Tracking RMSE")

    ax = axes[1, 1]
    ax.barh(names, [r.max_phi_deg for r in results], color=colors, alpha=0.8)
    ax.axvline(x=45, color="red", linestyle="--", alpha=0.7, label="Crash boundary 45°")
    ax.set_xlabel("Max |φ| (degrees)")
    ax.set_title("Maximum Roll Angle Reached")
    ax.legend(fontsize=8)

    # legend
    patches = [
        mpatches.Patch(color="#2ecc71", label="Baseline (healthy)"),
        mpatches.Patch(color="#3498db", label="Good (≥80% survival)"),
        mpatches.Patch(color="#f39c12", label="Degraded (50-80%)"),
        mpatches.Patch(color="#e74c3c", label="Poor (<50% survival)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), fontsize=9)

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] نمودار ذخیره شد: {out_path}")

    # ── ۳.۲ Degradation radar chart ─────────────────────────────────────
    try:
        _plot_radar(results, out_path.replace(".png", "_radar.png"))
    except Exception as e:
        print(f"[!] radar chart خطا: {e}")


def _plot_radar(results: List[EvalResult], out_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    # فقط non-healthy رو نشون می‌ده
    fault_res = [r for r in results if r.scenario_name != "healthy"]
    if not fault_res:
        return

    # معیارها (normalize شده به [0,1] — 1=بهتر)
    baseline = next(r for r in results if r.scenario_name == "healthy")

    def norm(val, ref, invert=False):
        """مقدار رو نسبت به baseline normalize می‌کنه."""
        if ref == 0:
            return 1.0
        r = val / ref
        return float(np.clip(1 - r if invert else r, 0, 1))

    metrics = ["Survival", "Ep Length", "RMSE φ\n(inv)", "Max |φ|\n(inv)", "Reward"]
    n = len(metrics)
    angles = [2 * np.pi * i / n for i in range(n)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids([np.rad2deg(a) for a in angles[:-1]], metrics, fontsize=10)

    cmap = plt.cm.tab20
    for i, r in enumerate(fault_res[:15]):   # max 15 سناریو
        vals = [
            norm(r.survival_rate,   baseline.survival_rate),
            norm(r.mean_ep_length,  baseline.mean_ep_length),
            norm(r.rmse_phi_deg,    baseline.rmse_phi_deg,    invert=True),
            norm(r.max_phi_deg,     baseline.max_phi_deg,      invert=True),
            norm(r.mean_reward,     baseline.mean_reward),
        ]
        vals += vals[:1]
        ax.plot(angles, vals, color=cmap(i / 15), linewidth=1.5,
                label=r.scenario_name, alpha=0.8)
        ax.fill(angles, vals, color=cmap(i / 15), alpha=0.05)

    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7)
    ax.set_title("FTC Degradation Radar\n(1.0 = same as healthy baseline)",
                 size=12, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] radar chart ذخیره شد: {out_path}")


# ══════════════════════════════════════════════════════════════════════════
# ۴. main
# ══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="FTC Evaluation for RL-MPC Motorcycle SAC Model")
    p.add_argument("--model",
                   default="rl_mpc_v16_seed0_sac.zip",
                   help="مسیر فایل مدل SAC ترین‌شده (.zip)")
    p.add_argument("--n_episodes", type=int, default=30,
                   help="تعداد اپیزود برای هر سناریو")
    p.add_argument("--curriculum", type=int, default=8,
                   help="سطح curriculum (0-8)")
    p.add_argument("--scenarios", nargs="+", default=None,
                   help="اسم سناریوهای خاص (همه = None)")
    p.add_argument("--out_csv",  default="ftc_results.csv")
    p.add_argument("--out_plot", default="ftc_results.png")
    p.add_argument("--verbose",  action="store_true")
    p.add_argument("--seed",     type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    # ── بارگذاری مدل ─────────────────────────────────────────────────────
    print(f"[*] بارگذاری مدل: {args.model}")
    if not os.path.exists(args.model):
        print(f"[ERROR] فایل مدل پیدا نشد: {args.model}")
        sys.exit(1)

    model = SAC.load(args.model)
    print("[✓] مدل بارگذاری شد.")

    # ── factory محیط ─────────────────────────────────────────────────────
    def env_factory():
        return MotorcycleEnvMPC()

    # ── سناریوها ─────────────────────────────────────────────────────────
    all_scenarios = make_fault_scenarios()
    if args.scenarios:
        all_scenarios = [s for s in all_scenarios if s.name in args.scenarios]
        if not all_scenarios:
            print(f"[ERROR] هیچ سناریویی از لیست پیدا نشد: {args.scenarios}")
            sys.exit(1)

    print(f"\n[*] ارزیابی {len(all_scenarios)} سناریو × {args.n_episodes} اپیزود"
          f" | curriculum={args.curriculum}\n")

    # ── حلقه ارزیابی ─────────────────────────────────────────────────────
    results: List[EvalResult] = []
    t0_total = time.time()

    for i, scenario in enumerate(all_scenarios):
        t0 = time.time()
        print(f"[{i+1:2d}/{len(all_scenarios)}] {scenario.name}")
        print(f"       {scenario.description}")

        result = evaluate_scenario(
            model=model,
            env_factory=env_factory,
            scenario=scenario,
            n_episodes=args.n_episodes,
            curriculum_level=args.curriculum,
            seed_base=args.seed + i * 1000,
            verbose=args.verbose,
        )
        results.append(result)

        elapsed = time.time() - t0
        print(f"       survival={result.survival_rate*100:.0f}%  "
              f"ep_len={result.mean_ep_length:.0f}±{result.std_ep_length:.0f}  "
              f"RMSE_φ={result.rmse_phi_deg:.2f}°  "
              f"max|φ|={result.max_phi_deg:.1f}°  "
              f"reward={result.mean_reward:.1f}  "
              f"[{elapsed:.1f}s]\n")

    # ── normalize degradation نسبت به baseline ───────────────────────────
    baseline = next((r for r in results if r.scenario_name == "healthy"), None)
    if baseline and baseline.survival_rate > 0:
        for r in results:
            # degradation = (survival - 0) / (baseline_survival - 0)
            r.degradation = r.survival_rate / baseline.survival_rate

    # ── خروجی ────────────────────────────────────────────────────────────
    print("=" * 70)
    print(f"{'Scenario':<30} {'Survival':>8} {'Ep Len':>8} {'RMSE φ':>8} {'Degr.':>7}")
    print("-" * 70)
    for r in results:
        marker = "●" if r.scenario_name == "healthy" else " "
        print(f"{marker} {r.scenario_name:<28} "
              f"{r.survival_rate*100:>7.1f}% "
              f"{r.mean_ep_length:>8.0f} "
              f"{r.rmse_phi_deg:>7.2f}° "
              f"{r.degradation:>7.2f}")
    print("=" * 70)
    print(f"\nزمان کل: {time.time() - t0_total:.1f}s")

    save_csv(results, args.out_csv)
    plot_results(results, args.out_plot)

    # ── خلاصه FTC score ───────────────────────────────────────────────────
    fault_only = [r for r in results if r.scenario_name != "healthy"]
    if fault_only:
        ftc_score = np.mean([r.degradation for r in fault_only])
        worst = min(fault_only, key=lambda r: r.survival_rate)
        print(f"\n🎯 FTC Score (mean degradation ratio): {ftc_score:.3f}")
        print(f"⚠️  بدترین سناریو: {worst.scenario_name} "
              f"(survival={worst.survival_rate*100:.0f}%)")
        if ftc_score >= 0.90:
            print("✅ عملکرد FTC عالی — مدل به خوبی tolerant است")
        elif ftc_score >= 0.70:
            print("🟡 عملکرد FTC قابل قبول — برخی سناریوها نیاز به بهبود دارند")
        else:
            print("🔴 عملکرد FTC ضعیف — مدل به fault-aware training نیاز دارد")


if __name__ == "__main__":
    main()
