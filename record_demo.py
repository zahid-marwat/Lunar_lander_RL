from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import torch
import gymnasium as gym

import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from src.agent import DQNAgent

"""Record LinkedIn-style demo videos from a trained checkpoint.

Workflow:
1) Run many greedy evaluation episodes to get a return distribution.
2) Pick representative episodes (e.g., worst/median/best) from the sorted returns.
3) Re-run only the selected seeds with `render_mode="rgb_array"` and write MP4.

Notes:
- By default we record full episodes (until terminated/truncated). Use --max-steps only as a safety cap.
- We do not skip environment steps during recording; "speed" is controlled via FPS and frame duplication.
"""


@dataclass(frozen=True)
class SpeedSchedule:
    fast_factor: int = 4
    mid_factor: int = 2
    normal_factor: int = 1
    fast_segments: int = 10
    mid_until_segment: int = 15


SelectionMode = Literal["every-n", "worst-avg-best", "worst-mid-best", "five-points"]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Pillow's default font is always available; truetype is nicer if present.
    try:
        return ImageFont.truetype("arial.ttf", size=size)
    except Exception:
        return ImageFont.load_default()


def overlay_text(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Overlay text in a semi-transparent box at the top-left."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")

    font = _load_font(size=18)

    padding = 8
    line_h = 22
    box_w = max(draw.textlength(line, font=font) for line in lines) + 2 * padding
    box_h = padding * 2 + line_h * len(lines)

    draw.rectangle((0, 0, int(box_w), int(box_h)), fill=(0, 0, 0, 140))

    y = padding
    for line in lines:
        draw.text((padding, y), line, font=font, fill=(255, 255, 255, 255))
        y += line_h

    return np.asarray(img)


def run_episode_return(env_id: str, agent: DQNAgent, seed: int, max_steps: int) -> float:
    """Run one greedy episode without rendering; return the total reward."""
    env = gym.make(env_id)
    try:
        obs, _ = env.reset(seed=seed)
        state = np.asarray(obs, dtype=np.float32)
        done = False
        total = 0.0

        if max_steps <= 0:
            while True:
                action = agent.choose_action(state, epsilon=0.0)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                done = bool(terminated or truncated)
                state = np.asarray(next_obs, dtype=np.float32)
                if done:
                    break
        else:
            for _t in range(max_steps):
                action = agent.choose_action(state, epsilon=0.0)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                done = bool(terminated or truncated)
                state = np.asarray(next_obs, dtype=np.float32)
                if done:
                    break

        return total
    finally:
        env.close()


def pick_episode_seeds(
    seeds: list[int],
    returns: list[float],
    select_every: int,
    include_best: bool,
) -> list[tuple[int, float]]:
    """Sort by return (ascending), then pick every Nth; optionally append best."""
    ranked = sorted(zip(seeds, returns), key=lambda x: x[1])

    picked = ranked[::select_every] if select_every > 1 else ranked

    if include_best:
        best = ranked[-1]
        if best not in picked:
            picked.append(best)

    return picked


def pick_worst_avg_best(seeds: list[int], returns: list[float]) -> list[tuple[int, float]]:
    """Pick 3 episodes: worst (min return), avg-ish (closest to mean), best (max return).

    Returned list is sorted by return ascending.
    """
    ranked = sorted(zip(seeds, returns), key=lambda x: x[1])
    worst = ranked[0]
    best = ranked[-1]

    mean_r = float(np.mean(returns))
    by_mean = sorted(ranked, key=lambda x: abs(x[1] - mean_r))

    avg_pick = None
    for cand in by_mean:
        if cand != worst and cand != best:
            avg_pick = cand
            break
    if avg_pick is None:
        # Degenerate case (all returns identical)
        avg_pick = ranked[len(ranked) // 2]

    trio = [worst, avg_pick, best]
    trio = sorted(trio, key=lambda x: x[1])
    return trio


def pick_worst_mid_best(
    seeds: list[int],
    returns: list[float],
    worst_count: int,
    mid_count: int,
) -> list[tuple[int, float]]:
    """Pick a progression set: N worst, N middle (median-ish), and the best.

    - worst: lowest returns
    - middle: closest to the median return (not mean) to avoid outlier skew
    - best: highest return

    Output order: increasing return (worst group -> mid group -> best).
    """
    if worst_count <= 0:
        raise ValueError("worst_count must be > 0")
    if mid_count <= 0:
        raise ValueError("mid_count must be > 0")

    ranked = sorted(zip(seeds, returns), key=lambda x: x[1])
    if len(ranked) < (worst_count + mid_count + 1):
        raise ValueError("Not enough episodes to pick worst+mid+best; increase --episodes")

    worst = ranked[:worst_count]
    best = ranked[-1]

    median_r = float(np.median(returns))
    candidates = [x for x in ranked if x not in worst and x != best]
    by_median = sorted(candidates, key=lambda x: abs(x[1] - median_r))
    mid = by_median[:mid_count]

    picked = sorted(worst + mid + [best], key=lambda x: x[1])
    return picked


def pick_progression_with_gap(
    ranked: list[tuple[int, float]],
    count: int,
    min_gap: float,
) -> list[tuple[int, float]]:
    """Pick a monotonic progression list with minimum return gaps.

    Starts from the worst return and repeatedly picks the next episode whose
    return is at least `min_gap` higher than the last picked.
    """
    if count <= 0:
        raise ValueError("count must be > 0")
    if min_gap < 0:
        raise ValueError("min_gap must be >= 0")

    picked: list[tuple[int, float]] = []
    last_r = None
    for seed, r in ranked:
        if last_r is None or r >= (last_r + min_gap):
            picked.append((seed, r))
            last_r = r
            if len(picked) >= count:
                break
    return picked


def _pick_unique_by_index(ranked: list[tuple[int, float]], target_index: int, used: set[int]) -> int:
    """Pick the closest index to target_index that hasn't been used yet."""
    n = len(ranked)
    if n == 0:
        raise ValueError("ranked must be non-empty")
    target_index = int(max(0, min(n - 1, target_index)))

    if target_index not in used:
        used.add(target_index)
        return target_index

    # Search outward for the nearest unused index
    for d in range(1, n):
        left = target_index - d
        right = target_index + d
        if left >= 0 and left not in used:
            used.add(left)
            return left
        if right < n and right not in used:
            used.add(right)
            return right

    raise ValueError("Could not find an unused index (unexpected)")


def pick_five_points(seeds: list[int], returns: list[float], min_gap: float) -> list[tuple[int, float]]:
    """Pick 5 episodes representing quantiles (worst, ~25%, ~50%, ~75%, best).

    Behavior:
    - Always sorts returns ascending.
    - Targets indices at 0%, 25%, 50%, 75%, 100% (with uniqueness fixes for small N).
    - If `min_gap > 0` and the picked 5 are not separated enough, we will fall back to an
      *automatic spread* selection that maximizes the minimum adjacent return gap.
    """
    ranked = sorted(zip(seeds, returns), key=lambda x: x[1])
    n = len(ranked)
    if n < 5:
        raise ValueError("Need at least 5 episodes to pick five points")
    if min_gap < 0:
        raise ValueError("min_gap must be >= 0")

    # First try: strict quantile-style picks (easy to explain).
    used: set[int] = set()
    idx_worst = _pick_unique_by_index(ranked, 0, used)
    idx_lmid = _pick_unique_by_index(ranked, int(round(0.25 * (n - 1))), used)
    idx_avg = _pick_unique_by_index(ranked, int(round(0.50 * (n - 1))), used)
    idx_umid = _pick_unique_by_index(ranked, int(round(0.75 * (n - 1))), used)
    idx_best = _pick_unique_by_index(ranked, n - 1, used)

    chosen = [ranked[i] for i in [idx_worst, idx_lmid, idx_avg, idx_umid, idx_best]]
    chosen = sorted(chosen, key=lambda x: x[1])

    if min_gap <= 0:
        return chosen

    ok = True
    for a, b in zip(chosen, chosen[1:]):
        if (b[1] - a[1]) < min_gap:
            ok = False
            break
    if ok:
        return chosen

    # Fallback: automatically maximize the spread (maximin adjacent gap), while still returning
    # 5 monotonic episodes and forcing the last one to be the best.
    return pick_five_points_max_spread(seeds=seeds, returns=returns)


def pick_five_points_max_spread(seeds: list[int], returns: list[float]) -> list[tuple[int, float]]:
    """Pick 5 episodes maximizing the minimum adjacent return gap.

    We always include the worst and best episodes (min/max return).
    Then we choose 3 intermediate episodes to maximize the minimum gap between consecutive picks.

    This is useful when you want a visually clear progression and the return distribution is tight.
    """
    ranked = sorted(zip(seeds, returns), key=lambda x: x[1])
    n = len(ranked)
    if n < 5:
        raise ValueError("Need at least 5 episodes to maximize spread")

    worst_r = float(ranked[0][1])
    best_r = float(ranked[-1][1])
    if best_r <= worst_r:
        # Degenerate: all returns identical.
        return [ranked[0], ranked[n // 4], ranked[n // 2], ranked[(3 * n) // 4], ranked[-1]]

    # Feasibility check for a candidate gap g: can we pick 3 intermediates and still end at best?
    def feasible(g: float) -> list[tuple[int, float]] | None:
        picks = [ranked[0]]
        last_r = float(ranked[0][1])

        # Pick 3 intermediates greedily.
        for _ in range(3):
            found = None
            for seed, r in ranked:
                if r >= last_r + g and r < best_r:
                    found = (seed, float(r))
                    break
            if found is None:
                return None
            picks.append(found)
            last_r = float(found[1])

        # Ensure we can end at best while keeping the gap.
        if best_r >= last_r + g:
            picks.append((ranked[-1][0], best_r))
            return picks
        return None

    # Binary search the best achievable gap.
    lo, hi = 0.0, best_r - worst_r
    best_picks: list[tuple[int, float]] | None = None
    for _ in range(30):
        mid = (lo + hi) / 2.0
        cand = feasible(mid)
        if cand is not None:
            best_picks = cand
            lo = mid
        else:
            hi = mid

    if best_picks is None:
        # Should be very rare; fall back to quantiles.
        used: set[int] = set()
        i0 = _pick_unique_by_index(ranked, 0, used)
        i1 = _pick_unique_by_index(ranked, int(round(0.25 * (n - 1))), used)
        i2 = _pick_unique_by_index(ranked, int(round(0.50 * (n - 1))), used)
        i3 = _pick_unique_by_index(ranked, int(round(0.75 * (n - 1))), used)
        i4 = _pick_unique_by_index(ranked, n - 1, used)
        return sorted([ranked[i] for i in [i0, i1, i2, i3, i4]], key=lambda x: x[1])

    # Normalize to (seed, return) where return is float
    out = [(int(s), float(r)) for (s, r) in best_picks]
    return sorted(out, key=lambda x: x[1])


def speed_factor_for_segment(seg_index_1based: int, schedule: SpeedSchedule, is_best: bool) -> int:
    if is_best:
        return schedule.normal_factor

    if seg_index_1based <= schedule.fast_segments:
        return schedule.fast_factor

    if seg_index_1based <= schedule.mid_until_segment:
        return schedule.mid_factor

    return schedule.normal_factor


def record_episode_frames(
    env_id: str,
    agent: DQNAgent,
    seed: int,
    max_steps: int,
    skip_first_steps: int,
    episode_label: str,
    writer: imageio.Writer,
    fps: float,
    duplicate_frames: int,
    show_final_score_seconds: float,
) -> float:
    """Record one episode to the writer, overlaying live and final score.

    This records every environment step (no skipped steps/frames).

    Use `duplicate_frames` (>1) to slow down playback (repeat frames).
    """
    env = gym.make(env_id, render_mode="rgb_array")
    try:
        obs, _ = env.reset(seed=seed)
        state = np.asarray(obs, dtype=np.float32)

        total = 0.0
        done = False

        if duplicate_frames <= 0:
            raise ValueError("duplicate_frames must be >= 1")

        if skip_first_steps < 0:
            raise ValueError("skip_first_steps must be >= 0")

        last_frame: np.ndarray | None = None

        t = 0
        while True:
            if max_steps > 0 and t >= max_steps:
                break

            action = agent.choose_action(state, epsilon=0.0)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = bool(terminated or truncated)
            state = np.asarray(next_obs, dtype=np.float32)

            # Skip initial transient steps to get straight to the interesting part.
            if t < skip_first_steps:
                t += 1
                if done:
                    break
                continue

            frame = env.render()
            last_frame = frame

            frame = overlay_text(
                frame,
                [
                    episode_label,
                    f"Step: {t + 1}",
                    f"Current score: {total:.2f}",
                ],
            )
            for _ in range(int(duplicate_frames)):
                writer.append_data(frame)

            t += 1
            if done:
                break

        if last_frame is None:
            last_frame = env.render()

        # Final score hold (keeps the environment frame; no separate info screen)
        final_frame = overlay_text(
            last_frame,
            [
                episode_label,
                f"Final score: {total:.2f}",
            ],
        )
        for _ in range(int(round(float(fps) * float(show_final_score_seconds)))):
            writer.append_data(final_frame)

        return total
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="LunarLander-v3")
    parser.add_argument("--model", type=str, default="checkpoints/dqn_lunarlander.pt")
    parser.add_argument("--out", type=str, default="demo.mp4")

    parser.add_argument("--episodes", type=int, default=50, help="How many episodes to score before selecting")
    parser.add_argument("--seed", type=int, default=123, help="Base seed used for evaluation seeds")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Safety cap. Use 0 to run full episode until terminated/truncated (recommended).",
    )

    parser.add_argument(
        "--skip-first-steps",
        type=int,
        default=30,
        help="Skip recording the first N environment steps (episode still runs normally)",
    )

    parser.add_argument(
        "--select",
        type=str,
        default="every-n",
        choices=["every-n", "worst-avg-best", "worst-mid-best", "five-points"],
        help=(
            "Selection mode: every-n (sorted by return), worst-avg-best (3 segments), "
            "worst-mid-best (progression: N worst, N middle, best), or five-points (worst, lmid, avg, umid, best)"
        ),
    )

    parser.add_argument("--worst-count", type=int, default=4, help="Used for --select worst-mid-best")
    parser.add_argument("--mid-count", type=int, default=4, help="Used for --select worst-mid-best")
    parser.add_argument(
        "--min-return-gap",
        type=float,
        default=50.0,
        help="For progression selections, enforce at least this much return improvement between recorded segments",
    )

    parser.add_argument(
        "--select-every",
        type=int,
        default=5,
        help="After sorting by return ascending, record every Nth episode",
    )
    parser.add_argument("--include-best", action="store_true", help="Always include best episode at end")

    # imageio accepts float FPS (e.g. 29.97 / 29.9)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--final-seconds", type=float, default=1.2)
    parser.add_argument("--best-final-seconds", type=float, default=3.0)

    # Playback control without skipping steps
    parser.add_argument("--duplicate-worst", type=int, default=1, help="Repeat each frame N times for worst segments")
    parser.add_argument("--duplicate-mid", type=int, default=1, help="Repeat each frame N times for middle segments")
    parser.add_argument("--duplicate-best", type=int, default=2, help="Repeat each frame N times for best segment")

    # Speed schedule defaults to match your description
    parser.add_argument("--fast-factor", type=int, default=4)
    parser.add_argument("--mid-factor", type=int, default=2)
    parser.add_argument("--fast-segments", type=int, default=10)
    parser.add_argument("--mid-until", type=int, default=15)

    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(
            f"Model file not found: {model_path}\n"
            "Train first (example): python train.py --episodes 2000\n"
            "Or pass an existing checkpoint via --model PATH"
        )

    if args.episodes <= 0:
        raise ValueError("--episodes must be > 0")
    if args.select_every <= 0:
        raise ValueError("--select-every must be > 0")
    if args.worst_count <= 0:
        raise ValueError("--worst-count must be > 0")
    if args.mid_count <= 0:
        raise ValueError("--mid-count must be > 0")
    if args.min_return_gap < 0:
        raise ValueError("--min-return-gap must be >= 0")
    if args.best_final_seconds <= 0:
        raise ValueError("--best-final-seconds must be > 0")
    if args.duplicate_worst <= 0 or args.duplicate_mid <= 0 or args.duplicate_best <= 0:
        raise ValueError("--duplicate-* must be >= 1")
    if args.skip_first_steps < 0:
        raise ValueError("--skip-first-steps must be >= 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build a dummy env to read dimensions
    tmp_env = gym.make(args.env)
    try:
        obs_dim = int(np.prod(tmp_env.observation_space.shape))
        action_dim = int(tmp_env.action_space.n)
    finally:
        tmp_env.close()

    agent = DQNAgent(state_dim=obs_dim, action_dim=action_dim, device=device)
    agent.load_model(str(model_path))

    # 1) Score many episodes (no render)
    seeds = [args.seed + i for i in range(args.episodes)]
    returns = [run_episode_return(args.env, agent, s, args.max_steps) for s in seeds]

    selection: SelectionMode = args.select  # type: ignore[assignment]
    ranked = sorted(zip(seeds, returns), key=lambda x: x[1])

    if selection == "worst-avg-best":
        picked = pick_worst_avg_best(seeds=seeds, returns=returns)
        include_best = True
    elif selection == "worst-mid-best":
        # Build an 8-step progression (worst_count + mid_count) with min return gaps,
        # then append best if it also improves by at least min_return_gap.
        progression_count = int(args.worst_count) + int(args.mid_count)
        progression = pick_progression_with_gap(
            ranked=ranked,
            count=progression_count,
            min_gap=float(args.min_return_gap),
        )
        if len(progression) < progression_count:
            raise SystemExit(
                "Not enough episodes to satisfy --min-return-gap for the requested progression.\n"
                "Try increasing --episodes, decreasing --min-return-gap, or training a stronger model."
            )

        best = ranked[-1]
        if best[1] < progression[-1][1] + float(args.min_return_gap):
            raise SystemExit(
                "Best episode is not at least --min-return-gap better than the last middle segment.\n"
                "Try increasing --episodes, decreasing --min-return-gap, or training a stronger model."
            )

        picked = sorted(progression + [best], key=lambda x: x[1])
        include_best = True
    elif selection == "five-points":
        # five-points defaults to quantiles; if min_return_gap is too strict it will auto-spread.
        picked = pick_five_points(seeds=seeds, returns=returns, min_gap=float(args.min_return_gap))
        gaps = [picked[i + 1][1] - picked[i][1] for i in range(len(picked) - 1)]
        print(f"[five-points] picked returns: {[round(r, 2) for (_, r) in picked]}")
        print(f"[five-points] adjacent gaps:  {[round(g, 2) for g in gaps]} (min={min(gaps):.2f})")
        include_best = True
    else:
        include_best = bool(args.include_best)
        picked = pick_episode_seeds(
            seeds=seeds,
            returns=returns,
            select_every=args.select_every,
            include_best=include_best,
        )

    # If user picked a progression selection mode, default to a clearer speed ramp.
    if selection == "worst-avg-best":
        schedule = SpeedSchedule(
            fast_factor=max(1, args.fast_factor),
            mid_factor=max(1, args.mid_factor),
            normal_factor=1,
            fast_segments=1,
            mid_until_segment=2,
        )
    elif selection == "worst-mid-best":
        # First N segments are the worst (fast), next M are middle (mid), last is best (normal)
        schedule = SpeedSchedule(
            fast_factor=max(1, args.fast_factor),
            mid_factor=max(1, args.mid_factor),
            normal_factor=1,
            fast_segments=int(args.worst_count),
            mid_until_segment=int(args.worst_count) + int(args.mid_count),
        )
    elif selection == "five-points":
        # 5 segments: first two fast, next two medium, last normal
        schedule = SpeedSchedule(
            fast_factor=max(1, args.fast_factor),
            mid_factor=max(1, args.mid_factor),
            normal_factor=1,
            fast_segments=2,
            mid_until_segment=4,
        )
    else:
        schedule = SpeedSchedule(
            fast_factor=max(1, args.fast_factor),
            mid_factor=max(1, args.mid_factor),
            normal_factor=1,
            fast_segments=max(0, args.fast_segments),
            mid_until_segment=max(0, args.mid_until),
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 2) Record selected episodes into a single MP4
    # libx264 provides a good LinkedIn-friendly MP4 (requires imageio-ffmpeg)
    with imageio.get_writer(
        out_path,
        fps=float(args.fps),
        codec="libx264",
        quality=8,
        macro_block_size=None,
    ) as writer:
        for idx, (seed, expected_return) in enumerate(picked, start=1):
            is_best = (idx == len(picked)) and bool(include_best)
            # We no longer skip steps; use frame duplication to slow down segments instead.
            if selection == "worst-mid-best":
                if idx <= int(args.worst_count):
                    duplicate_frames = int(args.duplicate_worst)
                elif idx <= int(args.worst_count) + int(args.mid_count):
                    duplicate_frames = int(args.duplicate_mid)
                else:
                    duplicate_frames = int(args.duplicate_best)
            elif selection == "five-points":
                # worst + lower-mid = worst tier, avg + upper-mid = mid tier, best = best tier
                if idx <= 2:
                    duplicate_frames = int(args.duplicate_worst)
                elif idx <= 4:
                    duplicate_frames = int(args.duplicate_mid)
                else:
                    duplicate_frames = int(args.duplicate_best)
            else:
                # Default behavior: only slow down the best segment a bit for emphasis
                duplicate_frames = int(args.duplicate_best) if is_best else 1

            label = f"Recorded {idx}/{len(picked)} | return={expected_return:.2f}"

            final_hold = float(args.best_final_seconds) if is_best else float(args.final_seconds)

            final_return = record_episode_frames(
                env_id=args.env,
                agent=agent,
                seed=seed,
                max_steps=args.max_steps,
                skip_first_steps=int(args.skip_first_steps),
                episode_label=label,
                writer=writer,
                fps=float(args.fps),
                duplicate_frames=int(duplicate_frames),
                show_final_score_seconds=final_hold,
            )

            print(
                f"Recorded segment {idx}/{len(picked)} seed={seed} final_return={final_return:.2f} duplicate={duplicate_frames}x"
            )

    print(f"Saved demo video to: {out_path}")


if __name__ == "__main__":
    main()
