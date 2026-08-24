"""
ii_mbrl_prospective_collect.py
==============================
Prospective validation session — faithful extension of the ORIGINAL
ii_mbrl_extended_collect.py used for the paper's dataset. All control
parameters, the servo call, the action/error/speed semantics, and the
output schema are IDENTICAL to the original; only the trajectory menu,
the speed menu, and the phase logic are new.

Tests the pre-registered predictions in preregistered_predictions.json
(frozen 2026-08-21, before any of this data exists).

PHASES
------
  pilot : 1 episode (square @ 0.05) — verify setup and error magnitudes
          against the original dataset before committing to a full phase.
  A     : Novel geometries (star, spiral, random) x {0.05, 0.12, 0.20, 0.30}
          x 3 reps = 36 episodes. Tests P4/P5 (form and level transfer).
  B     : Extrapolation: all 6 geometries x {0.35, 0.40} x 3 reps
          = 36 episodes. Tests P2/P3 (asymptote prediction).

USAGE
-----
  python ii_mbrl_prospective_collect.py --phase pilot
  python ii_mbrl_prospective_collect.py --phase A
  python ii_mbrl_prospective_collect.py --phase B
  # after a protective stop, continue from episode N:
  python ii_mbrl_prospective_collect.py --phase A --resume N

CENTER BEHAVIOR (important)
---------------------------
The original script used "wherever the TCP is at startup" as the center.
That day's center was saved in the dataset and is hardcoded below as
ORIGINAL_CENTER. By default this script MOVES THE ROBOT to that exact
position first (slow moveL), so old and new data share the same workspace
location. Jog the robot to a comfortable pose NEAR that point (within a
few cm) with a similar tool orientation before starting, then let the
script do the final approach.

If you prefer the original behavior (use current pose as center), pass
--center current.

BEFORE RUNNING
--------------
  * Same tool, TCP offset, and payload as the original experiments.
  * Workspace clear: trajectories span up to ~10 cm across in XY around
    the center, at the center's Z height. Phase B moves at up to 0.40 m/s.
  * Keep a hand near the e-stop for the first episode of each phase.
  * Data is saved incrementally after EVERY episode (PARTIAL file), so an
    interruption loses nothing.
"""

import numpy as np
import json
import time
import argparse
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List, Tuple

try:
    from rtde_control import RTDEControlInterface as RTDEControl
    from rtde_receive import RTDEReceiveInterface as RTDEReceive
    ROBOT_AVAILABLE = True
except ImportError:
    ROBOT_AVAILABLE = False
    print("Robot interface not available.")


# Center recorded in ii_mbrl_extended_20251223_131638.json (config['center'])
ORIGINAL_CENTER = np.array([-0.5752316982963863,
                            -0.041689497631662326,
                            0.7271814434941708])

RANDOM_TRAJ_SEED = 20260821  # fixed: the 'random' geometry is reproducible


@dataclass
class Config:
    robot_ip: str = "192.168.1.4"

    # Servo parameters — IDENTICAL to the original collection script
    lookahead: float = 0.1
    gain: int = 300
    control_rate: int = 125
    servo_vel: float = 0.25
    servo_acc: float = 0.25

    # Legacy fields kept for schema compatibility
    impossibility_k: float = 115.0
    impossibility_alpha: float = 1.0

    # Trajectory sizes — originals identical; novel shapes scaled to match
    square_size: float = 0.08      # 8 cm side (original)
    circle_radius: float = 0.04    # 4 cm radius (original)
    figure8_size: float = 0.05     # 5 cm (original)
    star_radius: float = 0.04      # outer radius, comparable to circle
    star_inner: float = 0.45       # inner/outer ratio
    spiral_radius: float = 0.04    # max radius
    spiral_turns: float = 2.5
    random_extent: float = 0.04    # half-size of waypoint box
    random_waypoints: int = 10

    n_reps: int = 3

    @property
    def dt(self):
        return 1.0 / self.control_rate


@dataclass
class Transition:
    timestamp: float
    tcp_position: List[float]
    tcp_velocity: List[float]
    target_position: List[float]
    action: List[float]
    next_tcp_position: List[float]
    tracking_error_mm: float
    speed_m_s: float
    min_possible_error_mm: float


PHASES = {
    "pilot": {"types": ["square"], "speeds": [0.05], "reps": 1},
    "repl": {"types": ["square", "circle", "figure8"],
             "speeds": [0.05, 0.12, 0.30], "reps": 1},
    "A": {"types": ["star", "spiral", "random"],
          "speeds": [0.05, 0.12, 0.20, 0.30], "reps": 3},
    "B": {"types": ["square", "circle", "figure8", "star", "spiral", "random"],
          "speeds": [0.35, 0.40], "reps": 3},
}


class ProspectiveCollector:
    """Same control logic as ExtendedCollector in the original script."""

    def __init__(self, config: Config, center_mode: str):
        self.config = config
        self.center_mode = center_mode
        self.rtde_r = None
        self.rtde_c = None
        self.center = None
        self.orientation = None

    # ------------------------------------------------------------ connection
    def connect(self):
        print(f"\nConnecting to {self.config.robot_ip}...")
        self.rtde_r = RTDEReceive(self.config.robot_ip)
        self.rtde_c = RTDEControl(self.config.robot_ip)

        pose = self.rtde_r.getActualTCPPose()
        self.orientation = pose[3:]

        if self.center_mode == "original":
            self.center = ORIGINAL_CENTER.copy()
            cur = np.array(pose[:3])
            dist = np.linalg.norm(cur - self.center)
            print(f"   Current TCP: [{cur[0]*1000:.1f}, {cur[1]*1000:.1f}, "
                  f"{cur[2]*1000:.1f}] mm")
            print(f"   Original center: [{self.center[0]*1000:.1f}, "
                  f"{self.center[1]*1000:.1f}, {self.center[2]*1000:.1f}] mm")
            print(f"   Distance to original center: {dist*1000:.1f} mm")
            if dist > 0.15:
                print("   WARNING: more than 15 cm from the original center. "
                      "Jog closer before continuing, or use --center current.")
                input("   Press Enter to move there anyway, Ctrl+C to abort...")
            print("   Moving slowly to original center...")
            self.rtde_c.moveL(list(self.center) + list(self.orientation), 0.05, 0.1)
            time.sleep(0.3)
        else:
            self.center = np.array(pose[:3])

        print("   Connected")
        print(f"   Center in use: [{self.center[0]*1000:.1f}, "
              f"{self.center[1]*1000:.1f}, {self.center[2]*1000:.1f}] mm")

    def disconnect(self):
        print("\nDisconnecting...")
        try:
            self.rtde_c.servoStop()
        except Exception:
            pass
        try:
            self.rtde_c.disconnect()
            self.rtde_r.disconnect()
        except Exception:
            pass
        print("   Disconnected")

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        pose = self.rtde_r.getActualTCPPose()
        vel = self.rtde_r.getActualTCPSpeed()
        return np.array(pose[:3]), np.array(vel[:3])

    def min_error(self, speed: float) -> float:
        return self.config.impossibility_k * (speed ** self.config.impossibility_alpha)

    # ------------------------------------------------- original trajectories
    def generate_square(self, center, size, speed):
        half = size / 2
        corners = [
            center + np.array([half, -half, 0]),
            center + np.array([half, half, 0]),
            center + np.array([-half, half, 0]),
            center + np.array([-half, -half, 0]),
            center + np.array([half, -half, 0]),
        ]
        path_length = 4 * size
        duration = path_length / speed
        n_points = int(duration * self.config.control_rate)
        points_per_edge = n_points // 4
        trajectory = []
        for i in range(4):
            for j in range(points_per_edge):
                alpha = j / points_per_edge
                trajectory.append(corners[i] + alpha * (corners[i + 1] - corners[i]))
        return trajectory

    def generate_circle(self, center, radius, speed):
        circumference = 2 * np.pi * radius
        duration = circumference / speed
        n_points = int(duration * self.config.control_rate)
        trajectory = []
        for i in range(n_points):
            angle = 2 * np.pi * i / n_points
            trajectory.append(center + np.array([radius * np.cos(angle),
                                                 radius * np.sin(angle), 0]))
        return trajectory

    def generate_figure8(self, center, size, speed):
        path_length = 4 * size * np.pi * 0.5
        duration = path_length / speed
        n_points = int(duration * self.config.control_rate)
        trajectory = []
        for i in range(n_points):
            t = 2 * np.pi * i / n_points
            x = size * np.sin(t)
            y = size * np.sin(t) * np.cos(t)
            trajectory.append(center + np.array([x, y, 0]))
        return trajectory

    # ----------------------------------------------------- novel trajectories
    # Each is built as a dense XY polyline, then resampled to constant speed
    # exactly like the originals (n_points = arc_length/speed * control_rate).
    def _resample_constant_speed(self, center, poly_xy, speed):
        d = np.diff(poly_xy, axis=0)
        seg = np.sqrt((d ** 2).sum(axis=1))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        duration = total / speed
        n_points = int(duration * self.config.control_rate)
        s_query = np.linspace(0, total, n_points, endpoint=False)
        x = np.interp(s_query, cum, poly_xy[:, 0])
        y = np.interp(s_query, cum, poly_xy[:, 1])
        return [center + np.array([xi, yi, 0.0]) for xi, yi in zip(x, y)]

    def generate_star(self, center, speed):
        c = self.config
        verts = []
        for i in range(10):
            r = c.star_radius if i % 2 == 0 else c.star_radius * c.star_inner
            a = np.pi / 2 + i * np.pi / 5
            verts.append([r * np.cos(a), r * np.sin(a)])
        verts.append(verts[0])
        poly = []
        for a, b in zip(verts[:-1], verts[1:]):
            for t in np.linspace(0, 1, 60, endpoint=False):
                poly.append([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
        return self._resample_constant_speed(center, np.array(poly), speed)

    def generate_spiral(self, center, speed):
        c = self.config
        n = 1200
        t = np.linspace(0, 1, n, endpoint=False)
        r = c.spiral_radius * (0.15 + 0.85 * t)
        a = 2 * np.pi * c.spiral_turns * t
        out = np.column_stack([r * np.cos(a), r * np.sin(a)])
        back = out[::-1].copy()
        return self._resample_constant_speed(center, np.vstack([out, back]), speed)

    def generate_random(self, center, speed):
        c = self.config
        rng = np.random.default_rng(RANDOM_TRAJ_SEED)
        way = rng.uniform(-c.random_extent, c.random_extent,
                          size=(c.random_waypoints, 2))
        way = np.vstack([way, way[0]])
        poly = []
        for a, b in zip(way[:-1], way[1:]):
            for t in np.linspace(0, 1, 80, endpoint=False):
                poly.append([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
        poly = np.array(poly)
        # moving-average smoothing (circular) to round the corners
        k = 61
        pad = np.vstack([poly[-k:], poly, poly[:k]])
        kernel = np.ones(k) / k
        sm = np.column_stack([
            np.convolve(pad[:, 0], kernel, mode="same")[k:-k],
            np.convolve(pad[:, 1], kernel, mode="same")[k:-k],
        ])
        return self._resample_constant_speed(center, sm, speed)

    def make_trajectory(self, traj_type, center, speed):
        if traj_type == "square":
            return self.generate_square(center, self.config.square_size, speed)
        if traj_type == "circle":
            return self.generate_circle(center, self.config.circle_radius, speed)
        if traj_type == "figure8":
            return self.generate_figure8(center, self.config.figure8_size, speed)
        if traj_type == "star":
            return self.generate_star(center, speed)
        if traj_type == "spiral":
            return self.generate_spiral(center, speed)
        if traj_type == "random":
            return self.generate_random(center, speed)
        raise ValueError(traj_type)

    # ------------------------------------------------------------- move/exec
    def move_to(self, position: np.ndarray) -> bool:
        target = list(position) + list(self.orientation)
        try:
            self.rtde_c.moveL(target, 0.1, 0.1)
            time.sleep(0.3)
            return True
        except Exception as e:
            print(f"   Move failed: {e}")
            return False

    def execute_trajectory(self, trajectory, speed):
        """IDENTICAL control/logging logic to the original script."""
        if len(trajectory) < 2:
            return []
        if not self.move_to(trajectory[0]):
            return []

        transitions = []
        start_time = time.time()
        consecutive_errors = 0

        for i in range(len(trajectory) - 1):
            loop_start = time.time()
            try:
                tcp_pos, tcp_vel = self.get_state()
                target_pos = trajectory[i]
                next_target = trajectory[i + 1]

                direction = next_target - tcp_pos
                dist = np.linalg.norm(direction)
                if dist > 0.001:
                    action = (direction / dist) * speed
                else:
                    action = np.zeros(3)

                target_pose = list(next_target) + list(self.orientation)
                self.rtde_c.servoL(
                    target_pose,
                    self.config.servo_vel,
                    self.config.servo_acc,
                    self.config.dt,
                    self.config.lookahead,
                    self.config.gain,
                )

                elapsed = time.time() - loop_start
                if elapsed < self.config.dt:
                    time.sleep(self.config.dt - elapsed)

                next_pos, _ = self.get_state()
                error = np.linalg.norm(next_pos - next_target) * 1000
                actual_speed = np.linalg.norm(action)

                if error > 50:
                    consecutive_errors += 1
                    if consecutive_errors > 10:
                        print("   Too many errors, stopping episode")
                        break
                else:
                    consecutive_errors = 0

                transitions.append(Transition(
                    timestamp=time.time() - start_time,
                    tcp_position=tcp_pos.tolist(),
                    tcp_velocity=tcp_vel.tolist(),
                    target_position=target_pos.tolist(),
                    action=action.tolist(),
                    next_tcp_position=next_pos.tolist(),
                    tracking_error_mm=float(error),
                    speed_m_s=float(actual_speed),
                    min_possible_error_mm=float(self.min_error(actual_speed)),
                ))

            except Exception:
                consecutive_errors += 1
                if consecutive_errors > 10:
                    break

        try:
            self.rtde_c.servoStop()
        except Exception:
            pass
        return transitions

    # -------------------------------------------------------------- session
    def collect(self, phase: str, resume_from: int):
        spec = PHASES[phase]
        plan = [(ty, sp)
                for ty in spec["types"]
                for sp in spec["speeds"]
                for _ in range(spec["reps"])]
        total = len(plan)

        print("\n" + "=" * 70)
        print(f"PROSPECTIVE VALIDATION — PHASE {phase.upper()}")
        print("=" * 70)
        self.connect()
        center = self.center.copy()

        print(f"\nTrajectories: {spec['types']}")
        print(f"Speeds: {spec['speeds']} m/s")
        print(f"Repetitions: {spec['reps']}  |  Episodes: {total}")
        print("\nSAFETY: workspace clear? Hand near e-stop for the first episode.")
        try:
            input("Press Enter to start (Ctrl+C to abort)...")
        except KeyboardInterrupt:
            print("\nCancelled")
            self.disconnect()
            return None

        all_data = {
            "experiment_type": f"ii_mbrl_prospective_{phase}",
            "episodes": [],
            "config": {
                "robot_ip": self.config.robot_ip,
                "center": center.tolist(),
                "center_mode": self.center_mode,
                "impossibility_k": self.config.impossibility_k,
                "impossibility_alpha": self.config.impossibility_alpha,
                "speeds": spec["speeds"],
                "n_reps": spec["reps"],
                "trajectory_types": spec["types"],
                "random_traj_seed": RANDOM_TRAJ_SEED,
                "sizes": {
                    "square_size": self.config.square_size,
                    "circle_radius": self.config.circle_radius,
                    "figure8_size": self.config.figure8_size,
                    "star_radius": self.config.star_radius,
                    "spiral_radius": self.config.spiral_radius,
                    "random_extent": self.config.random_extent,
                },
                "preregistered_predictions": "preregistered_predictions.json",
            },
        }

        episode_id = 0
        t_session = time.time()
        try:
            for ty, sp in plan:
                episode_id += 1
                if episode_id < resume_from:
                    continue
                mins = (time.time() - t_session) / 60
                print(f"\n[{episode_id}/{total}] {ty} @ {sp:.2f} m/s "
                      f"— {mins:.1f} min elapsed")

                self.move_to(center)
                time.sleep(0.2)
                traj = self.make_trajectory(ty, center, sp)
                transitions = self.execute_trajectory(traj, sp)

                if transitions:
                    errors = [t.tracking_error_mm for t in transitions]
                    speeds_actual = [t.speed_m_s for t in transitions]
                    all_data["episodes"].append({
                        "episode_id": episode_id,
                        "trajectory_type": ty,
                        "target_speed": sp,
                        "mean_error_mm": float(np.mean(errors)),
                        "max_error_mm": float(np.max(errors)),
                        "mean_speed": float(np.mean(speeds_actual)),
                        "n_transitions": len(transitions),
                        "transitions": [asdict(t) for t in transitions],
                    })
                    print(f"   OK: {len(transitions)} transitions, "
                          f"mean error {np.mean(errors):.1f} mm, "
                          f"p2 {np.percentile(errors, 2):.2f} mm")
                else:
                    print("   FAILED episode (no transitions)")

                # incremental save — nothing lost on interruption
                with open(f"prospective_{phase}_PARTIAL.json", "w") as f:
                    json.dump(all_data, f)
                time.sleep(0.3)

        except KeyboardInterrupt:
            print("\nInterrupted — saving what we have")
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()
        finally:
            try:
                self.move_to(center)
            except Exception:
                pass
            self.disconnect()

        return all_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-ip", type=str, default="192.168.1.4")
    parser.add_argument("--phase", required=True, choices=["pilot", "repl", "A", "B"])
    parser.add_argument("--center", choices=["original", "current"],
                        default="original",
                        help="'original' (default): moveL to the center "
                             "recorded in the paper's dataset. "
                             "'current': use current TCP pose (original "
                             "script's behavior).")
    parser.add_argument("--resume", type=int, default=0,
                        help="skip episodes with id < this")
    args = parser.parse_args()

    if not ROBOT_AVAILABLE:
        print("Robot interface not available (pip install ur_rtde)")
        return

    config = Config(robot_ip=args.robot_ip)
    collector = ProspectiveCollector(config, center_mode=args.center)
    data = collector.collect(args.phase, args.resume)

    if data and data["episodes"]:
        data["timestamp"] = datetime.now().isoformat()
        data["n_episodes"] = len(data["episodes"])
        data["total_transitions"] = sum(e["n_transitions"] for e in data["episodes"])
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"ii_mbrl_prospective_{args.phase}_{stamp}.json"
        with open(fname, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nSaved: {fname}")
        print(f"   Episodes: {data['n_episodes']}")
        print(f"   Transitions: {data['total_transitions']}")
    else:
        print("\nNo data collected")


if __name__ == "__main__":
    main()
