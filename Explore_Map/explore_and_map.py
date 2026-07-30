"""
explore_and_map.py
=====================
Build_Map(사람이 위치를 옮겨가며 스캔 찍기)를 대신해서, 사용자가 초기 위치에만 놓아주면
차가 혼자 돌아다니며 라이다로 지도를 만들고(자율 SLAM), 더 갈 곳이 없어지면 자동으로
초기 위치(원점)까지 돌아오는 스크립트입니다.

[추가 기능 - 2026-07-30]
- M 키: 수동/자율 제어 모드 전환. 수동 모드에서 화살표 키로 RC카 직접 조향·속도 제어.
  (↑/↓: 속도 +/-10%, ←/→: 조향 +/-5도, 스페이스: 즉시 정지)
  Linux/Raspberry Pi 전용 - tty/termios 필요. 없으면 자율 모드만 사용.
- 비상 저장: SIGTERM, 미처리 예외 등 어떤 종료 방식이든 그때까지 만든 맵을 저장.
  매 사이클 최신 맵 상태를 _g_emergency에 보관하고, atexit/signal 핸들러에서 flush.
- 실시간 라이다 시각화: LiveMapView가 지도(좌) + 라이다 극좌표 스캔(우) 2패널로 표시.
  빨강=500mm 이내, 주황=2000mm 이내, 초록=그 이상. 지도에도 스캔 포인트 겹쳐 표시.

[동작 원리]
1. 최초 위치를 map 좌표계의 원점(0,0,0)으로 고정 (build_map.py의 pos1=원점 관례와 동일)
2. 매 사이클: 라이다 한 바퀴 스캔 -> 지금까지 쌓은 점군에 ICP로 대조해서 현재 위치 추정
3. 이번 스캔으로 3상태 grid(미탐색 UNKNOWN=-1 / 빈공간 FREE=0 / 장애물 OCCUPIED=1)를 갱신
4. "빈공간이면서 미탐색 영역과 맞닿은 셀"(프론티어)을 찾아서 가장 가깝고 갈 수 있는 곳으로 A*
   경로를 잡고 Pure Pursuit로 조향각 계산 -> Drive(Steer/Throttle)에 명령 발행
5. 탐색 종료 조건 (둘 중 하나라도 해당하면 종료):
   a) 더 이상 갈 프론티어가 없거나(전부 탐색 완료), 남은 프론티어가 전부 경로가 막혀있을 때
   b) 전/후/좌/우 네 방향이 전부 확인된 장애물(OCCUPIED)로 막혀 물리적으로 못 움직일 때
6. 종료되면 지금까지 쌓은 지도를 build_map.py와 같은 형식으로 저장 -> 원점까지 복귀

[사용법]
    python3 explore_and_map.py --out ./map_output
    python3 explore_and_map.py --out ./map_output --no_live_view   # 헤드리스 환경용
"""

import os
import sys
import csv
import json
import time
import signal
import struct
import heapq
import argparse
import threading
import traceback
import numpy as np
import pandas as pd
import matplotlib
try:
    matplotlib.use("TkAgg")   # 실시간 시각화용 인터랙티브 백엔드
except Exception:
    matplotlib.use("Agg")     # 디스플레이 없는 환경(헤드리스 SSH 등)
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation, label

# 키보드 수동 제어 - Linux/Raspberry Pi 전용 (tty/termios/select)
try:
    import tty, termios
    import select as _select_mod
    _KEYBOARD_AVAILABLE = True
except ImportError:
    _KEYBOARD_AVAILABLE = False

# ----------------------------
# 상수
# ----------------------------
ICP_MAX_ITER = 40
ICP_TOLERANCE = 1e-5
ICP_MAX_CORRESPONDENCE_DIST = 300.0  # mm

MIN_RANGE_MM = 150
MAX_RANGE_MM = 8000

GRID_RESOLUTION_MM = 50
GRID_HALF_SIZE_MM = 8000  # 원점 기준 사방 8m (16m x 16m)

MAP_ICP_DOWNSAMPLE = 20000

NARROW_POS_OFFSETS_MM = (-150.0, 0.0, 150.0)
NARROW_ANGLE_SPREAD_DEG = 15.0
RELOCALIZE_ERROR_THRESHOLD_MM = 150.0
WIDE_POS_OFFSETS_MM = (-450.0, -300.0, -150.0, 0.0, 150.0, 300.0, 450.0)
WIDE_ANGLE_STEP_DEG = 30

GLOBAL_RELOCALIZE_AFTER_CONSECUTIVE_LOST = 3
GLOBAL_ANGLE_STEP_DEG = 45
LOCALIZATION_LOST_ERROR_THRESHOLD_MM = 250.0

INFLATE_CELLS = 2
FRONTIER_MIN_CLUSTER_CELLS = 3
MAX_EXPLORE_CYCLES = 300

WHEELBASE_MM = 150.0
LOOKAHEAD_MM = 400.0
MAX_STEERING_DEG = 30.0
FULL_SPEED_PERCENT = 100.0

EXPLORE_MAX_STEERING_DEG = MAX_STEERING_DEG
CRUISE_SPEED_PERCENT_EXPLORE = FULL_SPEED_PERCENT

MIN_MOVING_SPEED_PERCENT = 60.0


def apply_min_moving_floor(speed_percent):
    if speed_percent <= 0.0:
        return 0.0
    return max(MIN_MOVING_SPEED_PERCENT, min(speed_percent, FULL_SPEED_PERCENT))


STALL_CHECK_WINDOW_S = 5.0
STALL_DISPLACEMENT_MM = 50.0
STALL_REVERSE_SPEED_PERCENT = -MIN_MOVING_SPEED_PERCENT
STALL_REVERSE_DURATION_S = 1.2
STALL_AVOID_RADIUS_MM = 400.0


class StallDetector:
    def __init__(self, window_s=STALL_CHECK_WINDOW_S, min_displacement_mm=STALL_DISPLACEMENT_MM):
        self.window_s = window_s
        self.min_displacement_mm = min_displacement_mm
        self.history = []

    def reset(self):
        self.history.clear()

    def update(self, t, x, y):
        self.history.append((t, x, y))
        while len(self.history) >= 2 and (t - self.history[1][0]) >= self.window_s:
            self.history.pop(0)

    def is_stalled(self, t):
        if not self.history:
            return False
        t0, x0, y0 = self.history[0]
        if (t - t0) < self.window_s:
            return False
        _, x1, y1 = self.history[-1]
        return bool(np.hypot(x1 - x0, y1 - y0) < self.min_displacement_mm)


EMERGENCY_STOP_DIST_MM = 80.0
RETURN_HOME_TOLERANCE_MM = 200.0

MIN_CLOSING_SPEED_FOR_PREDICTION_MM_S = 200.0
PREDICTIVE_STOP_TTC_S = 1.0

BOXED_IN_CHECK_DIST_MM = 150.0

TESTING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_DIR = os.path.join(TESTING_DIR, "state")
SPEED_STATE_FILE = os.path.join(STATE_DIR, "speed_command.json")
LIDAR_STEERING_FILE = os.path.join(STATE_DIR, "lidar_steering.json")


# ----------------------------
# 전역 비상 저장 상태
# 크래시/SIGTERM 등 어떤 종료 방식이든 그때까지 만든 맵을 저장하기 위해
# 매 사이클 최신 상태를 보관해두고, atexit 및 signal 핸들러에서 flush한다.
# ----------------------------
_g_emergency: dict = {
    "map_points": None,
    "grid": None,
    "origin": None,
    "resolution": None,
    "out_dir": None,
    "cmd_log": None,
}


def _emergency_export(label="비상"):
    """어떤 이유로든 프로세스가 종료될 때 호출해서 현재까지 만든 맵을 강제 저장한다."""
    st = _g_emergency
    if st["out_dir"] is None or st["map_points"] is None or len(st["map_points"]) == 0:
        return
    print(f"\n[{label}] 지금까지 만든 맵을 저장합니다 ({st['out_dir']})...")
    try:
        export_map(st["out_dir"], st["map_points"], st["grid"], st["origin"], st["resolution"])
    except Exception as exc:
        print(f"[{label}] 맵 저장 실패: {exc}")
    if st["cmd_log"] is not None:
        try:
            st["cmd_log"].close()
        except Exception:
            pass
        st["cmd_log"] = None


def _sigterm_handler(signum, frame):
    print(f"\n[SIGTERM] 프로세스 종료 신호 수신 - 맵 저장 시도")
    _emergency_export("SIGTERM")
    sys.exit(128 + signum)


# ----------------------------
# 실시간 라이다(LD06) 읽기
# ----------------------------
def parse_ld06_packet(data):
    if data[0] != 0x54 or data[1] != 0x2C:
        return None
    speed = struct.unpack('<H', data[2:4])[0] / 100.0
    start_angle = struct.unpack('<H', data[4:6])[0] / 100.0
    points = []
    for i in range(12):
        offset = 6 + i * 3
        distance = struct.unpack('<H', data[offset:offset+2])[0]
        intensity = data[offset+2]
        points.append((distance, intensity))
    end_angle = struct.unpack('<H', data[42:44])[0] / 100.0
    timestamp = struct.unpack('<H', data[44:46])[0]
    return {"speed": speed, "start_angle": start_angle, "end_angle": end_angle,
            "points": points, "timestamp": timestamp}


def ld06_point_angles(start_angle, end_angle, n_points):
    diff = end_angle - start_angle
    if diff < 0:
        diff += 360.0
    step = diff / (n_points - 1) if n_points > 1 else 0.0
    return [(start_angle + step * i) % 360.0 for i in range(n_points)]


def open_lidar():
    import serial
    ser = serial.Serial(port='/dev/ttyUSB0', baudrate=230400, timeout=1)
    return ser


def close_lidar(ser):
    ser.close()


def sync_to_ld06_header(ser):
    prev = None
    while True:
        b = ser.read(1)
        if len(b) != 1:
            return False
        cur = b[0]
        if prev == 0x54 and cur == 0x2C:
            return True
        prev = cur


def read_one_rotation(ser, min_points=60, max_wait_s=3.0):
    points = []
    prev_start_angle = None
    t0 = time.time()
    while True:
        if time.time() - t0 > max_wait_s:
            break
        if not sync_to_ld06_header(ser):
            continue
        rest = ser.read(45)
        if len(rest) != 45:
            continue
        raw = bytes([0x54, 0x2C]) + rest
        result = parse_ld06_packet(raw)
        if result is None:
            continue
        angles = ld06_point_angles(result["start_angle"], result["end_angle"], len(result["points"]))
        for angle_deg, (distance, _intensity) in zip(angles, result["points"]):
            points.append((angle_deg, distance))
        if prev_start_angle is not None and result["start_angle"] < prev_start_angle and len(points) >= min_points:
            break
        prev_start_angle = result["start_angle"]
    return points


def polar_to_xy(angle_deg, dist_mm):
    angle_rad = np.deg2rad(angle_deg)
    valid = (dist_mm > MIN_RANGE_MM) & (dist_mm < MAX_RANGE_MM)
    angle_rad, dist_mm = angle_rad[valid], dist_mm[valid]
    x = dist_mm * np.cos(angle_rad)
    y = dist_mm * np.sin(angle_rad)
    return np.stack([x, y], axis=1)


def scan_points_to_xy(points):
    if not points:
        return np.empty((0, 2))
    arr = np.array(points, dtype=float)
    return polar_to_xy(arr[:, 0], arr[:, 1])


def compute_min_obstacle_dist_mm(scan_xy):
    return float(np.min(np.hypot(scan_xy[:, 0], scan_xy[:, 1]))) if len(scan_xy) else float("inf")


def predict_closing_stop(dist_mm, prev_dist_mm, dt_s):
    if prev_dist_mm is None or dt_s <= 0 or not np.isfinite(prev_dist_mm) or not np.isfinite(dist_mm):
        return False, 0.0
    closing_speed_mm_s = (prev_dist_mm - dist_mm) / dt_s
    if closing_speed_mm_s < MIN_CLOSING_SPEED_FOR_PREDICTION_MM_S:
        return False, closing_speed_mm_s
    time_to_collision_s = dist_mm / closing_speed_mm_s
    return time_to_collision_s < PREDICTIVE_STOP_TTC_S, closing_speed_mm_s


def downsample_points(points, max_points):
    if len(points) <= max_points:
        return points
    idx = np.random.choice(len(points), max_points, replace=False)
    return points[idx]


def transform_points(points, x, y, theta_deg):
    th = np.deg2rad(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (R @ points.T).T + np.array([x, y])


# ----------------------------
# ICP
# ----------------------------
def best_fit_transform(A, B):
    centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
    AA, BB = A - centroid_A, B - centroid_B
    H = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = centroid_B - R @ centroid_A
    return R, t


def icp(source, target, max_iterations=ICP_MAX_ITER, tolerance=ICP_TOLERANCE,
        max_corr_dist=ICP_MAX_CORRESPONDENCE_DIST, init_guess=None, target_tree=None):
    src = source.copy()
    R_total, t_total = np.eye(2), np.zeros(2)

    if init_guess is not None:
        dx, dy, dtheta_deg = init_guess
        th = np.deg2rad(dtheta_deg)
        R0 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        t0 = np.array([dx, dy])
        src = (R0 @ src.T).T + t0
        R_total, t_total = R0, t0

    tree = target_tree if target_tree is not None else cKDTree(target)
    prev_error, mean_error = None, None
    coarse_start = max_corr_dist * 4
    for i in range(max_iterations):
        progress = i / max(1, max_iterations - 1)
        current_max_corr = coarse_start + (max_corr_dist - coarse_start) * min(1.0, progress * 2)

        distances, indices = tree.query(src)
        mask = distances < current_max_corr
        if mask.sum() < 10:
            return src, R_total, t_total, 1e9

        R, t = best_fit_transform(src[mask], target[indices[mask]])
        src = (R @ src.T).T + t
        R_total = R @ R_total
        t_total = R @ t_total + t

        fine_mask = distances < max_corr_dist
        mean_error = np.mean(distances[fine_mask]) if fine_mask.sum() >= 10 else np.mean(distances[mask])
        if prev_error is not None and abs(prev_error - mean_error) < tolerance and progress >= 0.5:
            break
        prev_error = mean_error

    return src, R_total, t_total, mean_error


def localize(current_scan, target_map, pos_candidates=None, angle_step=30, angle_candidates=None):
    if pos_candidates is None:
        min_x, max_x = target_map[:, 0].min(), target_map[:, 0].max()
        min_y, max_y = target_map[:, 1].min(), target_map[:, 1].max()
        xs = np.linspace(min_x, max_x, 5)
        ys = np.linspace(min_y, max_y, 5)
        pos_candidates = [(x, y) for x in xs for y in ys]
    if angle_candidates is None:
        angle_candidates = list(range(0, 360, angle_step))
    target_tree = cKDTree(target_map)
    best = None
    for px, py in pos_candidates:
        for theta0 in angle_candidates:
            _, R, t, err = icp(current_scan, target_map, init_guess=(px, py, theta0), target_tree=target_tree)
            theta = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
            if best is None or err < best[0]:
                best = (err, t[0], t[1], theta)
    err, x, y, theta = best
    return x, y, theta, err


def match_scan_to_map_warmstart(current_scan, map_points_icp, prev_pose):
    px, py, ptheta = prev_pose
    narrow_pos = [(px + dx, py + dy) for dx in NARROW_POS_OFFSETS_MM for dy in NARROW_POS_OFFSETS_MM]
    narrow_angles = [(ptheta + d) % 360 for d in (-NARROW_ANGLE_SPREAD_DEG, 0.0, NARROW_ANGLE_SPREAD_DEG)]
    x, y, theta, err = localize(current_scan, map_points_icp, narrow_pos, angle_candidates=narrow_angles)
    if err <= RELOCALIZE_ERROR_THRESHOLD_MM:
        return x, y, theta, err, "narrow"

    print("  [재탐색] 좁은 범위 탐색 실패 -> 더 넓은 범위로 재탐색")
    wide_pos = [(px + dx, py + dy) for dx in WIDE_POS_OFFSETS_MM for dy in WIDE_POS_OFFSETS_MM]
    x, y, theta, err = localize(current_scan, map_points_icp, wide_pos, angle_step=WIDE_ANGLE_STEP_DEG)
    return x, y, theta, err, "wide"


def localize_with_recovery(current_scan, map_points_icp, prev_pose, consecutive_lost):
    x, y, theta, err, mode = match_scan_to_map_warmstart(current_scan, map_points_icp, prev_pose)

    if err > RELOCALIZE_ERROR_THRESHOLD_MM:
        consecutive_lost += 1
        if consecutive_lost >= GLOBAL_RELOCALIZE_AFTER_CONSECUTIVE_LOST:
            print(f"  [전역 재탐색] {consecutive_lost}회 연속 실패 - 맵 전체를 다시 뒤집니다.")
            x, y, theta, err = localize(current_scan, map_points_icp, pos_candidates=None,
                                         angle_step=GLOBAL_ANGLE_STEP_DEG)
            mode = "global"
    else:
        consecutive_lost = 0

    if err <= RELOCALIZE_ERROR_THRESHOLD_MM:
        consecutive_lost = 0

    trustworthy = err <= LOCALIZATION_LOST_ERROR_THRESHOLD_MM
    return x, y, theta, err, mode, consecutive_lost, trustworthy


# ----------------------------
# 격자 변환
# ----------------------------
def world_to_grid(x_mm, y_mm, origin, resolution):
    col = int((x_mm - origin[0]) / resolution)
    row = int((y_mm - origin[1]) / resolution)
    return row, col


def grid_to_world(row, col, origin, resolution):
    x_mm = col * resolution + origin[0]
    y_mm = row * resolution + origin[1]
    return x_mm, y_mm


def inflate_obstacles(grid, inflate_cells=2):
    return binary_dilation(grid, iterations=inflate_cells).astype(np.uint8)


# ----------------------------
# 3상태 grid: UNKNOWN=-1, FREE=0, OCCUPIED=1
# ----------------------------
def init_explore_grid():
    size = int(2 * GRID_HALF_SIZE_MM / GRID_RESOLUTION_MM) + 1
    grid = np.full((size, size), -1, dtype=np.int8)
    origin = (-GRID_HALF_SIZE_MM, -GRID_HALF_SIZE_MM)
    return grid, origin, GRID_RESOLUTION_MM


def raytrace_update(grid, origin, resolution, robot_xy, scan_world_xy):
    h, w = grid.shape
    rx, ry = robot_xy
    for ex, ey in scan_world_xy:
        dist = np.hypot(ex - rx, ey - ry)
        steps = max(2, int(dist / (resolution / 2)))
        for i in range(steps):
            t = i / steps
            x = rx + (ex - rx) * t
            y = ry + (ey - ry) * t
            row, col = world_to_grid(x, y, origin, resolution)
            if 0 <= row < h and 0 <= col < w and grid[row, col] != 1:
                grid[row, col] = 0
        row, col = world_to_grid(ex, ey, origin, resolution)
        if 0 <= row < h and 0 <= col < w:
            grid[row, col] = 1

    close_free_gaps(grid)


def close_free_gaps(grid):
    from scipy.ndimage import binary_closing
    free_mask = grid == 0
    closed = binary_closing(free_mask, structure=np.ones((3, 3)), iterations=1)
    grid[(grid == -1) & closed] = 0


def to_binary_obstacle_grid(grid):
    return np.where(grid == 0, 0, 1).astype(np.uint8)


def build_planning_grid(grid, inflate_cells=INFLATE_CELLS):
    inflated_occupied = binary_dilation(grid == 1, iterations=inflate_cells)
    unknown = grid == -1
    return (inflated_occupied | unknown).astype(np.uint8)


# ----------------------------
# 이동 가능 여부 판정
# ----------------------------
def is_boxed_in(grid, origin, resolution, x, y, theta_deg, check_dist_mm=BOXED_IN_CHECK_DIST_MM):
    h, w = grid.shape
    theta = np.deg2rad(theta_deg)
    directions = (
        (np.cos(theta), np.sin(theta)),
        (-np.cos(theta), -np.sin(theta)),
        (-np.sin(theta), np.cos(theta)),
        (np.sin(theta), -np.cos(theta)),
    )
    for dx, dy in directions:
        nx, ny = x + dx * check_dist_mm, y + dy * check_dist_mm
        row, col = world_to_grid(nx, ny, origin, resolution)
        if not (0 <= row < h and 0 <= col < w) or grid[row, col] != 1:
            return False
    return True


# ----------------------------
# 프론티어 탐색
# ----------------------------
def find_frontier_mask(grid):
    free_mask = grid == 0
    unknown_mask = grid == -1
    unknown_dilated = binary_dilation(unknown_mask, iterations=1)
    return free_mask & unknown_dilated


def cluster_frontiers(frontier_mask, min_cluster_cells=FRONTIER_MIN_CLUSTER_CELLS):
    labeled, n = label(frontier_mask)
    reps = []
    for i in range(1, n + 1):
        cells = np.argwhere(labeled == i)
        if len(cells) < min_cluster_cells:
            continue
        centroid = cells.mean(axis=0)
        d = np.hypot(cells[:, 0] - centroid[0], cells[:, 1] - centroid[1])
        nearest = cells[np.argmin(d)]
        reps.append((int(nearest[0]), int(nearest[1])))
    return reps


def find_nearby_passable_cell(inflated_obstacle_grid, row, col, max_radius=4):
    h, w = inflated_obstacle_grid.shape
    if 0 <= row < h and 0 <= col < w and inflated_obstacle_grid[row, col] == 0:
        return row, col
    for radius in range(1, max_radius + 1):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if max(abs(dr), abs(dc)) != radius:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < h and 0 <= nc < w and inflated_obstacle_grid[nr, nc] == 0:
                    return nr, nc
    return None


def choose_frontier_goal(grid, robot_xy, origin, resolution, inflated_obstacle_grid,
                          avoid_points=None, avoid_radius_mm=0.0):
    frontier_mask = find_frontier_mask(grid)
    clusters = cluster_frontiers(frontier_mask)
    if not clusters:
        return None, "no_frontier"

    rx, ry = robot_xy

    def dist_key(rc):
        wx, wy = grid_to_world(rc[0], rc[1], origin, resolution)
        return np.hypot(wx - rx, wy - ry)

    clusters.sort(key=dist_key)
    start_rc = world_to_grid(rx, ry, origin, resolution)

    for row, col in clusters:
        wx, wy = grid_to_world(row, col, origin, resolution)
        if avoid_points and any(np.hypot(wx - ax, wy - ay) <= avoid_radius_mm for ax, ay in avoid_points):
            continue
        goal_cell = find_nearby_passable_cell(inflated_obstacle_grid, row, col)
        if goal_cell is None:
            continue
        if astar(inflated_obstacle_grid, start_rc, goal_cell) is not None:
            return grid_to_world(goal_cell[0], goal_cell[1], origin, resolution), "ok"

    return None, "unreachable"


# ----------------------------
# 경로 -> 조향
# ----------------------------
def pure_pursuit_steering(path_world, x, y, theta_deg, lookahead_mm=LOOKAHEAD_MM,
                           wheelbase_mm=WHEELBASE_MM, max_steering_deg=MAX_STEERING_DEG):
    path = np.asarray(path_world, dtype=float)
    if len(path) == 0:
        return 0.0
    dists = np.hypot(path[:, 0] - x, path[:, 1] - y)
    ahead_idx = np.where(dists >= lookahead_mm)[0]
    target = path[ahead_idx[0]] if len(ahead_idx) else path[-1]

    target_heading_deg = np.degrees(np.arctan2(target[1] - y, target[0] - x))
    alpha_deg = (target_heading_deg - theta_deg + 180) % 360 - 180
    alpha = np.deg2rad(alpha_deg)

    actual_lookahead = max(1.0, np.hypot(target[0] - x, target[1] - y))
    curvature = 2.0 * np.sin(alpha) / actual_lookahead
    steering_deg = np.degrees(np.arctan(wheelbase_mm * curvature))
    return max(-max_steering_deg, min(max_steering_deg, steering_deg))


CURVE_SPEED_MIN_FACTOR = 0.5


def curvature_speed_factor(steering_deg, max_steering_deg=EXPLORE_MAX_STEERING_DEG):
    ratio = min(1.0, abs(steering_deg) / max_steering_deg)
    return 1.0 - ratio * (1.0 - CURVE_SPEED_MIN_FACTOR)


def astar(grid, start, goal):
    h, w = grid.shape
    if not (0 <= start[0] < h and 0 <= start[1] < w and 0 <= goal[0] < h and 0 <= goal[1] < w):
        return None
    if grid[start] == 1 or grid[goal] == 1:
        return None

    def heuristic(a, b):
        return np.hypot(a[0]-b[0], a[1]-b[1])

    neighbors = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    open_set = [(0, start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]

        for dr, dc in neighbors:
            nr, nc = current[0]+dr, current[1]+dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            if grid[nr, nc] == 1:
                continue
            step_cost = np.hypot(dr, dc)
            tentative_g = g_score[current] + step_cost
            if (nr, nc) not in g_score or tentative_g < g_score[(nr, nc)]:
                g_score[(nr, nc)] = tentative_g
                f = tentative_g + heuristic((nr, nc), goal)
                heapq.heappush(open_set, (f, (nr, nc)))
                came_from[(nr, nc)] = current
    return None


# ----------------------------
# Drive 명령 발행
# ----------------------------
def publish_speed_command(speed_percent, min_obstacle_dist_mm, goal_reached=False):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp_path = SPEED_STATE_FILE + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({
            "speed_percent": speed_percent,
            "min_obstacle_dist_mm": min_obstacle_dist_mm,
            "goal_reached": goal_reached,
            "timestamp": time.time(),
        }, f)
    os.replace(tmp_path, SPEED_STATE_FILE)


def publish_lidar_steering(angle_deg):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp_path = LIDAR_STEERING_FILE + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({"angle_deg": angle_deg, "timestamp": time.time()}, f)
    os.replace(tmp_path, LIDAR_STEERING_FILE)


# ----------------------------
# 맵 내보내기
# ----------------------------
def export_map(out_dir, map_points, grid, origin, resolution):
    os.makedirs(out_dir, exist_ok=True)
    export_grid = to_binary_obstacle_grid(grid)

    pd.DataFrame(map_points, columns=["x_mm", "y_mm"]).to_csv(
        os.path.join(out_dir, "map_points.csv"), index=False)
    np.save(os.path.join(out_dir, "map_occupancy_grid.npy"), export_grid)
    pd.DataFrame([{
        "origin_x_mm": origin[0], "origin_y_mm": origin[1],
        "resolution_mm": resolution, "width": export_grid.shape[1], "height": export_grid.shape[0],
    }]).to_csv(os.path.join(out_dir, "map_grid_meta.csv"), index=False)

    png_saved = False
    try:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(export_grid, cmap="gray_r", origin="upper")
        ax.set_title("Explore_Map result (unknown -> obstacle)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "map_result.png"), dpi=150)
        plt.close(fig)
        png_saved = True
    except Exception as e:
        print(f"  [안내] map_result.png 저장 실패({e}) - 맵 데이터 파일은 정상 저장됐습니다.")

    saved = "map_points.csv, map_occupancy_grid.npy, map_grid_meta.csv" + (", map_result.png" if png_saved else "")
    print(f"  맵 저장 완료: {out_dir} ({saved})")


# ----------------------------
# 명령 기록 CSV
# ----------------------------
class CommandLog:
    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "command_log.csv")
        self._f = open(self.path, "w", newline="")
        self._writer = csv.writer(self._f)
        self._writer.writerow(["timestamp", "phase", "cycle", "x_mm", "y_mm", "theta_deg",
                                "localize_mode", "localize_err_mm", "steering_deg",
                                "speed_percent", "min_obstacle_dist_mm", "note"])
        self._f.flush()

    def log(self, phase, cycle, x, y, theta, mode, err, steering_deg, speed_percent,
            min_obstacle_dist_mm, note=""):
        self._writer.writerow([time.time(), phase, cycle, x, y, theta, mode, err,
                                steering_deg, speed_percent, min_obstacle_dist_mm, note])
        self._f.flush()  # Ctrl+C/SIGTERM 등 비정상 종료에도 기록이 남도록 매번 flush

    def close(self):
        self._f.close()


class _NullCommandLog:
    def log(self, *args, **kwargs):
        pass

    def close(self):
        pass


NULL_COMMAND_LOG = _NullCommandLog()


# ----------------------------
# 키보드 수동 제어 핸들러
# M키: 수동/자율 전환. 수동 모드에서 화살표 키로 조향(←→)·속도(↑↓). 스페이스: 즉시 정지.
# Linux/Raspberry Pi 전용 - tty/termios가 없으면 자동으로 비활성화.
# ----------------------------
class KeyboardHandler:
    STEERING_STEP = 5.0   # 화살표 한 번에 조향각 변화 (도)
    SPEED_STEP = 10.0     # 화살표 한 번에 속도 변화 (%)

    def __init__(self):
        self.manual_mode = False
        self.manual_steering_deg = 0.0
        self.manual_speed_percent = 0.0
        self._stop_flag = threading.Event()
        self._thread = None

    def start(self):
        if not _KEYBOARD_AVAILABLE:
            print("[안내] tty/termios 없음 - 키보드 수동 제어를 사용할 수 없습니다 (자율 모드만 사용)")
            return
        self._thread = threading.Thread(target=self._reader_loop, daemon=True, name="KeyboardHandler")
        self._thread.start()
        print("[키보드] 핸들러 시작 - M: 수동/자율 전환 | ↑↓: 속도 | ←→: 조향 | Space: 정지")

    def stop(self):
        self._stop_flag.set()

    def _reader_loop(self):
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while not self._stop_flag.is_set():
                ready = _select_mod.select([sys.stdin], [], [], 0.05)[0]
                if not ready:
                    continue
                ch = sys.stdin.read(1)
                self._handle_key(ch)
        except Exception:
            pass
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:
                pass

    def _handle_key(self, ch):
        if ch in ('m', 'M'):
            self.manual_mode = not self.manual_mode
            if not self.manual_mode:
                self.manual_steering_deg = 0.0
                self.manual_speed_percent = 0.0
            label = "수동" if self.manual_mode else "자율"
            print(f"\r[모드 전환] {label} 제어 모드  "
                  f"(steering={self.manual_steering_deg:.1f}° speed={self.manual_speed_percent:.0f}%)    ",
                  flush=True)
        elif ch == ' ' and self.manual_mode:
            self.manual_speed_percent = 0.0
            self.manual_steering_deg = 0.0
            print(f"\r[수동] 즉시 정지                                    ", flush=True)
        elif ch == '\x1b':
            # ESC 시퀀스 - 화살표 키
            if _select_mod.select([sys.stdin], [], [], 0.05)[0]:
                ch2 = sys.stdin.read(1)
                if ch2 == '[' and _select_mod.select([sys.stdin], [], [], 0.05)[0]:
                    ch3 = sys.stdin.read(1)
                    self._handle_arrow(ch3)

    def _handle_arrow(self, ch3):
        if not self.manual_mode:
            return
        if ch3 == 'A':   # ↑: 전진 증가
            self.manual_speed_percent = min(FULL_SPEED_PERCENT,
                                             self.manual_speed_percent + self.SPEED_STEP)
        elif ch3 == 'B': # ↓: 후진 또는 전진 감속
            self.manual_speed_percent = max(-FULL_SPEED_PERCENT,
                                             self.manual_speed_percent - self.SPEED_STEP)
        elif ch3 == 'C': # →: 우회전
            self.manual_steering_deg = min(MAX_STEERING_DEG,
                                            self.manual_steering_deg + self.STEERING_STEP)
        elif ch3 == 'D': # ←: 좌회전
            self.manual_steering_deg = max(-MAX_STEERING_DEG,
                                            self.manual_steering_deg - self.STEERING_STEP)
        print(f"\r[수동] steering={self.manual_steering_deg:+.1f}°  speed={self.manual_speed_percent:+.0f}%    ",
              flush=True)


# ----------------------------
# 실시간 시각화: 지도(좌) + 라이다 극좌표 스캔(우)
# ----------------------------
class LiveMapView:
    """탐색/복귀 중 2패널 matplotlib 창으로 상태를 매 사이클 갱신해서 보여준다.
    - 좌: 점유 격자(장애물/빈공간/미탐색) + 스캔 포인트 오버레이 + 이동 경로 + 현재 위치·방향 + 목표
    - 우: 실시간 라이다 극좌표 스캔 (빨강=500mm 이내, 주황=2000mm 이내, 초록=그 이상)
    """

    def __init__(self):
        plt.ion()
        self.fig = plt.figure(figsize=(14, 7))
        self.ax = self.fig.add_subplot(121)
        self.ax_lidar = self.fig.add_subplot(122, projection='polar')
        self.ax_lidar.set_theta_zero_location('N')
        self.ax_lidar.set_theta_direction(-1)
        self.ax_lidar.set_title("실시간 라이다 스캔")
        self.path_history = []

    def update(self, grid, origin, resolution, pose, goal_xy=None, title="",
               scan_world_xy=None, scan_polar=None):
        x, y, theta = pose
        self.path_history.append((x, y))

        # --- 좌: 점유 격자 지도 ---
        self.ax.clear()
        display_grid = np.where(grid == -1, 0.5, np.where(grid == 1, 1.0, 0.0))
        h, w = grid.shape
        extent = [origin[0], origin[0] + w * resolution, origin[1] + h * resolution, origin[1]]
        self.ax.imshow(display_grid, cmap="gray_r", vmin=0, vmax=1, extent=extent, origin="upper")

        # 스캔 포인트 오버레이 (실제 라이다가 이번에 본 장애물)
        if scan_world_xy is not None and len(scan_world_xy) > 0:
            self.ax.scatter(scan_world_xy[:, 0], scan_world_xy[:, 1],
                            s=1, c='lime', alpha=0.6, zorder=3, label="라이다 스캔")

        if len(self.path_history) > 1:
            px, py = zip(*self.path_history)
            self.ax.plot(px, py, "-", color="dodgerblue", linewidth=1.5, label="이동 경로")

        self.ax.plot(x, y, "o", color="red", markersize=8, zorder=4, label="현재 위치")
        heading_len = 200.0
        hx = x + heading_len * np.cos(np.deg2rad(theta))
        hy = y + heading_len * np.sin(np.deg2rad(theta))
        self.ax.annotate("", xy=(hx, hy), xytext=(x, y),
                          arrowprops=dict(arrowstyle="->", color="red"))

        if goal_xy is not None:
            self.ax.plot(goal_xy[0], goal_xy[1], "*", color="lime", markersize=14, zorder=4, label="목표")

        self.ax.plot(0, 0, "s", color="orange", markersize=8, label="원점")
        self.ax.set_title(title)
        self.ax.legend(loc="upper right", fontsize=8)
        self.ax.set_aspect("equal")

        # --- 우: 라이다 극좌표 실시간 스캔 ---
        self.ax_lidar.clear()
        self.ax_lidar.set_theta_zero_location('N')
        self.ax_lidar.set_theta_direction(-1)
        if scan_polar is not None and len(scan_polar) > 0:
            arr = np.array(scan_polar, dtype=float)
            angles_deg = arr[:, 0]
            dists = arr[:, 1]
            valid = (dists > MIN_RANGE_MM) & (dists < MAX_RANGE_MM)
            if valid.any():
                va = np.deg2rad(angles_deg[valid])
                vd = dists[valid]
                colors = np.where(vd < 500, 'red', np.where(vd < 2000, 'orange', 'green'))
                self.ax_lidar.scatter(va, vd, s=2, c=colors, alpha=0.8)
                # 위험 거리 원
                theta_ring = np.linspace(0, 2 * np.pi, 100)
                self.ax_lidar.plot(theta_ring, np.full_like(theta_ring, EMERGENCY_STOP_DIST_MM),
                                   'r--', linewidth=0.8, alpha=0.5)
            self.ax_lidar.set_rmax(min(MAX_RANGE_MM, 5000))
        self.ax_lidar.set_title("실시간 라이다 스캔\n빨강<500mm  주황<2000mm  초록=원거리")

        try:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.001)
        except Exception:
            pass

    def close(self):
        plt.ioff()
        plt.close(self.fig)


# ----------------------------
# 탐색 루프
# ----------------------------
def run_exploration(read_scan_fn, max_cycles=MAX_EXPLORE_CYCLES, live_view=None,
                     cmd_log=NULL_COMMAND_LOG, stall=None, keyboard_handler=None):
    """
    반환: (map_points, grid, origin, resolution, final_pose, interrupted)
    keyboard_handler: KeyboardHandler 인스턴스 (None이면 자율 모드만 사용)
    """
    grid, origin, resolution = init_explore_grid()
    map_points = np.empty((0, 2))
    pose = (0.0, 0.0, 0.0)
    min_obstacle_dist_mm = float("inf")
    consecutive_lost = 0
    interrupted = False
    stall = stall if stall is not None else StallDetector()
    avoid_points = []

    try:
        for cycle in range(max_cycles):
            scan_points = read_scan_fn()
            current_scan = scan_points_to_xy(scan_points)
            if len(current_scan) < 10:
                print("  스캔 포인트가 너무 적습니다. 다음 회전을 기다립니다.")
                continue

            # 빠른 반사: ICP 전에 raw 스캔만으로 즉시 장애물 체크
            fast_min_obstacle_dist_mm = compute_min_obstacle_dist_mm(current_scan)
            if fast_min_obstacle_dist_mm < EMERGENCY_STOP_DIST_MM:
                publish_speed_command(0.0, fast_min_obstacle_dist_mm, goal_reached=False)
                print(f"  [빠른 반사 정지] 장애물 {fast_min_obstacle_dist_mm:.0f}mm 이내 - 즉시 정지")
                cmd_log.log("explore", cycle, *pose, "n/a", None, None, 0.0,
                             fast_min_obstacle_dist_mm, note="fast_stop")

            if cycle == 0:
                x, y, theta, err, mode = 0.0, 0.0, 0.0, 0.0, "origin"
            else:
                map_icp_target = downsample_points(map_points, MAP_ICP_DOWNSAMPLE)
                x, y, theta, err, mode, consecutive_lost, trustworthy = localize_with_recovery(
                    current_scan, map_icp_target, pose, consecutive_lost)
                if not trustworthy:
                    print(f"  [위치추정 실패] 오차 {err:.0f}mm - 이번 사이클 정지, 맵 갱신 생략")
                    publish_speed_command(0.0, compute_min_obstacle_dist_mm(current_scan), goal_reached=False)
                    cmd_log.log("explore", cycle, *pose, mode, err, None, 0.0,
                                 compute_min_obstacle_dist_mm(current_scan), note="localization_lost")
                    continue

            pose = (x, y, theta)
            print(f"[cycle {cycle}] 위치({mode}): x={x:.0f}mm y={y:.0f}mm theta={theta:.1f}deg err={err:.1f}mm")
            stall.update(time.time(), x, y)

            scan_world = transform_points(current_scan, x, y, theta)
            map_points = np.vstack([map_points, scan_world]) if len(map_points) else scan_world
            raytrace_update(grid, origin, resolution, (x, y), scan_world)

            # 비상 저장용 전역 상태 갱신 (크래시/SIGTERM 시 여기까지 만든 맵을 저장)
            _g_emergency["map_points"] = map_points
            _g_emergency["grid"] = grid

            min_obstacle_dist_mm = compute_min_obstacle_dist_mm(current_scan)
            base_speed_percent = 0.0 if min_obstacle_dist_mm < EMERGENCY_STOP_DIST_MM else CRUISE_SPEED_PERCENT_EXPLORE

            if is_boxed_in(grid, origin, resolution, x, y, theta):
                publish_speed_command(0.0, min_obstacle_dist_mm, goal_reached=False)
                cmd_log.log("explore", cycle, x, y, theta, mode, err, None, 0.0,
                             min_obstacle_dist_mm, note="boxed_in")
                if live_view is not None:
                    live_view.update(grid, origin, resolution, pose, goal_xy=None,
                                      title=f"탐색 cycle {cycle} - 전/후/좌/우 모두 막힘, 종료",
                                      scan_world_xy=scan_world, scan_polar=scan_points)
                print("  전/후/좌/우 모두 확인된 장애물로 막혀 더 이상 움직일 수 없습니다 - 탐색 종료")
                break

            if base_speed_percent > 0.0 and stall.is_stalled(time.time()):
                print(f"  [정체 감지] 최근 {STALL_CHECK_WINDOW_S:.0f}초 동안 {STALL_DISPLACEMENT_MM:.0f}mm도 "
                      f"못 움직임 - 후진합니다.")
                publish_lidar_steering(0.0)
                publish_speed_command(STALL_REVERSE_SPEED_PERCENT, min_obstacle_dist_mm, goal_reached=False)
                cmd_log.log("explore", cycle, x, y, theta, mode, err, 0.0, STALL_REVERSE_SPEED_PERCENT,
                             min_obstacle_dist_mm, note="stall_reverse")
                if live_view is not None:
                    live_view.update(grid, origin, resolution, pose, goal_xy=None,
                                      title=f"탐색 cycle {cycle} - 정체 감지, 후진 중",
                                      scan_world_xy=scan_world, scan_polar=scan_points)
                time.sleep(STALL_REVERSE_DURATION_S)
                publish_speed_command(0.0, min_obstacle_dist_mm, goal_reached=False)
                avoid_points.append((x, y))
                stall.reset()
                continue

            # ---- 수동 제어 모드 ----
            if keyboard_handler is not None and keyboard_handler.manual_mode:
                manual_steering = keyboard_handler.manual_steering_deg
                raw_speed = keyboard_handler.manual_speed_percent
                # 수동 모드에서도 전방 장애물 안전장치 유지 (전진 명령만 차단, 후진은 허용)
                if min_obstacle_dist_mm < EMERGENCY_STOP_DIST_MM and raw_speed > 0:
                    raw_speed = 0.0
                    print(f"\r[수동-안전] 장애물 {min_obstacle_dist_mm:.0f}mm 이내 - 전진 차단   ", flush=True)
                manual_speed = 0.0 if raw_speed == 0.0 else apply_min_moving_floor(raw_speed) if raw_speed > 0 else -apply_min_moving_floor(-raw_speed)
                publish_lidar_steering(manual_steering)
                publish_speed_command(manual_speed, min_obstacle_dist_mm)
                cmd_log.log("manual", cycle, x, y, theta, mode, err,
                             manual_steering, manual_speed, min_obstacle_dist_mm, note="manual")
                if live_view is not None:
                    live_view.update(grid, origin, resolution, pose, goal_xy=None,
                                      title=f"[수동 제어] cycle {cycle}  steering={manual_steering:+.1f}°  speed={manual_speed:+.0f}%  (M: 자율 복귀)",
                                      scan_world_xy=scan_world, scan_polar=scan_points)
                continue
            # ---- 자율 제어 ----

            inflated = build_planning_grid(grid, INFLATE_CELLS)
            goal_xy, reason = choose_frontier_goal(grid, (x, y), origin, resolution, inflated,
                                                    avoid_points=avoid_points, avoid_radius_mm=STALL_AVOID_RADIUS_MM)

            if live_view is not None:
                live_view.update(grid, origin, resolution, pose, goal_xy=goal_xy,
                                  title=f"탐색 중 - cycle {cycle}",
                                  scan_world_xy=scan_world, scan_polar=scan_points)

            if goal_xy is None:
                publish_speed_command(0.0, min_obstacle_dist_mm, goal_reached=False)
                cmd_log.log("explore", cycle, x, y, theta, mode, err, None, 0.0,
                             min_obstacle_dist_mm, note=f"stop_{reason}")
                if reason == "no_frontier":
                    print("탐색 완료 - 더 갈 미지 영역이 없습니다.")
                else:
                    print("남은 미지 영역은 있지만 전부 경로가 막혀있어 탐색을 종료합니다.")
                break

            start_rc = world_to_grid(x, y, origin, resolution)
            goal_rc = world_to_grid(goal_xy[0], goal_xy[1], origin, resolution)
            path_rc = astar(inflated, start_rc, goal_rc)
            if path_rc is None:
                floored = apply_min_moving_floor(base_speed_percent)
                publish_speed_command(floored, min_obstacle_dist_mm, goal_reached=False)
                cmd_log.log("explore", cycle, x, y, theta, mode, err, None, floored,
                             min_obstacle_dist_mm, note="no_path")
                print("  이 프론티어로 가는 경로를 못 찾았습니다. 다음 사이클에 재시도합니다.")
                continue

            path_world = [grid_to_world(r, c, origin, resolution) for r, c in path_rc]
            steering_deg = pure_pursuit_steering(path_world, x, y, theta, max_steering_deg=EXPLORE_MAX_STEERING_DEG)
            publish_lidar_steering(steering_deg)

            speed_percent = apply_min_moving_floor(base_speed_percent * curvature_speed_factor(steering_deg))
            publish_speed_command(speed_percent, min_obstacle_dist_mm, goal_reached=False)
            cmd_log.log("explore", cycle, x, y, theta, mode, err, steering_deg, speed_percent,
                         min_obstacle_dist_mm)
        else:
            print(f"[안내] 최대 사이클({max_cycles}) 도달 - 탐색을 중단합니다.")

    except KeyboardInterrupt:
        interrupted = True
        print("  [중단] Ctrl+C로 탐색을 중단했습니다 - 지금까지 만든 맵을 저장합니다.")
    except Exception as e:
        interrupted = True
        print(f"  [오류] 예기치 못한 오류 발생 - 지금까지 만든 맵을 저장합니다.")
        traceback.print_exc()

    publish_speed_command(0.0, min_obstacle_dist_mm, goal_reached=False)
    return map_points, grid, origin, resolution, pose, interrupted


def return_to_origin(read_scan_fn, map_points, grid, origin, resolution, pose,
                      max_cycles=MAX_EXPLORE_CYCLES, live_view=None, cmd_log=NULL_COMMAND_LOG):
    """완성된 지도를 이용해 A*+Pure Pursuit로 원점(0,0)까지 복귀"""
    inflated = build_planning_grid(grid, INFLATE_CELLS)
    map_icp_target = downsample_points(map_points, MAP_ICP_DOWNSAMPLE)
    consecutive_lost = 0

    try:
        for cycle in range(max_cycles):
            scan_points = read_scan_fn()
            current_scan = scan_points_to_xy(scan_points)
            if len(current_scan) < 10:
                continue

            fast_min_obstacle_dist_mm = compute_min_obstacle_dist_mm(current_scan)
            if fast_min_obstacle_dist_mm < EMERGENCY_STOP_DIST_MM:
                publish_speed_command(0.0, fast_min_obstacle_dist_mm, goal_reached=False)
                print(f"  [빠른 반사 정지] 장애물 {fast_min_obstacle_dist_mm:.0f}mm 이내 - 즉시 정지")
                cmd_log.log("return", cycle, *pose, "n/a", None, None, 0.0,
                             fast_min_obstacle_dist_mm, note="fast_stop")

            x, y, theta, err, mode, consecutive_lost, trustworthy = localize_with_recovery(
                current_scan, map_icp_target, pose, consecutive_lost)
            if not trustworthy:
                print(f"  [위치추정 실패] 오차 {err:.0f}mm - 이번 사이클 정지")
                publish_speed_command(0.0, compute_min_obstacle_dist_mm(current_scan), goal_reached=False)
                cmd_log.log("return", cycle, *pose, mode, err, None, 0.0,
                             compute_min_obstacle_dist_mm(current_scan), note="localization_lost")
                continue

            pose = (x, y, theta)
            print(f"[복귀] 위치({mode}): x={x:.0f}mm y={y:.0f}mm theta={theta:.1f}deg")

            scan_world = transform_points(current_scan, x, y, theta)

            if live_view is not None:
                live_view.update(grid, origin, resolution, pose, goal_xy=(0.0, 0.0),
                                  title="원점으로 복귀 중",
                                  scan_world_xy=scan_world, scan_polar=scan_points)

            dist_to_home = np.hypot(x, y)
            if dist_to_home <= RETURN_HOME_TOLERANCE_MM:
                publish_speed_command(0.0, float("inf"), goal_reached=True)
                cmd_log.log("return", cycle, x, y, theta, mode, err, None, 0.0, float("inf"), note="arrived")
                print(f"원점 복귀 완료 (남은 거리 {dist_to_home:.0f}mm).")
                return True

            min_obstacle_dist_mm = compute_min_obstacle_dist_mm(current_scan)
            base_speed_percent = 0.0 if min_obstacle_dist_mm < EMERGENCY_STOP_DIST_MM else CRUISE_SPEED_PERCENT_EXPLORE

            if is_boxed_in(grid, origin, resolution, x, y, theta):
                publish_speed_command(0.0, min_obstacle_dist_mm, goal_reached=False)
                cmd_log.log("return", cycle, x, y, theta, mode, err, None, 0.0,
                             min_obstacle_dist_mm, note="boxed_in")
                print("  전/후/좌/우 모두 막혀 복귀를 중단합니다.")
                return False

            start_rc = world_to_grid(x, y, origin, resolution)
            goal_rc = world_to_grid(0.0, 0.0, origin, resolution)
            path_rc = astar(inflated, start_rc, goal_rc)
            if path_rc is None:
                floored = apply_min_moving_floor(base_speed_percent)
                publish_speed_command(floored, min_obstacle_dist_mm, goal_reached=False)
                cmd_log.log("return", cycle, x, y, theta, mode, err, None, floored,
                             min_obstacle_dist_mm, note="no_path")
                print("  복귀 경로를 못 찾았습니다. 다음 스캔에서 재시도합니다.")
                continue

            path_world = [grid_to_world(r, c, origin, resolution) for r, c in path_rc]
            steering_deg = pure_pursuit_steering(path_world, x, y, theta, max_steering_deg=EXPLORE_MAX_STEERING_DEG)
            publish_lidar_steering(steering_deg)

            speed_percent = apply_min_moving_floor(base_speed_percent * curvature_speed_factor(steering_deg))
            publish_speed_command(speed_percent, min_obstacle_dist_mm, goal_reached=False)
            cmd_log.log("return", cycle, x, y, theta, mode, err, steering_deg, speed_percent, min_obstacle_dist_mm)

    except KeyboardInterrupt:
        print("  [중단] Ctrl+C로 복귀를 중단했습니다.")
        publish_speed_command(0.0, float("inf"), goal_reached=False)
        return False
    except Exception as e:
        print(f"  [오류] 복귀 중 예기치 못한 오류 발생.")
        traceback.print_exc()
        publish_speed_command(0.0, float("inf"), goal_reached=False)
        return False

    print("[안내] 복귀 최대 사이클 도달 - 복귀를 완료하지 못했습니다.")
    return False


def main():
    parser = argparse.ArgumentParser(description="초기 위치만 지정하면 혼자 탐색하며 지도를 만들고 원점으로 복귀")
    parser.add_argument("--out", default="./map_output", help="완성된 맵을 저장할 폴더 (기본 ./map_output)")
    parser.add_argument("--max_cycles", type=int, default=MAX_EXPLORE_CYCLES,
                         help=f"탐색/복귀 각각의 최대 사이클 수 (기본 {MAX_EXPLORE_CYCLES})")
    parser.add_argument("--no_live_view", action="store_true",
                         help="실시간 지도/라이다 시각화 창을 띄우지 않음 (헤드리스 환경용)")
    args = parser.parse_args()

    # SIGTERM 핸들러 등록 - kill/systemd 종료 등에도 맵이 저장되도록
    signal.signal(signal.SIGTERM, _sigterm_handler)

    # 비상 저장용 전역 상태 초기화
    _g_emergency["origin"], _g_emergency["resolution"] = None, None
    _g_emergency["out_dir"] = args.out

    print("=== 실시간 라이다로 자율 탐색+매핑 시작 (Ctrl+C 종료) ===")
    print("=== M키: 수동/자율 전환 | ↑↓: 속도 | ←→: 조향 | Space: 수동정지 ===")
    ser = open_lidar()

    live_view = None
    if not args.no_live_view and matplotlib.get_backend().lower() != "agg":
        try:
            live_view = LiveMapView()
        except Exception as e:
            print(f"[안내] 실시간 시각화 창을 열지 못해({e}) 시각화 없이 진행합니다.")
    elif not args.no_live_view:
        print("[안내] 인터랙티브 디스플레이를 찾지 못해 실시간 시각화 없이 진행합니다.")

    def read_scan():
        return read_one_rotation(ser)

    keyboard_handler = KeyboardHandler()
    keyboard_handler.start()

    cmd_log = CommandLog(args.out)
    _g_emergency["cmd_log"] = cmd_log

    # 격자 초기 origin/resolution을 비상 저장 상태에 등록
    _, init_origin, init_resolution = init_explore_grid()
    _g_emergency["origin"] = init_origin
    _g_emergency["resolution"] = init_resolution

    try:
        map_points, grid, origin, resolution, pose, interrupted = run_exploration(
            read_scan, args.max_cycles, live_view=live_view,
            cmd_log=cmd_log, keyboard_handler=keyboard_handler)

        # 정상/비정상 종료 모두 맵 저장
        export_map(args.out, map_points, grid, origin, resolution)
        # 비상 저장 상태 업데이트 (export_map 후에도 최신 상태 보관)
        _g_emergency["map_points"] = map_points
        _g_emergency["grid"] = grid

        if interrupted:
            print(f"탐색이 도중에 중단되어 여기까지 만든 맵만 저장했습니다 ({args.out}) - 원점 복귀 생략")
        else:
            print("\n=== 원점으로 복귀 시작 ===")
            return_to_origin(read_scan, map_points, grid, origin, resolution, pose, args.max_cycles,
                              live_view=live_view, cmd_log=cmd_log)

    except KeyboardInterrupt:
        print("\n종료")
        # 종료 시 비상 저장 시도 (run_exploration이 이미 반환했다면 export_map이 이미 불렸을 것)
        _emergency_export("종료 시 맵 저장")
    except Exception as e:
        print(f"\n[치명 오류] {e}")
        traceback.print_exc()
        _emergency_export("치명 오류 - 맵 강제 저장")
    finally:
        keyboard_handler.stop()
        close_lidar(ser)
        if live_view is not None:
            live_view.close()
        cmd_log.close()
        print(f"명령 기록: {cmd_log.path}")


if __name__ == "__main__":
    main()
