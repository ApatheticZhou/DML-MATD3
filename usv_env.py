"""十五艇随机路径规划环境：推力／转矩动力学、随机障碍物和碰撞安全层。

简化动力学：m*u_dot = T - d1*u - d2*u²；I*r_dot = M - dr*r。
运动模型含执行器滞后；安全层是仿真中的最后一道避碰约束。
"""
from pathlib import Path

import numpy as np

# ===== 环境参数：训练与测试共用，改动后需重新训练 =====
N_USV = 15                         # 无人艇及目标数量
ENV_VERSION = 5                    # 绕行、安全层与奖励机制版本；旧权重需重新训练
OUTPUT_ROOT = Path(__file__).resolve().parent / "output"
SIDE_M = 150.0                     # 正方形海域边长，米
DT_S = 1.0                         # 智能体每次动作持续时间，秒
INTEGRATION_SUBSTEPS = 4           # 每次动作内部的物理积分及碰撞检查次数
MAX_STEPS = 250                    # 单局最大动作步数
GOAL_RADIUS_M = 1.5                # 抵达目标的判定半径，米
EDGE_MARGIN_M = 8.0               # 起点、终点离边界的最小距离
MIN_ROUTE_M = 50.0                # 单艇起点到终点的最短直线距离
MAX_ROUTE_M = 120.0               # 单艇起终点最大直线距离，米
MIN_START_SEPARATION_M = 7.0      # 不同无人艇起点间距
MIN_GOAL_SEPARATION_M = 7.0       # 不同无人艇终点间距

# 简化的纵向推进与偏航动力学参数。
MASS_KG = 80.0                     # 船体质量，千克
YAW_INERTIA_KGM2 = 35.0           # 偏航转动惯量，千克·平方米
SURGE_LINEAR_DRAG = 25.0          # 纵向线性阻力系数
SURGE_QUADRATIC_DRAG = 3.0        # 纵向二次阻力系数
YAW_DRAG = 50.0                   # 偏航阻尼系数
MAX_THRUST_N = 100.0              # 最大推力绝对值，牛
MAX_TORQUE_NM = 25.0              # 最大偏航转矩绝对值，牛·米
MAX_SPEED_MPS = 3.0               # 最大前进速度，米/秒
MAX_YAW_RATE_RADPS = 0.5          # 最大偏航角速度，弧度/秒
ACTUATOR_TIME_CONSTANT_S = 0.8   # 推进器响应时间常数，秒

# 奖励：推进、到达、避障、路径长度、操纵平滑及能耗均在 step() 中计算。
ARRIVAL_BONUS = 5.0               # 首次抵达目标的奖励
STEP_COST = 0.02                  # 每行动一步的时间惩罚
PROGRESS_SCALE_M = 10.0           # 目标距离缩短量的归一化尺度
PATH_LENGTH_WEIGHT = 0.015        # 实际航程每米的惩罚：直接约束短路径
EXCESS_PATH_WEIGHT = 0.01         # 航程超过朝目标净推进量的额外惩罚
SMOOTHNESS_WEIGHT = 0.12          # 动作变化惩罚
YAW_RATE_WEIGHT = 0.04            # 大幅转向惩罚
EFFORT_WEIGHT = 0.008             # 推力、转矩幅值惩罚
STATIC_AVOID_WEIGHT = 0.15        # 靠近静态障碍物的惩罚
DYNAMIC_AVOID_WEIGHT = 0.20       # 靠近动态障碍物的惩罚
USV_AVOID_WEIGHT = 0.25           # 靠近其他无人艇的惩罚
AVOID_INFLUENCE_M = 20.0          # 避障惩罚开始起作用的表面净距
SHIELD_INTERVENTION_COST = 0.8    # 安全层介入时的惩罚
YAW_REVERSAL_WEIGHT = 0.10        # 有意义的连续反向转舵惩罚
STALL_COST = 0.025                # 长期没有向目标或绕行航点推进时的惩罚
DETOUR_PROGRESS_WEIGHT = 0.04    # 绕行期间朝航点推进的辅助奖励
COLLISION_PENALTY = 50.0          # 若安全层失效并发生碰撞的惩罚

# 净距 = 两个物体的中心距离 - 双方半径；安全要求净距不得小于 2 米。
USV_RADIUS_M = 0.6                # 无人艇等效圆半径
SAFETY_MARGIN_M = 2.0             # 最小船体表面安全净距，米
SHIELD_MARGIN_EPS_M = 0.1         # 安全层额外数值余量，避免浮点误差
N_STATIC_OBSTACLES = 12          # 每局随机静态障碍物数量
N_DYNAMIC_OBSTACLES = 8          # 每局随机动态障碍物数量
STATIC_RADIUS_RANGE_M = (1.2, 2.2)        # 静态障碍物半径范围
DYNAMIC_RADIUS_RANGE_M = (0.8, 1.5)       # 动态障碍物半径范围
DYNAMIC_SPEED_RANGE_MPS = (0.2, 0.5)      # 动态障碍物速度范围
DYNAMIC_HALF_PATH_RANGE_M = (3.0, 7.0)   # 往返路径半长
OBSTACLE_CENTER_SEPARATION_M = 12.0       # 动态障碍物中心采样间距
N_NEAREST_HAZARDS = 10            # 每艇观测最近的危险物数
HAZARD_DISTANCE_SCALE_M = 25.0    # 相对距离观测归一化尺度
HAZARD_RADIUS_SCALE_M = 10.0      # 安全半径观测归一化尺度
STATIC_DETOUR_EXTRA_M = 2.0      # 静态障碍物绕行航点额外留距
WAYPOINT_REACHED_M = 2.5          # 绕行航点完成距离

# 海况等级：流速 m/s、风力 N、波浪纵向力 N、波浪偏航矩 N·m。
SEA_STATES = {
    "平静": {"current": 0.0, "wind": 0.0, "wave_force": 0.0, "wave_torque": 0.0},
    "轻微": {"current": 0.10, "wind": 3.0, "wave_force": 2.0, "wave_torque": 0.4},
    "中等": {"current": 0.30, "wind": 6.0, "wave_force": 5.0, "wave_torque": 1.2},
    "剧烈": {"current": 0.60, "wind": 10.0, "wave_force": 8.0, "wave_torque": 2.0},
}
SEA_STATE_SLUGS = {"平静": "calm", "轻微": "mild", "中等": "moderate", "剧烈": "severe"}
DEFAULT_SEA_STATE = "平静"          # 默认训练及测试等级
ENERGY_BASE_POWER_W = 20.0        # 未抵达前的基础耗电功率，瓦
PROPULSION_EFFICIENCY = 0.70      # 用于估算电能的推进效率
# =====================================================

BASE_OBS_DIM = 17  # 原有11维 + 船体系流速、风力和波浪扰动估计
HAZARD_FEATURES = 5  # 船体坐标系相对位置、相对速度、安全半径
OBS_DIM = BASE_OBS_DIM + N_NEAREST_HAZARDS * HAZARD_FEATURES
ACT_DIM = 2  # 归一化推力和偏航转矩，均在 [-1, 1]


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def swept_distance(relative_before, relative_after):
    """计算一个物理子步中两物体连续运动的最小中心距离。"""
    delta = relative_after - relative_before
    fraction = np.clip(-np.sum(relative_before * delta, axis=-1) /
                       np.maximum(np.sum(delta * delta, axis=-1), 1e-9), 0.0, 1.0)
    return np.linalg.norm(relative_before + fraction[..., None] * delta, axis=-1)


def point_to_paths(point, centers, directions, half_lengths):
    starts = centers - directions * half_lengths[:, None]
    ends = centers + directions * half_lengths[:, None]
    return swept_distance(point - starts, point - ends)


def segments_cross(a, b, c, d):
    """检查两条起终点直线是否相交，用于生成可通行的随机任务。"""
    first, second = b - a, d - c
    denominator = first[0] * second[1] - first[1] * second[0]
    if abs(denominator) < 1e-8:
        return False
    offset = c - a
    t = (offset[0] * second[1] - offset[1] * second[0]) / denominator
    u = (offset[0] * first[1] - offset[1] * first[0]) / denominator
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


def sea_field_at(points, time_s, current_base, wind_base, sea):
    """返回空间海况场；绘图与船舶动力学共用，波浪值为局部力幅值 N。"""
    points = np.asarray(points)
    x, y = points[..., 0], points[..., 1]
    current_scale = 1.0 + 0.25 * np.sin(2 * np.pi * (x + y) / (1.2 * SIDE_M) + 0.04 * time_s)
    wind_scale = 1.0 + 0.30 * np.cos(2 * np.pi * (x - y) / (1.4 * SIDE_M) - 0.03 * time_s)
    wave_scale = 0.70 + 0.30 * np.sin(2 * np.pi * (x + y) / SIDE_M + 0.08 * time_s)
    current = current_scale[..., None] * np.asarray(current_base)
    wind = wind_scale[..., None] * np.asarray(wind_base)
    return current, wind, sea["wave_force"] * wave_scale

class USVEnv:
    def __init__(self, seed=0, sea_state=DEFAULT_SEA_STATE):
        if sea_state not in SEA_STATES:
            raise ValueError(f"海况等级必须是 {list(SEA_STATES)}")
        self.sea_state = sea_state
        self.sea = SEA_STATES[sea_state]
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        low, high = EDGE_MARGIN_M, SIDE_M - EDGE_MARGIN_M
        self.static_centers = np.empty((N_STATIC_OBSTACLES, 2), dtype=np.float32)
        self.static_radii = self.rng.uniform(*STATIC_RADIUS_RANGE_M, N_STATIC_OBSTACLES).astype(np.float32)
        for j in range(N_STATIC_OBSTACLES):
            for _ in range(10_000):
                point = self.rng.uniform(12, SIDE_M - 12, 2).astype(np.float32)
                if j == 0 or np.all(np.linalg.norm(self.static_centers[:j] - point, axis=1)
                                    >= self.static_radii[:j] + self.static_radii[j] + 2.0):
                    self.static_centers[j] = point
                    break
            else:
                raise RuntimeError("Could not place static obstacles")

        self.dynamic_centers = np.empty((N_DYNAMIC_OBSTACLES, 2), dtype=np.float32)
        self.dynamic_directions = np.empty((N_DYNAMIC_OBSTACLES, 2), dtype=np.float32)
        self.dynamic_radii = self.rng.uniform(*DYNAMIC_RADIUS_RANGE_M,
                                              N_DYNAMIC_OBSTACLES).astype(np.float32)
        self.dynamic_speed = self.rng.uniform(*DYNAMIC_SPEED_RANGE_MPS,
                                              N_DYNAMIC_OBSTACLES).astype(np.float32)
        self.dynamic_half_lengths = self.rng.uniform(*DYNAMIC_HALF_PATH_RANGE_M,
                                                     N_DYNAMIC_OBSTACLES).astype(np.float32)
        for j in range(N_DYNAMIC_OBSTACLES):
            for _ in range(10_000):
                boundary = 8.0 + self.dynamic_half_lengths[j]
                center = self.rng.uniform(boundary, SIDE_M - boundary, 2).astype(np.float32)
                angle = self.rng.uniform(-np.pi, np.pi)
                direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
                segment_start = center - direction * self.dynamic_half_lengths[j]
                segment_end = center + direction * self.dynamic_half_lengths[j]
                static_clear = swept_distance(self.static_centers - segment_start,
                                              self.static_centers - segment_end)
                if np.any(static_clear < self.static_radii + self.dynamic_radii[j] + 2.0):
                    continue
                if j and np.any(np.linalg.norm(self.dynamic_centers[:j] - center, axis=1)
                                < OBSTACLE_CENTER_SEPARATION_M):
                    continue
                self.dynamic_centers[j] = center
                self.dynamic_directions[j] = direction
                break
            else:
                raise RuntimeError("Could not place moving obstacles")

        def sample_point(existing, separation, opposite=None, prior_routes=None):
            for _ in range(20_000):
                point = self.rng.uniform(low, high, 2).astype(np.float32)
                static_clear = np.linalg.norm(self.static_centers - point, axis=1)
                path_clear = point_to_paths(point, self.dynamic_centers,
                                            self.dynamic_directions, self.dynamic_half_lengths)
                if np.any(static_clear < self.static_radii + USV_RADIUS_M +
                          SAFETY_MARGIN_M + STATIC_DETOUR_EXTRA_M + GOAL_RADIUS_M):
                    continue
                if np.any(path_clear < self.dynamic_radii + USV_RADIUS_M +
                          SAFETY_MARGIN_M + GOAL_RADIUS_M):
                    continue
                if existing and np.min(np.linalg.norm(np.asarray(existing) - point, axis=1)) < separation:
                    continue
                if opposite is not None:
                    length = np.linalg.norm(opposite - point)
                    if not MIN_ROUTE_M <= length <= MAX_ROUTE_M:
                        continue
                    if prior_routes and any(segments_cross(opposite, point, a, b)
                                            for a, b in prior_routes):
                        continue
                return point
            raise RuntimeError("Could not sample a valid endpoint; loosen sampling constraints")

        for scene_attempt in range(10):
            starts, goals = [], []
            try:
                for _ in range(N_USV):
                    start = sample_point(starts, MIN_START_SEPARATION_M)
                    goal = sample_point(goals, MIN_GOAL_SEPARATION_M, opposite=start,
                                        prior_routes=list(zip(starts, goals)))
                    starts.append(start)
                    goals.append(goal)
                break
            except RuntimeError:
                if scene_attempt == 9:
                    raise
        starts, goals = np.asarray(starts), np.asarray(goals)
        self.starts, self.goals = starts.copy(), goals.copy()
        self.pos = starts.copy()
        self.heading = self.rng.uniform(-np.pi, np.pi, N_USV)
        self.speed = np.zeros(N_USV, dtype=np.float32)
        self.yaw_rate = np.zeros(N_USV, dtype=np.float32)
        self.actuator = np.zeros((N_USV, ACT_DIM), dtype=np.float32)
        self.arrived = np.zeros(N_USV, dtype=bool)
        self.detour_index = np.full(N_USV, -1, dtype=np.int32)
        self.detour_waypoint = np.zeros((N_USV, 2), dtype=np.float32)
        self.best_distance = np.linalg.norm(goals - starts, axis=1)
        self.stall_steps = np.zeros(N_USV, dtype=np.int32)
        initial_progress = self.rng.uniform(-1, 1, N_DYNAMIC_OBSTACLES) * self.dynamic_half_lengths
        signs = self.rng.choice([-1.0, 1.0], N_DYNAMIC_OBSTACLES)
        self.dynamic_pos = (self.dynamic_centers +
                            self.dynamic_directions * initial_progress[:, None]).astype(np.float32)
        self.dynamic_vel = (self.dynamic_directions * (self.dynamic_speed * signs)[:, None]).astype(np.float32)
        self.shield_interventions = np.zeros(N_USV, dtype=np.int32)
        self.collision_events = {"usv_usv": 0, "usv_static": 0, "usv_dynamic": 0}
        self.min_clearance_m = np.inf
        self.min_clearance_by_usv_m = np.full(N_USV, np.inf, dtype=np.float64)
        self.travel_distance_m = np.zeros(N_USV, dtype=np.float64)
        self.travel_time_s = np.zeros(N_USV, dtype=np.float64)
        self.energy_j = np.zeros(N_USV, dtype=np.float64)
        self.sim_time_s = 0.0
        current_angle, wind_angle = self.rng.uniform(-np.pi, np.pi, 2)
        self.current_base = self.sea["current"] * np.array(
            [np.cos(current_angle), np.sin(current_angle)], dtype=np.float32)
        self.wind_vector = self.sea["wind"] * np.array(
            [np.cos(wind_angle), np.sin(wind_angle)], dtype=np.float32)
        self.wave_phase = self.rng.uniform(-np.pi, np.pi, N_USV)
        self.wave_frequency = self.rng.uniform(0.5, 1.2, N_USV)
        self.steps = 0
        return self.observe()

    def _navigation_target(self, i):
        if self.detour_index[i] >= 0:
            # 航点应落在障碍物的远侧；到达后只有直达目标的线段已畅通才清除。
            clear_to_goal = swept_distance(
                self.static_centers - self.pos[i],
                self.static_centers - self.goals[i]) - self.static_radii - USV_RADIUS_M
            if clear_to_goal[self.detour_index[i]] > SAFETY_MARGIN_M + STATIC_DETOUR_EXTRA_M + 0.5:
                self.detour_index[i] = -1
            else:
                return self.detour_waypoint[i]
        route = self.goals[i] - self.pos[i]
        length_sq = max(float(route @ route), 1e-6)
        relative = self.static_centers - self.pos[i]
        along = np.clip((relative @ route) / length_sq, 0.0, 1.0)
        closest = self.pos[i] + along[:, None] * route
        lateral = np.linalg.norm(self.static_centers - closest, axis=1)
        blocked = ((along > 0.01) & (along < 0.99) &
                   (lateral < self.static_radii + USV_RADIUS_M + SAFETY_MARGIN_M + STATIC_DETOUR_EXTRA_M))
        if not np.any(blocked):
            return self.goals[i]
        idx = int(np.where(blocked)[0][np.argmin(along[blocked])])
        cross = route[0] * relative[idx, 1] - route[1] * relative[idx, 0]
        side = 1.0 if cross < 0 else -1.0
        normal = side * np.array([-route[1], route[0]]) / np.sqrt(length_sq)
        radius = self.static_radii[idx] + USV_RADIUS_M + SAFETY_MARGIN_M + STATIC_DETOUR_EXTRA_M
        # 航点在障碍物远侧，避免抵达侧面航点后又重复选择同一障碍物。
        waypoint = self.static_centers[idx] + normal * radius + route / np.sqrt(length_sq) * radius
        waypoint = np.clip(waypoint, EDGE_MARGIN_M, SIDE_M - EDGE_MARGIN_M)
        self.detour_index[i] = idx
        self.detour_waypoint[i] = waypoint
        return waypoint

    def _hazards(self, i):
        current, wind, _, _ = self._sea_disturbance()
        own_velocity = (self.speed[i] * np.array([np.cos(self.heading[i]), np.sin(self.heading[i])])
                        + current[i] + 0.005 * wind[i])
        others = np.arange(N_USV) != i
        centers = np.concatenate((self.static_centers, self.dynamic_pos, self.pos[others]), axis=0)
        velocities = np.concatenate((np.zeros_like(self.static_centers), self.dynamic_vel,
                                     self.speed[others, None] * np.stack((np.cos(self.heading[others]),
                                                                          np.sin(self.heading[others])), axis=1)
                                     + current[others] + 0.005 * wind[others]), axis=0)
        radii = np.concatenate((self.static_radii, self.dynamic_radii,
                                np.full(N_USV - 1, USV_RADIUS_M)), axis=0)
        relative = centers - self.pos[i]
        order = np.argsort(np.linalg.norm(relative, axis=1))[:N_NEAREST_HAZARDS]
        relative, velocity, radii = relative[order], velocities[order] - own_velocity, radii[order]
        c, s = np.cos(self.heading[i]), np.sin(self.heading[i])
        body = np.stack((c * relative[:, 0] + s * relative[:, 1],
                         -s * relative[:, 0] + c * relative[:, 1]), axis=1)
        body_velocity = np.stack((c * velocity[:, 0] + s * velocity[:, 1],
                                  -s * velocity[:, 0] + c * velocity[:, 1]), axis=1)
        return np.concatenate((body / HAZARD_DISTANCE_SCALE_M,
                               body_velocity / MAX_SPEED_MPS,
                               ((radii + USV_RADIUS_M + SAFETY_MARGIN_M) /
                                HAZARD_RADIUS_SCALE_M)[:, None]), axis=1)

    def _sea_disturbance(self):
        """返回当前时刻的流速、风力、波浪纵向力和波浪偏航矩。"""
        current, wind, wave_amplitude = sea_field_at(
            self.pos, self.sim_time_s, self.current_base, self.wind_vector, self.sea)
        phase = self.wave_frequency * self.sim_time_s + self.wave_phase
        wave_force = wave_amplitude * np.sin(phase)
        wave_torque = (self.sea["wave_torque"] * np.cos(phase)
                       * wave_amplitude / max(self.sea["wave_force"], 1e-9))
        return current, wind, wave_force, wave_torque

    def observe(self):
        delta = self.goals - self.pos
        distance = np.linalg.norm(delta, axis=1)
        error = wrap_angle(np.arctan2(delta[:, 1], delta[:, 0]) - self.heading)
        navigation = np.stack([self._navigation_target(i) for i in range(N_USV)]) - self.pos
        nav_error = wrap_angle(np.arctan2(navigation[:, 1], navigation[:, 0]) - self.heading)
        current, wind, wave_force, wave_torque = self._sea_disturbance()
        c, s = np.cos(self.heading), np.sin(self.heading)
        current_forward = c * current[:, 0] + s * current[:, 1]
        current_lateral = -s * current[:, 0] + c * current[:, 1]
        wind_forward = c * wind[:, 0] + s * wind[:, 1]
        wind_lateral = -s * wind[:, 0] + c * wind[:, 1]
        base = np.stack((distance / SIDE_M, np.minimum(distance / 25.0, 1.0),
                         np.cos(error), np.sin(error), self.speed / MAX_SPEED_MPS,
                         self.yaw_rate / MAX_YAW_RATE_RADPS,
                         self.actuator[:, 0], self.actuator[:, 1],
                         self.arrived.astype(float), np.cos(nav_error),
                         np.sin(nav_error), current_forward / MAX_SPEED_MPS,
                         current_lateral / MAX_SPEED_MPS,
                         wind_forward / MAX_THRUST_N, wind_lateral / MAX_THRUST_N,
                         wave_force / MAX_THRUST_N,
                         wave_torque / MAX_TORQUE_NM), axis=1).astype(np.float32)
        hazards = np.stack([self._hazards(i) for i in range(N_USV)]).reshape(N_USV, -1)
        return np.concatenate((base, hazards), axis=1).astype(np.float32)

    def step(self, action):
        command = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if command.shape != (N_USV, ACT_DIM):
            raise ValueError(f"Expected action shape {(N_USV, ACT_DIM)}, got {command.shape}")
        active = ~self.arrived
        before = np.linalg.norm(self.goals - self.pos, axis=1)
        nav_targets = np.stack([self._navigation_target(i) for i in range(N_USV)])
        nav_before = np.linalg.norm(nav_targets - self.pos, axis=1)
        actuator_before = self.actuator.copy()
        yaw_before = self.yaw_rate.copy()
        interventions = np.zeros(N_USV, dtype=np.int32)
        distance_this_step = np.zeros(N_USV, dtype=np.float64)
        sub_dt = DT_S / INTEGRATION_SUBSTEPS
        for _ in range(INTEGRATION_SUBSTEPS):
            previous_pos = self.pos.copy()
            previous_dyn = self.dynamic_pos.copy()
            moving = ~self.arrived
            blend = min(1.0, sub_dt / ACTUATOR_TIME_CONSTANT_S)
            self.actuator[moving] += blend * (command[moving] - self.actuator[moving])
            thrust = self.actuator[:, 0] * MAX_THRUST_N
            torque = self.actuator[:, 1] * MAX_TORQUE_NM
            current, wind, wave_force, wave_torque = self._sea_disturbance()
            c, s = np.cos(self.heading), np.sin(self.heading)
            wind_forward = c * wind[:, 0] + s * wind[:, 1]
            wind_lateral = -s * wind[:, 0] + c * wind[:, 1]
            acceleration = (thrust + wind_forward + wave_force - SURGE_LINEAR_DRAG * self.speed
                            - SURGE_QUADRATIC_DRAG * self.speed**2) / MASS_KG
            angular_accel = (torque + 0.2 * wind_lateral + wave_torque
                             - YAW_DRAG * self.yaw_rate) / YAW_INERTIA_KGM2
            self.speed[moving] = np.clip(self.speed[moving] + acceleration[moving] * sub_dt,
                                         0.0, MAX_SPEED_MPS)
            self.yaw_rate[moving] = np.clip(self.yaw_rate[moving] + angular_accel[moving] * sub_dt,
                                            -MAX_YAW_RATE_RADPS, MAX_YAW_RATE_RADPS)
            self.heading[moving] = wrap_angle(self.heading[moving] + self.yaw_rate[moving] * sub_dt)
            direction = np.stack((np.cos(self.heading), np.sin(self.heading)), axis=1)
            self.pos[moving] = np.clip(self.pos[moving] +
                                        (direction[moving] * self.speed[moving, None]
                                         + current[moving] + 0.005 * wind[moving]) * sub_dt,
                                        0.0, SIDE_M)
            self.sim_time_s += sub_dt
            self.dynamic_pos += self.dynamic_vel * sub_dt
            progress = np.sum((self.dynamic_pos - self.dynamic_centers) *
                              self.dynamic_directions, axis=1)
            beyond = np.abs(progress) > self.dynamic_half_lengths
            if np.any(beyond):
                reflected = np.sign(progress[beyond]) * (
                    2 * self.dynamic_half_lengths[beyond] - np.abs(progress[beyond]))
                self.dynamic_pos[beyond] = (self.dynamic_centers[beyond] +
                                            self.dynamic_directions[beyond] * reflected[:, None])
                self.dynamic_vel[beyond] *= -1.0
            # 安全层：若连续子步将小于最小净距，撤销危险位移并对相关艇制动。
            for attempt in range(8):
                static_d = swept_distance(previous_pos[:, None] - self.static_centers[None, :],
                                          self.pos[:, None] - self.static_centers[None, :])
                dynamic_d = swept_distance(previous_pos[:, None] - previous_dyn[None, :],
                                           self.pos[:, None] - self.dynamic_pos[None, :])
                pair_d = swept_distance(previous_pos[:, None] - previous_pos[None, :],
                                        self.pos[:, None] - self.pos[None, :])
                np.fill_diagonal(pair_d, np.inf)
                guarded_margin = SAFETY_MARGIN_M + SHIELD_MARGIN_EPS_M
                bad_static = np.any(static_d < self.static_radii + USV_RADIUS_M + guarded_margin, axis=1)
                bad_dynamic = dynamic_d < self.dynamic_radii + USV_RADIUS_M + guarded_margin
                bad_pair = pair_d < 2 * USV_RADIUS_M + guarded_margin
                pair_yield = np.zeros(N_USV, dtype=bool)
                for first, second in zip(*np.where(np.triu(bad_pair, k=1))):
                    # 编号较小的艇优先通行；已经到达的艇保持静止。
                    pair_yield[second if moving[second] else first] = True
                if attempt >= 2:
                    # 优先通行的一侧仍受阻时，回退冲突双方，避免旧位置与新位置相撞。
                    pair_yield |= np.any(bad_pair, axis=1) & moving
                bad_usv = bad_static | np.any(bad_dynamic, axis=1) | pair_yield
                bad_dyn = np.any(bad_dynamic, axis=0)
                if not np.any(bad_usv) and not np.any(bad_dyn):
                    break
                interventions = np.maximum(interventions, bad_usv.astype(np.int32))
                self.pos[bad_usv] = previous_pos[bad_usv]
                self.speed[bad_usv] = 0.0
                self.actuator[bad_usv, 0] = 0.0
                self.dynamic_pos[bad_dyn] = previous_dyn[bad_dyn]
                self.dynamic_vel[bad_dyn] *= -1.0
            else:
                # 极端级联冲突的最后保险：整步回退，确保硬安全约束。
                self.pos[:] = previous_pos
                self.speed[:] = 0.0
                self.dynamic_pos[:] = previous_dyn
            swept_static = swept_distance(previous_pos[:, None] - self.static_centers[None, :],
                                          self.pos[:, None] - self.static_centers[None, :])
            swept_dynamic = swept_distance(previous_pos[:, None] - previous_dyn[None, :],
                                           self.pos[:, None] - self.dynamic_pos[None, :])
            swept_pairs = swept_distance(previous_pos[:, None] - previous_pos[None, :],
                                         self.pos[:, None] - self.pos[None, :])
            np.fill_diagonal(swept_pairs, np.inf)
            # 每艇记录所有危险物的最小船体表面净距，含子步内连续运动。
            local_clearance = np.minimum.reduce((
                (swept_static - self.static_radii - USV_RADIUS_M).min(axis=1),
                (swept_dynamic - self.dynamic_radii - USV_RADIUS_M).min(axis=1),
                (swept_pairs - 2 * USV_RADIUS_M).min(axis=1)))
            self.min_clearance_by_usv_m = np.minimum(self.min_clearance_by_usv_m,
                                                     local_clearance)
            self.min_clearance_m = min(self.min_clearance_m,
                                       float((swept_static - self.static_radii - USV_RADIUS_M).min()),
                                       float((swept_dynamic - self.dynamic_radii - USV_RADIUS_M).min()),
                                       float((swept_pairs - 2 * USV_RADIUS_M).min()))
            moved = np.linalg.norm(self.pos - previous_pos, axis=1)
            distance_this_step += moved
            self.travel_distance_m += moved
            self.travel_time_s[moving] += sub_dt
            # 电能估算：推进与偏航机械功率除以效率，再加基础功率。
            mechanical_power = np.abs(thrust * self.speed) + np.abs(torque * self.yaw_rate)
            self.energy_j[moving] += (mechanical_power[moving] / PROPULSION_EFFICIENCY
                                      + ENERGY_BASE_POWER_W) * sub_dt
            reached_now = moving & (np.linalg.norm(self.goals - self.pos, axis=1) <= GOAL_RADIUS_M)
            self.arrived |= reached_now
            self.speed[reached_now] = 0.0
            self.yaw_rate[reached_now] = 0.0
            self.actuator[reached_now] = 0.0
            if self.arrived.all():
                break  # 全部抵达时立即结束本次动作的剩余物理子步
        after = np.linalg.norm(self.goals - self.pos, axis=1)
        nav_after = np.linalg.norm(nav_targets - self.pos, axis=1)
        improved = after < self.best_distance - 0.2
        self.best_distance = np.minimum(self.best_distance, after)
        self.stall_steps[improved | (nav_before - nav_after > 0.2) | self.arrived] = 0
        self.stall_steps[~(improved | (nav_before - nav_after > 0.2) | self.arrived)] += 1
        self.shield_interventions += interventions
        static_clear = np.linalg.norm(self.pos[:, None] - self.static_centers[None, :], axis=2) - self.static_radii - USV_RADIUS_M
        dynamic_clear = np.linalg.norm(self.pos[:, None] - self.dynamic_pos[None, :], axis=2) - self.dynamic_radii - USV_RADIUS_M
        pair_clear = np.linalg.norm(self.pos[:, None] - self.pos[None, :], axis=2) - 2 * USV_RADIUS_M
        np.fill_diagonal(pair_clear, np.inf)
        self.min_clearance_m = min(self.min_clearance_m, float(static_clear.min()),
                                   float(dynamic_clear.min()), float(pair_clear.min()))
        self.collision_events["usv_static"] += int(np.sum(static_clear < 0))
        self.collision_events["usv_dynamic"] += int(np.sum(dynamic_clear < 0))
        self.collision_events["usv_usv"] += int(np.sum(np.triu(pair_clear < 0, k=1)))
        def proximity_cost(clearance):
            return np.maximum(0.0, 1.0 - clearance / AVOID_INFLUENCE_M)**2

        near_cost = (STATIC_AVOID_WEIGHT * proximity_cost(static_clear.min(axis=1))
                     + DYNAMIC_AVOID_WEIGHT * proximity_cost(dynamic_clear.min(axis=1))
                     + USV_AVOID_WEIGHT * proximity_cost(pair_clear.min(axis=1)))
        smooth_cost = SMOOTHNESS_WEIGHT * np.sum((command - actuator_before)**2, axis=1)
        yaw_cost = YAW_RATE_WEIGHT * (self.yaw_rate / MAX_YAW_RATE_RADPS)**2
        yaw_reversal_cost = YAW_REVERSAL_WEIGHT * (
            (yaw_before * self.yaw_rate < 0) & (np.abs(yaw_before) > 0.08)
            & (np.abs(self.yaw_rate) > 0.08))
        effort_cost = EFFORT_WEIGHT * np.sum(command**2, axis=1)
        # 目标净推进相同的情况下，走得越远、绕行越多，奖励越低。
        excess_distance = np.maximum(0.0, distance_this_step - (before - after))
        path_cost = PATH_LENGTH_WEIGHT * distance_this_step + EXCESS_PATH_WEIGHT * excess_distance
        reward = ((before - after) / PROGRESS_SCALE_M + ARRIVAL_BONUS * (self.arrived & active)
                  - STEP_COST - smooth_cost - yaw_cost - effort_cost - near_cost
                  - path_cost - yaw_reversal_cost
                  - STALL_COST * (self.stall_steps >= 12)
                  + DETOUR_PROGRESS_WEIGHT * np.clip(nav_before - nav_after, -2.0, 2.0)
                    * (self.detour_index >= 0)
                  - SHIELD_INTERVENTION_COST * interventions)
        if any(self.collision_events.values()):
            reward -= COLLISION_PENALTY
        reward[~active] = 0.0
        self.steps += 1
        done = bool(self.arrived.all() or self.steps >= MAX_STEPS or any(self.collision_events.values()))
        return self.observe(), reward.astype(np.float32), done
