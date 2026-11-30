import argparse
import math
import time
from collections import deque
from dataclasses import dataclass


NORMAL_HZ = 60
FAST_HZ = 240
PROJECTILE_SPEED = 2000
WALL_THICKNESS = 10
RESTITUTION = 0.8

DT = 1 / NORMAL_HZ
FAST_DT = 1 / FAST_HZ
FAST_SUBSTEPS = FAST_HZ // NORMAL_HZ
GRAVITY = 900
REST_SPEED = 35
EPS = 1e-7
POSITION_PASSES = 24
MAX_CCD_CONTACTS = 96
WIDTH, HEIGHT = 900, 550
FLOOR_Y = 510
WALL_X = 130
WINDOW_SIZE = (940, 720)
MODES = ("Discrete", "CCD", "Multi-rate")
MODE_NAMES = ("дискретная физика", "непрерывные столкновения", "разные частоты")


@dataclass(eq=False)
class Body:
    x: float
    y: float
    w: int
    h: int
    vx: float = 0
    vy: float = 0
    inv_mass: float = 1  # 1 для подвижного тела, 0 для неподвижного.


class Scene:
    def __init__(self, capture=False):
        self.obstacles = [Body(x, 470, 40, 40, inv_mass=0)
                          for x in (315, 490, 660)]
        self.wall = Body(WALL_X, 145, WALL_THICKNESS, 60, inv_mass=0)
        self.bounds = [
            Body(0, FLOOR_Y, WIDTH, HEIGHT - FLOOR_Y, inv_mass=0),
            Body(-20, 230, 20, HEIGHT - 230, inv_mass=0),
            Body(WIDTH, 230, 20, HEIGHT - 230, inv_mass=0),
        ]
        self.stack = [Body(325, y, 20, 20) for y in (450, 429, 407, 384)]
        self.normal = self.stack + [
            Body(x, y, 20, 20, vx) for x, y, vx in (
                (75, 365, 72), (135, 408, -24), (420, 334, 57),
                (550, 384, -50), (715, 350, 60), (805, 408, -55),
            )
        ]
        self.projectile = Body(110, 172, 6, 6, PROJECTILE_SPEED)
        self.fast = [self.projectile]
        self.moving = self.normal + self.fast
        fixed_bodies = self.obstacles + self.bounds + [self.wall]
        self.normal_pairs = []
        # У каждой пары блоков один порядок обхода. Повторно её не добавляем.
        for index, body in enumerate(self.normal):
            partners = self.normal[index + 1:] + fixed_bodies
            for other in partners:
                self.normal_pairs.append((body, other))

        self.fast_static_pairs = []
        fast_normal_pairs = []
        for fast_body in self.fast:
            for other in fixed_bodies:
                self.fast_static_pairs.append((fast_body, other))
            for other in self.normal:
                fast_normal_pairs.append((fast_body, other))
        self.pairs = self.normal_pairs + self.fast_static_pairs + fast_normal_pairs

        self.result = None
        self.hit_speed = None
        self.capture = capture
        self.record_step = False
        self.trail = [center(self.projectile)]
        self.distance = 0.0
        self.entry_speed = PROJECTILE_SPEED
        self.contact_point = None
        self.contact_time = None
        self.hit_substep = None
        self.ccd_limit_steps = 0


def center(body):
    return body.x + body.w / 2, body.y + body.h / 2


def advance(bodies, dt, scene=None):
    if scene is not None and scene.record_step:
        # Учитываем движение по скорости. Позиционная коррекция в путь не входит.
        shot = scene.projectile
        scene.distance += math.hypot(shot.vx, shot.vy) * dt
    for body in bodies:
        body.x += body.vx * dt
        body.y += body.vy * dt


def overlap(a, b):
    # Глубина пересечения по каждой оси. Нулевая глубина означает касание.
    depth_x = min(a.x + a.w - b.x, b.x + b.w - a.x)
    depth_y = min(a.y + a.h - b.y, b.y + b.h - a.y)
    if depth_x <= EPS or depth_y <= EPS:
        return None
    if depth_x < depth_y:
        nx = -1 if a.x + a.w / 2 < b.x + b.w / 2 else 1
        return depth_x, nx, 0
    ny = -1 if a.y + a.h / 2 < b.y + b.h / 2 else 1
    return depth_y, 0, ny


def bounce(scene, a, b, nx, ny, contact_time=None):
    # Скалярное произведение относительной скорости на нормаль.
    vn = (a.vx - b.vx) * nx + (a.vy - b.vy) * ny
    if vn >= -EPS:
        return
    # Слабые удары блоков считаем неупругими, чтобы стопка могла успокоиться.
    projectile_contact = a is scene.projectile
    e = RESTITUTION if projectile_contact or -vn >= REST_SPEED else 0
    # Импульс задаёт скорость разлёта вдоль нормали, равную -e * vn.
    impulse = -(1 + e) * vn / (a.inv_mass + b.inv_mass)
    wall_hit = projectile_contact and b is scene.wall and scene.result is None
    if wall_hit and scene.record_step:
        scene.entry_speed = a.vx
        scene.contact_point = center(a)
        scene.contact_time = contact_time
    a.vx += impulse * a.inv_mass * nx
    a.vy += impulse * a.inv_mass * ny
    b.vx -= impulse * b.inv_mass * nx
    b.vy -= impulse * b.inv_mass * ny
    if wall_hit:
        scene.result = "Hit"
        scene.hit_speed = a.vx


def resolve(scene, a, b):
    contact = overlap(a, b)
    if contact is None:
        return False
    depth, nx, ny = contact
    # Убираем пересечение вдоль кратчайшей оси с учётом обратных масс.
    correction = depth / (a.inv_mass + b.inv_mass)
    a.x += correction * a.inv_mass * nx
    a.y += correction * a.inv_mass * ny
    b.x -= correction * b.inv_mass * nx
    b.y -= correction * b.inv_mass * ny
    bounce(scene, a, b, nx, ny)
    return True


def solve_overlaps(scene, pairs):
    for _ in range(POSITION_PASSES):
        changed = False
        for a, b in pairs:
            if resolve(scene, a, b):
                changed = True
        if not changed:
            break


def axis_times(a_min, a_max, b_min, b_max, v):
    # При нулевой скорости проекции либо уже перекрыты, либо не встретятся.
    if abs(v) <= EPS:
        if a_max <= b_min + EPS or a_min >= b_max - EPS:
            return math.inf, -math.inf
        return -math.inf, math.inf
    t1 = (b_min - a_max) / v
    t2 = (b_max - a_min) / v
    return min(t1, t2), max(t1, t2)


def swept_aabb(a, b, remaining):
    # В системе отсчёта B только A движется со скоростью vA - vB.
    vx, vy = a.vx - b.vx, a.vy - b.vy
    enter_x, exit_x = axis_times(a.x, a.x + a.w, b.x, b.x + b.w, vx)
    enter_y, exit_y = axis_times(a.y, a.y + a.h, b.y, b.y + b.h, vy)
    entry_time = max(enter_x, enter_y)
    exit_time = min(exit_x, exit_y)
    if entry_time < -EPS or entry_time > remaining or exit_time <= max(0, entry_time):
        return None
    if enter_x > enter_y:
        nx = -1 if vx > 0 else 1
        return max(0, entry_time), nx, 0
    ny = -1 if vy > 0 else 1
    return max(0, entry_time), 0, ny


def step_ccd(scene):
    solve_overlaps(scene, scene.pairs)
    remaining = DT
    for _ in range(MAX_CCD_CONTACTS):
        nearest_contact = None
        nearest_pair = None
        for a, b in scene.pairs:
            contact = swept_aabb(a, b, remaining)
            if contact is None:
                continue
            if nearest_contact is None or contact[0] < nearest_contact[0]:
                nearest_contact = contact
                nearest_pair = a, b
        if nearest_contact is None:
            advance(scene.moving, remaining, scene)
            return

        # Продвигаем все тела до контакта. С новыми скоростями ищем следующий.
        time_to_contact, nx, ny = nearest_contact
        a, b = nearest_pair
        advance(scene.moving, time_to_contact, scene)
        bounce(scene, a, b, nx, ny, DT - remaining + time_to_contact)
        remaining -= time_to_contact
        if remaining <= 0:
            return
    # При исчерпании лимита пропускаем остаток шага, сохраняя контакты.
    scene.ccd_limit_steps += 1


def step_multi_rate(scene):
    start_positions = [(body.x, body.y) for body in scene.normal]
    # Блоки интегрируем один раз. Внутренний цикл двигает только быстрые тела.
    advance(scene.normal, DT)
    solve_overlaps(scene, scene.normal_pairs)
    for substep in range(1, FAST_SUBSTEPS + 1):
        advance(scene.fast, FAST_DT, scene)
        solve_overlaps(scene, scene.fast_static_pairs)
        if scene.record_step and scene.contact_point is not None and scene.hit_substep is None:
            scene.hit_substep = substep
        step_fraction = substep / FAST_SUBSTEPS
        for body, (start_x, start_y) in zip(scene.normal, start_positions):
            # Временный AABB в момент подшага. Импульс и поправку
            # переносим на конец обычного шага без повторной интеграции.
            x = start_x + (body.x - start_x) * step_fraction
            y = start_y + (body.y - start_y) * step_fraction
            body_at_substep = Body(x, y, body.w, body.h, body.vx, body.vy)
            for fast_body in scene.fast:
                if resolve(scene, fast_body, body_at_substep):
                    body.x += body_at_substep.x - x
                    body.y += body_at_substep.y - y
                    body.vx, body.vy = body_at_substep.vx, body_at_substep.vy
        if scene.record_step:
            scene.trail.append(center(scene.projectile))


def step(scene, mode):
    shot = scene.projectile
    previous_x = shot.x
    scene.record_step = scene.capture and scene.result is None
    if scene.record_step:
        scene.trail = [center(shot)]
        scene.distance = 0.0
        scene.entry_speed = shot.vx
    # Полуявный Эйлер: сначала скорость, затем координаты.
    for body in scene.normal:
        body.vy += GRAVITY * DT
    if mode == "CCD":
        step_ccd(scene)
        # Убираем остаточные пересечения после серии контактов.
        solve_overlaps(scene, scene.pairs)
    elif mode == "Multi-rate":
        step_multi_rate(scene)
    else:
        advance(scene.moving, DT, scene)
        solve_overlaps(scene, scene.pairs)
    wall = scene.wall
    was_left = previous_x + shot.w <= wall.x
    crossed = was_left and shot.x >= wall.x + wall.w
    same_lane = shot.y < wall.y + wall.h and shot.y + shot.h > wall.y
    if scene.result is None and crossed and same_lane:
        scene.result = "Tunneling"
    if scene.record_step and mode != "Multi-rate":
        if mode == "CCD" and scene.contact_point is not None:
            scene.trail.append(scene.contact_point)
        scene.trail.append(center(shot))


def run_trial(mode, steps):
    scene = Scene()
    physics_time = max_depth = rest_speed = 0.0
    unstable = False
    for index in range(steps):
        start = time.perf_counter()
        step(scene, mode)
        physics_time += time.perf_counter() - start
        for a, b in scene.normal_pairs:
            if a in scene.stack or b in scene.stack:
                contact = overlap(a, b)
                if contact is not None:
                    max_depth = max(max_depth, contact[0])
        for b in scene.stack:
            speed = math.hypot(b.vx, b.vy)
            if (not all(math.isfinite(value) for value in (b.x, b.y, speed))
                    or max(abs(b.x), abs(b.y), speed) > 10_000):
                unstable = True
            if index >= steps - 2 * NORMAL_HZ:
                rest_speed = max(rest_speed, speed)
    state = [(b.x, b.y, b.vx, b.vy) for b in scene.moving]
    return scene, physics_time, max_depth, rest_speed, unstable, state


def benchmark():
    steps = 10 * NORMAL_HZ
    print(f"Two runs per mode, {steps} outer steps per run")
    for mode in MODES:
        scene, elapsed, depth, speed, unstable, state = run_trial(mode, steps)
        repeat, elapsed2, _, _, unstable2, state2 = run_trial(mode, steps)
        deterministic = (state == state2 and scene.result == repeat.result
                         and scene.hit_speed == repeat.hit_speed)
        print(f"\n{mode}: {(elapsed + elapsed2) * 1000 / (2 * steps):.3f} ms/frame")
        wall_message = f"  Wall: {scene.result or 'No result'}"
        if scene.hit_speed is not None:
            wall_message += f", vx after contact = {scene.hit_speed:.1f} px/s"
        print(wall_message)
        if mode == "Multi-rate":
            print(f"  Normal steps: {steps}, fast substeps: {steps * FAST_SUBSTEPS} per run")
        if mode == "CCD":
            print(f"  Steps reaching contact limit: run 1 = {scene.ccd_limit_steps} of {steps}, "
                  f"run 2 = {repeat.ccd_limit_steps} of {steps}")
        print(f"  Stack: max penetration {depth:.6f} px, "
              f"max speed in last 2 s {speed:.6f} px/s, "
              f"numerical instability: {'yes' if unstable or unstable2 else 'no'}")
        print(f"  Deterministic: {'yes' if deterministic else 'no'}")


INK = (26, 39, 61)
GRAY = (113, 123, 140)
BLUE = (45, 98, 193)
RED = (198, 41, 58)
GREEN = (19, 122, 76)


def draw_text(screen, font, text, x, y, color=INK):
    screen.blit(font.render(text, True, color), (x, y))


def fast_substeps_per_step(mode):
    return FAST_SUBSTEPS if mode == "Multi-rate" else 1


def draw_status(screen, fonts, mode, paused, timings, frame_substeps):
    font, title = fonts
    fast_hz = FAST_HZ if mode == "Multi-rate" else NORMAL_HZ
    substeps = fast_substeps_per_step(mode)
    average = sum(timings) / len(timings) if timings else 0
    name = MODE_NAMES[MODES.index(mode)]
    heading = f"{mode} — {name}"
    if paused:
        heading += "   |   Пауза"
    draw_text(screen, title, heading, 20, 12)
    draw_text(screen, font, f"Обычные тела: {NORMAL_HZ} Гц   |   Быстрые: {fast_hz} Гц   |   "
              f"Подшагов за шаг / кадр: {substeps} / {frame_substeps}   |   "
              f"Физика: {average:.3f} мс/кадр", 20, 45)
    draw_text(screen, font, "1  Discrete     2  CCD     3  Multi-rate     R  Сброс     "
              "Пробел  Пауза     N  Шаг в паузе     Esc  Выход", 20, 75)


def draw_projectile_panel(pg, screen, fonts, scene, mode):
    font, title = fonts
    pg.draw.rect(screen, (255, 255, 255), (20, 105, WIDTH, 265), border_radius=8)
    draw_text(screen, title, "Снаряд и тонкая стенка", 36, 115)
    draw_text(screen, font, f"Толщина стенки: {scene.wall.w} px   |   "
              f"Коэффициент восстановления: {RESTITUTION:g}", 355, 119)
    results = {
        "Hit": ("Столкновение", GREEN),
        "Tunneling": ("Туннелирование", RED),
    }
    result_text, result_color = results.get(scene.result, ("Ожидание контакта", INK))
    draw_text(screen, font, result_text, 36, 149, result_color)
    after = "—" if scene.hit_speed is None else f"{scene.hit_speed:+g} px/с"
    draw_text(screen, font, f"До: {scene.entry_speed:+g} px/с   |   После удара: {after}   |   "
              f"Путь за шаг: {scene.distance:.2f} px", 246, 149)
    draw_trajectory(pg, screen, font, scene, mode)

    if scene.contact_time is not None:
        contact_ms = 1000 * scene.contact_time
        remainder_ms = 1000 * (DT - scene.contact_time)
        draw_text(screen, font, f"Контакт на {contact_ms:.2f} мс, остаток шага после отскока: "
                  f"{remainder_ms:.2f} мс.", 36, 342, GREEN)
    elif scene.hit_substep is not None:
        draw_text(screen, font, f"Контакт обнаружен на подшаге {scene.hit_substep}. "
                  "Показаны позиции после разрешения пересечений.", 36, 342, GREEN)
    elif scene.result == "Tunneling":
        draw_text(screen, font, "Снаряд пересёк стенку между проверками. "
                  "Контакт не зарегистрирован.", 36, 342, RED)


def draw_trajectory(pg, screen, font, scene, mode):
    points = [x for x, _ in scene.trail]
    wall_left, wall_right = scene.wall.x, scene.wall.x + scene.wall.w
    low, high = min(wall_left, min(points)), max(wall_right, max(points))
    contact_x = None
    if scene.contact_point is not None:
        contact_x = scene.contact_point[0]
        low = min(low, contact_x)
        high = max(high, contact_x)
    scale = min(12, 536 / max(1, high - low))
    midpoint = (low + high) / 2

    def screen_x(world_x):
        return round(604 + (world_x - midpoint) * scale)

    draw_text(screen, font, "Координата центра x, px", 36, 180)
    draw_text(screen, font, "□ До   ■ После", 675, 180, RED)
    draw_text(screen, font, "● Контакт", 809, 180, GREEN)
    row_count = max(1, len(points) - 1)
    row_height = min(31, 126 / row_count)
    plot_top = 211
    wall_width = max(1, screen_x(wall_right) - screen_x(wall_left))
    pg.draw.rect(screen, (224, 228, 235),
                 (screen_x(wall_left), plot_top, wall_width, round(row_count * row_height)))
    if len(points) == 1:
        y = round(plot_top + row_height / 2)
        start = points[0]
        draw_text(screen, font, f"Старт: {start:.2f}", 36, y - 10)
        pg.draw.rect(screen, RED, (screen_x(start) - 5, y - 5, 11, 11), 2)
        return

    contact_row = scene.hit_substep or 1
    for row_number, (start, end) in enumerate(zip(points, points[1:]), 1):
        y = round(plot_top + (row_number - 0.5) * row_height)
        if row_height >= font.get_height():
            caption = "Шаг"
            if mode == "Multi-rate":
                caption = f"Подшаг {row_number}"
            elif mode == "CCD" and contact_x is not None:
                caption = "До контакта" if row_number == 1 else "После контакта"
            draw_text(screen, font, f"{caption}: {start:.2f} → {end:.2f}", 36, y - 10)
        draw_travel_arrow(pg, screen, screen_x(start), screen_x(end), y)
        if contact_x is not None and row_number == contact_row:
            wall_face = wall_left if contact_x < (wall_left + wall_right) / 2 else wall_right
            wall_face_x = screen_x(wall_face)
            pg.draw.line(screen, GREEN, (screen_x(contact_x), y), (wall_face_x, y), 1)
            pg.draw.circle(screen, GREEN, (wall_face_x, y), 5)


def draw_travel_arrow(pg, screen, start_x, end_x, y):
    pg.draw.line(screen, RED, (start_x, y), (end_x, y), 2)
    if abs(end_x - start_x) >= 16:
        direction = 1 if end_x > start_x else -1
        middle_x = (start_x + end_x) // 2
        pg.draw.polygon(screen, RED, [(middle_x + 5 * direction, y),
                                      (middle_x - 4 * direction, y - 5),
                                      (middle_x - 4 * direction, y + 5)])
    pg.draw.rect(screen, RED, (start_x - 5, y - 5, 11, 11), 2)
    pg.draw.rect(screen, RED, (end_x - 3, y - 3, 7, 7))


def draw_blocks(pg, screen, title, scene):
    pg.draw.rect(screen, (255, 255, 255), (20, 382, WIDTH, 320), border_radius=8)
    draw_text(screen, title, "Подвижные блоки, препятствия и стопка", 36, 392)
    # Нижняя область сохраняет масштаб физической сцены.
    screen.set_clip((20, 424, WIDTH, 278))
    for bodies, color in ((scene.obstacles + scene.bounds, GRAY), (scene.normal, BLUE)):
        for body in bodies:
            rect = (20 + round(body.x), 152 + round(body.y), body.w, body.h)
            pg.draw.rect(screen, color, rect)
            if color == BLUE:
                pg.draw.rect(screen, (33, 72, 140), rect, 1)
    screen.set_clip(None)


def draw(pg, screen, fonts, scene, mode, paused, timings, frame_substeps):
    screen.fill((238, 242, 248))
    draw_status(screen, fonts, mode, paused, timings, frame_substeps)
    draw_projectile_panel(pg, screen, fonts, scene, mode)
    draw_blocks(pg, screen, fonts[1], scene)


def play():
    import pygame as pg

    pg.display.init()
    pg.font.init()
    screen = pg.display.set_mode(WINDOW_SIZE)
    pg.display.set_caption("Практическая работа № 3 — столкновения в 2D")
    fonts = pg.font.SysFont("segoeui,dejavusans,arial", 17), pg.font.SysFont(
        "segoeui,dejavusans,arial", 22, bold=True)
    clock = pg.time.Clock()
    mode, paused = MODES[0], False
    scene, accumulator = Scene(capture=True), 0.0
    timings = deque(maxlen=120)
    mode_keys = dict(zip((pg.K_1, pg.K_2, pg.K_3), MODES))
    while True:
        frame_time = min(clock.tick(60) / 1000, 0.25)
        frame_steps = 0
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                pg.quit()
                return
            if event.type != pg.KEYDOWN:
                continue
            key = event.key
            if key in mode_keys or key == pg.K_r:
                mode = mode_keys.get(key, mode)
                scene, accumulator = Scene(capture=True), 0.0
                timings.clear()
                frame_steps = 0
                frame_time = 0
            elif key == pg.K_SPACE:
                paused = not paused
                frame_time = 0
            elif key == pg.K_n and paused:
                frame_steps += 1
        start = time.perf_counter()
        for _ in range(frame_steps):
            step(scene, mode)
        if not paused:
            # Неиспользованное время кадра остаётся в аккумуляторе.
            accumulator += frame_time
            while accumulator >= DT:
                step(scene, mode)
                accumulator -= DT
                frame_steps += 1
        if frame_steps or not paused:
            timings.append((time.perf_counter() - start) * 1000)
        frame_substeps = frame_steps * fast_substeps_per_step(mode)
        draw(pg, screen, fonts, scene, mode, paused, timings, frame_substeps)
        pg.display.flip()


def main():
    parser = argparse.ArgumentParser(description="Compare three AABB physics modes")
    parser.add_argument("--benchmark", action="store_true", help="run without rendering")
    args = parser.parse_args()
    if NORMAL_HZ <= 0 or FAST_HZ < NORMAL_HZ or FAST_HZ % NORMAL_HZ:
        parser.error("FAST_HZ must be a positive integer multiple of NORMAL_HZ")
    if args.benchmark:
        benchmark()
    else:
        play()


if __name__ == "__main__":
    main()
