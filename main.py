"""Программный 3D-рендерер: OBJ -> преобразования -> освещение -> Z-буфер -> GIF.

Алгоритмы растеризации треугольников, построения линий, обрезки,
проекции и проверки глубины реализованы в этом файле.
NumPy применяется к численным массивам, Pillow — для GIF/PNG.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 720, 480
FOCAL = 590.0
NEAR = 0.12
FPS = 10

MATERIAL_COLORS = {
    "grass": (85, 139, 92),
    "stone": (178, 177, 163),
    "tile_light": (209, 198, 174),
    "tile_dark": (175, 166, 145),
    "wood": (124, 82, 52),
    "wood_dark": (90, 57, 38),
    "wood_light": (172, 113, 72),
    "leaf": (86, 138, 84),
    "leaf_dark": (54, 99, 66),
    "lantern": (239, 217, 154),
    "teapot": (79, 142, 206),
}


def load_obj(path: Path, default_material: str):
    """Загрузка вершин и граней OBJ; веерная триангуляция полигонов."""
    vertices, faces, materials = [], [], []
    active = default_material
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "v" and len(tokens) >= 4:
                vertices.append([float(x) for x in tokens[1:4]])
            elif tokens[0] == "usemtl" and len(tokens) >= 2:
                active = tokens[1]
            elif tokens[0] == "f" and len(tokens) >= 4:
                ids = []
                for token in tokens[1:]:
                    index = int(token.split("/")[0])
                    ids.append(index - 1 if index > 0 else len(vertices) + index)
                for j in range(1, len(ids) - 1):
                    faces.append((ids[0], ids[j], ids[j + 1]))
                    materials.append(active)
    if not vertices or not faces:
        raise ValueError(f"Нет вершин или граней в {path}")
    return (np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int32), materials)


def normalize_teapot(vertices):
    """Начало локальных координат — центр ограничивающего параллелепипеда."""
    minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
    scale = 3.65 / np.max(maximum - minimum)
    return (vertices - (minimum + maximum) / 2.0) * scale


def rotation_xyz(rx, ry, rz):
    """Углы Эйлера (градусы), матрица Rz @ Ry @ Rx."""
    x, y, z = np.deg2rad([rx, ry, rz])
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    mx = np.array([[1., 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1., 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.]])
    return mz @ my @ mx


def camera_coordinates(points, sample):
    """Перевод точек мира в систему камеры по трём углам взгляда."""
    yaw, pitch, roll = np.deg2rad([float(sample[k]) for k in (
        "look_yaw_deg", "look_pitch_deg", "look_roll_deg")])
    forward = np.array([
        math.cos(pitch) * math.sin(yaw),
        math.sin(pitch),
        math.cos(pitch) * math.cos(yaw),
    ])
    right = np.cross(np.array([0., 1., 0.]), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    right_roll = right * math.cos(roll) + up * math.sin(roll)
    up_roll = up * math.cos(roll) - right * math.sin(roll)
    eye = np.array([float(sample[k]) for k in (
        "observer_x", "observer_y", "observer_z")])
    relative = points - eye
    return np.column_stack((relative @ right_roll,
                            relative @ up_roll,
                            relative @ forward))


def clip_near(vertices):
    """Sutherland–Hodgman: отсечение грани плоскостью z = NEAR."""
    result = []
    for i in range(len(vertices)):
        a, b = vertices[i - 1], vertices[i]
        visible_a, visible_b = a[2] >= NEAR, b[2] >= NEAR
        if visible_a != visible_b:
            t = (NEAR - a[2]) / (b[2] - a[2])
            intersect = a + t * (b - a)
            intersect[2] = NEAR
            result.append(intersect)
        if visible_b:
            result.append(b)
    return result


def project(points):
    """Перспективная проекция вершин в координаты пикселей."""
    return np.column_stack((WIDTH / 2 + FOCAL * points[:, 0] / points[:, 2],
                            HEIGHT * .57 - FOCAL * points[:, 1] / points[:, 2]))


def rasterize_triangle(image, zbuffer, camera_triangle, color):
    """Свой растеризатор: барицентрические координаты + Z-буфер (1/z)."""
    positions = project(camera_triangle)
    if not np.all(np.isfinite(positions)):
        return
    min_x = max(0, int(np.floor(positions[:, 0].min())))
    max_x = min(WIDTH - 1, int(np.ceil(positions[:, 0].max())))
    min_y = max(0, int(np.floor(positions[:, 1].min())))
    max_y = min(HEIGHT - 1, int(np.ceil(positions[:, 1].max())))
    if min_x > max_x or min_y > max_y:
        return

    (ax, ay), (bx, by), (cx, cy) = positions
    signed_area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    if abs(signed_area) < 1e-9:
        return
    # Проверяем центры пикселей, а не только их целочисленные координаты.
    xx, yy = np.meshgrid(np.arange(min_x, max_x + 1, dtype=np.float32) + .5,
                         np.arange(min_y, max_y + 1, dtype=np.float32) + .5)
    w1 = ((xx - ax) * (cy - ay) - (yy - ay) * (cx - ax)) / signed_area
    w2 = ((bx - ax) * (yy - ay) - (by - ay) * (xx - ax)) / signed_area
    w0 = 1 - w1 - w2
    inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
    if not np.any(inside):
        return

    # В перспективе линейно интерполируется 1/z, а не z.
    inv_depth = (w0 / camera_triangle[0, 2] +
                 w1 / camera_triangle[1, 2] +
                 w2 / camera_triangle[2, 2]).astype(np.float32)
    depth_tile = zbuffer[min_y:max_y + 1, min_x:max_x + 1]
    visible = inside & (inv_depth > depth_tile + 1e-6) & (inv_depth > 0)
    if np.any(visible):
        image_tile = image[min_y:max_y + 1, min_x:max_x + 1]
        image_tile[visible] = color
        depth_tile[visible] = inv_depth[visible]


def clip_segment_to_screen(p0, p1, inv0, inv1):
    """Алгоритм Лианга–Барски для отрезка и его параметра обратной глубины."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    a, b = 0., 1.
    for p, q in ((-dx, x0), (dx, WIDTH - 1 - x0),
                 (-dy, y0), (dy, HEIGHT - 1 - y0)):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                a = max(a, t)
            else:
                b = min(b, t)
            if a > b:
                return None
    a0 = np.array([x0 + a * dx, y0 + a * dy])
    b0 = np.array([x0 + b * dx, y0 + b * dy])
    return a0, b0, inv0 + a * (inv1 - inv0), inv0 + b * (inv1 - inv0)


def bresenham_edge(image, zbuffer, point0, point1, inv0, inv1, color):
    """Линия Брезенхема с проверкой видимости каждой точки по Z-буферу."""
    clipped = clip_segment_to_screen(point0, point1, inv0, inv1)
    if clipped is None:
        return
    point0, point1, inv0, inv1 = clipped
    x0, y0 = np.rint(point0).astype(int)
    x1, y1 = np.rint(point1).astype(int)
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    error = dx - dy
    steps = max(dx, dy, 1)
    i = 0
    while True:
        alpha = i / steps
        depth_here = inv0 + (inv1 - inv0) * alpha
        if 0 <= x0 < WIDTH and 0 <= y0 < HEIGHT:
            if depth_here >= zbuffer[y0, x0] - 0.0015:
                image[y0, x0] = color
        if x0 == x1 and y0 == y1:
            break
        twice = 2 * error
        if twice > -dy:
            error -= dy
            x0 += sx
        if twice < dx:
            error += dx
            y0 += sy
        i += 1


def draw_teapot_edges(image, depth, camera_vertices, triangle_indices):
    """Каркас чайника рисуется после всех граней; закрытые линии не видны."""
    all_edges = set()
    for a, b, c in triangle_indices:
        all_edges.add(tuple(sorted((int(a), int(b)))))
        all_edges.add(tuple(sorted((int(b), int(c)))))
        all_edges.add(tuple(sorted((int(c), int(a)))))
    for a, b in all_edges:
        p, q = camera_vertices[a].copy(), camera_vertices[b].copy()
        if p[2] < NEAR and q[2] < NEAR:
            continue
        if p[2] < NEAR or q[2] < NEAR:
            t = (NEAR - p[2]) / (q[2] - p[2])
            cut = p + t * (q - p)
            if p[2] < NEAR:
                p = cut
            else:
                q = cut
        projected = project(np.vstack((p, q)))
        bresenham_edge(image, depth, projected[0], projected[1],
                       1 / p[2], 1 / q[2], (24, 49, 77))


def render(sample, teapot, landscape):
    pot_vertices, pot_faces, _ = teapot
    land_vertices, land_faces, land_materials = landscape
    R = rotation_xyz(*[float(sample[k]) for k in (
        "model_rx_deg", "model_ry_deg", "model_rz_deg")])
    center = np.array([float(sample[k]) for k in (
        "center_x", "center_y", "center_z")])
    world_vertices = np.vstack((pot_vertices @ R.T + center, land_vertices))
    faces = np.vstack((pot_faces, land_faces + len(pot_vertices)))
    material_names = ["teapot"] * len(pot_faces) + land_materials
    camera_vertices = camera_coordinates(world_vertices, sample)
    world_faces = world_vertices[faces]
    camera_faces = camera_vertices[faces]

    vectors1 = world_faces[:, 1] - world_faces[:, 0]
    vectors2 = world_faces[:, 2] - world_faces[:, 0]
    normals = np.cross(vectors1, vectors2)
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-8
    normals[good] /= lengths[good, None]
    light = np.array([float(sample[k]) for k in (
        "light_x", "light_y", "light_z")])
    to_light = light - world_faces.mean(axis=1)
    to_light /= np.maximum(np.linalg.norm(to_light, axis=1, keepdims=True), 1e-9)
    # Двустороннее освещение для OBJ с неоднородным направлением нормалей.
    lambert = np.abs(np.sum(normals * to_light, axis=1))
    brightness = np.clip(.40 + .60 * lambert, .25, 1.)

    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Цветовое небо является фоном изображения, а не частью 3D-ландшафта.
    for y in range(HEIGHT):
        blend = y / HEIGHT
        rgb[y, :, :] = (int(174 + 24 * blend),
                        int(212 - 23 * blend),
                        int(234 - 29 * blend))
    inverse_depth_buffer = np.zeros((HEIGHT, WIDTH), dtype=np.float32)

    # Порядок обхода граней не влияет на корректность перекрытий: работает Z-буфер.
    for index in range(len(faces)):
        if not good[index]:
            continue
        clipped_polygon = clip_near(camera_faces[index])
        if len(clipped_polygon) < 3:
            continue
        base = np.array(MATERIAL_COLORS.get(material_names[index],
                                            MATERIAL_COLORS["stone"]))
        face_color = tuple(np.uint8(np.clip(base * brightness[index], 0, 255)))
        for j in range(1, len(clipped_polygon) - 1):
            rasterize_triangle(rgb, inverse_depth_buffer,
                               np.asarray([clipped_polygon[0],
                                           clipped_polygon[j],
                                           clipped_polygon[j + 1]]), face_color)

    draw_teapot_edges(rgb, inverse_depth_buffer, camera_vertices, pot_faces)
    return Image.fromarray(rgb, mode="RGB")


def add_frame_label(image, time_seconds):
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((14, 12, 208, 43), radius=8, fill=(34, 47, 53))
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        font = ImageFont.truetype(font_path, size=13)
    except OSError:
        font = ImageFont.load_default()
    draw.text((24, 20), f"3D TEAPOT   |   t = {time_seconds:0.1f} s",
              fill=(250, 246, 232), font=font)


def main():
    for filename in ("teapot.obj", "landscape.obj", "timeline.csv"):
        if not (HERE / filename).exists():
            raise FileNotFoundError(f"Отсутствует {filename}: запустите генераторы данных.")

    v, f, m = load_obj(HERE / "teapot.obj", "teapot")
    teapot = (normalize_teapot(v), f, m)
    landscape = load_obj(HERE / "landscape.obj", "stone")
    with (HERE / "timeline.csv").open(newline="", encoding="utf-8") as source:
        timeline = list(csv.DictReader(source))
    if not timeline:
        raise ValueError("Временная сетка пуста")

    frames = []
    for i, sample in enumerate(timeline, start=1):
        frame = render(sample, teapot, landscape)
        add_frame_label(frame, float(sample["time_s"]))
        frames.append(frame)
        print(f"Кадр {i:02d}/{len(timeline)}", end="\r", flush=True)

    frames[0].save(HERE / "preview.png")
    frames[0].save(HERE / "teapot_animation.gif", save_all=True,
                   append_images=frames[1:], duration=round(1000 / FPS),
                   loop=0, disposal=2, optimize=False)
    print(f"\nГотово: teapot_animation.gif ({len(frames)} кадров, {FPS} кадров/с)")


if __name__ == "__main__":
    main()
