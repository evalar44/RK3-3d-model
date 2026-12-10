"""Генерация временной сетки движения чайника, света и наблюдателя."""

import csv
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "timeline.csv"
SAMPLES = 40
FPS = 10

FIELDS = (
    "time_s", "center_x", "center_y", "center_z",
    "model_rx_deg", "model_ry_deg", "model_rz_deg",
    "light_x", "light_y", "light_z",
    "observer_x", "observer_y", "observer_z",
    "look_yaw_deg", "look_pitch_deg", "look_roll_deg",
)


def teapot_scaled_half_height():
    """Вычисление половины высоты модели после нормализации, без констант из OBJ."""
    values = []
    with (BASE / "teapot.obj").open(encoding="utf-8", errors="replace") as source:
        for line in source:
            if line.startswith("v "):
                values.append(tuple(float(v) for v in line.split()[1:4]))
    spans = [max(p[axis] for p in values) - min(p[axis] for p in values)
             for axis in range(3)]
    return 0.5 * spans[1] * (3.65 / max(spans))


def make_row(index, half_height):
    t = index / FPS
    phase = 2 * math.pi * index / SAMPLES

    # Центр геометрии чайника (не точка опоры).
    center = (0.045 * math.sin(phase),
              1.755 + half_height + 0.025 * math.sin(phase),
              0.045 * (1 - math.cos(phase)))
    angles = (2 * math.sin(phase),
              360 * index / SAMPLES,
              1.5 * math.cos(phase))
    light = (6 * math.cos(phase + .3),
             7.5 + 1.3 * math.sin(phase),
             6 * math.sin(phase + .3))

    # Плавное перемещение камеры по дуге с замкнутой траекторией.
    camera_angle = 0.9 + .44 * math.sin(phase)
    observer = (8.6 * math.cos(camera_angle),
                4.3 + .28 * math.sin(phase),
                8.6 * math.sin(camera_angle))
    target = (0, 1.25, 0)
    delta = [target[j] - observer[j] for j in range(3)]
    yaw = math.degrees(math.atan2(delta[0], delta[2]))
    pitch = math.degrees(math.atan2(delta[1], math.hypot(delta[0], delta[2])))
    camera_angles = (yaw, pitch, .8 * math.sin(phase))

    values = (t, *center, *angles, *light, *observer, *camera_angles)
    return {field: round(value, 4) for field, value in zip(FIELDS, values)}


def main():
    half_height = teapot_scaled_half_height()
    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for i in range(SAMPLES):
            writer.writerow(make_row(i, half_height))
    print(f"Создан {OUT.name}: {SAMPLES} отсчётов, Δt={1 / FPS} с")


if __name__ == "__main__":
    main()
