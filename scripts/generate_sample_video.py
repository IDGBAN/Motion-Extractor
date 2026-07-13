import os

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
FPS = 60
DURATION_SECONDS = 60
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "input", "sample_video.mp4")


def main():
    rng = np.random.default_rng(seed=42)
    num_shapes = 4
    positions = rng.uniform([50, 50], [WIDTH - 50, HEIGHT - 50], size=(num_shapes, 2))
    velocities = rng.uniform(-4, 4, size=(num_shapes, 2))
    radii = rng.integers(15, 35, size=num_shapes)
    colors = rng.integers(60, 255, size=(num_shapes, 3)).tolist()

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise SystemExit(f"Error: could not open {OUTPUT_PATH} for writing.")

    total_frames = FPS * DURATION_SECONDS
    for _ in range(total_frames):
        frame = np.full((HEIGHT, WIDTH, 3), 20, dtype=np.uint8)

        for i in range(num_shapes):
            positions[i] += velocities[i]

            if positions[i][0] - radii[i] < 0 or positions[i][0] + radii[i] > WIDTH:
                velocities[i][0] *= -1
            if positions[i][1] - radii[i] < 0 or positions[i][1] + radii[i] > HEIGHT:
                velocities[i][1] *= -1

            center = tuple(positions[i].astype(int))
            cv2.circle(frame, center, int(radii[i]), colors[i], -1)

        writer.write(frame)

    writer.release()
    print(f"Sample video written to {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
