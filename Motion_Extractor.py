import argparse
import datetime
import os
import sys
import time

import cv2
import numpy as np

DEFAULT_OUTPUT_DIR = "output"

# The preview is only for a human to watch, so redraw it at most this many times
# per second. Calling imshow/waitKey on every frame pumps the GUI event loop and
# throttles processing to roughly the video's own frame rate; capping the redraw
# rate keeps the window smooth while letting the loop run full speed.
PREVIEW_FPS = 30

COLORMAPS = {
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "turbo": cv2.COLORMAP_TURBO,
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
}

MORPH_KERNEL = np.ones((3, 3), np.uint8)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a motion heatmap from a video file or webcam."
    )
    parser.add_argument(
        "-i", "--input",
        help="Path to a video file. Omit to use the webcam (or get an interactive prompt).",
    )
    parser.add_argument(
        "--webcam", action="store_true",
        help="Use the default webcam instead of a video file.",
    )
    parser.add_argument(
        "-o", "--output",
        help=f"Path to save the heatmap PNG. Defaults to {DEFAULT_OUTPUT_DIR}/heatmap_<timestamp>.png",
    )
    parser.add_argument(
        "--overlay", action="store_true",
        help="Also save the heatmap blended on top of the first video frame.",
    )
    parser.add_argument(
        "--overlay-alpha", type=float, default=0.4, metavar="ALPHA",
        help="Heatmap opacity in the overlay image, between 0 and 1 (default: 0.4).",
    )
    parser.add_argument(
        "--colormap", choices=sorted(COLORMAPS), default="jet",
        help="Colormap used to render the heatmap (default: jet).",
    )
    parser.add_argument(
        "--history", type=int, default=500,
        help="Number of frames MOG2 uses to build its background model (default: 500).",
    )
    parser.add_argument(
        "--var-threshold", type=float, default=16,
        help="MOG2 variance threshold; lower values pick up subtler motion (default: 16).",
    )
    parser.add_argument(
        "--scale", type=float, default=1.0,
        help="Resize factor applied to every frame before processing; "
             "0.5 halves each dimension and roughly quadruples speed (default: 1.0).",
    )
    parser.add_argument(
        "--frame-step", type=int, default=1, metavar="N",
        help="Process every Nth frame and skip the rest, trading detail for speed (default: 1).",
    )
    parser.add_argument(
        "--blur", type=int, default=0, metavar="SIZE",
        help="Gaussian blur kernel applied to the finished heatmap for a smoother look; "
             "must be an odd number, 0 disables it (default: 0).",
    )
    parser.add_argument(
        "--no-preview", action="store_true",
        help="Don't open a preview window while processing.",
    )
    args = parser.parse_args()

    if args.input and args.webcam:
        parser.error("--input and --webcam are mutually exclusive.")
    if args.scale <= 0:
        parser.error("--scale must be greater than 0.")
    if args.frame_step < 1:
        parser.error("--frame-step must be at least 1.")
    if args.blur < 0 or (args.blur > 0 and args.blur % 2 == 0):
        parser.error("--blur must be an odd positive number, or 0 to disable.")
    if not 0 <= args.overlay_alpha <= 1:
        parser.error("--overlay-alpha must be between 0 and 1.")
    return args


def resolve_video_source(args):
    """Return the video source to use, prompting interactively if nothing was given."""
    if args.webcam:
        return 0

    if args.input:
        if not os.path.isfile(args.input):
            sys.exit(f"Error: input file not found: {args.input}")
        return args.input

    # No flags at all -- fall back to the original interactive prompt.
    while True:
        video_path = input("Enter path to video file (or press Enter for webcam): ").strip().strip('"')
        if not video_path:
            print("Using webcam...\nPress Q to exit and save the heatmap.")
            return 0
        if os.path.isfile(video_path):
            return video_path
        print(f"File not found: {video_path}")


def default_output_path():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(DEFAULT_OUTPUT_DIR, f"heatmap_{timestamp}.png")


def scale_frame(frame, scale):
    if scale == 1.0:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def render_heatmap(heatmap, colormap):
    normalized = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    normalized = np.uint8(normalized)
    return cv2.applyColorMap(normalized, COLORMAPS[colormap])


def save_image(path, image):
    if not cv2.imwrite(path, image):
        sys.exit(f"Error: could not write {path}")


def main():
    args = parse_args()
    video_source = resolve_video_source(args)
    is_webcam = video_source == 0

    output_path = args.output or default_output_path()
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        sys.exit("Error: Could not open video source.")

    fgbg = cv2.createBackgroundSubtractorMOG2(
        history=args.history, varThreshold=args.var_threshold, detectShadows=False
    )

    ret, first_frame = cap.read()
    if not ret:
        sys.exit("Error: Could not read first frame.")
    first_frame = scale_frame(first_frame, args.scale)

    heatmap = np.zeros(first_frame.shape[:2], dtype=np.float32)
    frame_count = 0
    frames_read = 1
    total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0) if not is_webcam else 0

    print("Processing video... (Ctrl+C or Q to stop early and save what you have)")

    window_title = "Webcam (Press Q to stop)" if is_webcam else "Preview (Press Q to stop)"
    preview_interval = 1.0 / PREVIEW_FPS
    last_preview = 0.0

    def process_frame(frame):
        nonlocal frame_count
        fgmask = fgbg.apply(frame)
        _, motion_mask = cv2.threshold(fgmask, 127, 1, cv2.THRESH_BINARY)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, MORPH_KERNEL)
        heatmap[:] += motion_mask
        frame_count += 1

    try:
        process_frame(first_frame)
        while True:
            # grab() decodes lazily, so skipped frames cost almost nothing.
            if not cap.grab():
                break
            frames_read += 1
            if (frames_read - 1) % args.frame_step:
                continue
            ret, frame = cap.retrieve()
            if not ret:
                break

            frame = scale_frame(frame, args.scale)
            process_frame(frame)

            if not args.no_preview:
                now = time.monotonic()
                if now - last_preview >= preview_interval:
                    last_preview = now
                    cv2.imshow(window_title, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            if not is_webcam and frame_count % 100 == 0:
                if total_frames:
                    pct = 100 * frames_read / total_frames
                    print(f"Processed {frame_count} frames ({pct:.0f}% of video)...")
                else:
                    print(f"Processed {frame_count} frames...")
    except KeyboardInterrupt:
        print("\nInterrupted, saving heatmap so far...")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not heatmap.any():
        print("Warning: no motion detected; the heatmap will be a single flat color.")

    if args.blur:
        heatmap = cv2.GaussianBlur(heatmap, (args.blur, args.blur), 0)

    heatmap_color = render_heatmap(heatmap, args.colormap)
    save_image(output_path, heatmap_color)
    print(f"Processed {frame_count} frames.\nHeatmap saved to {output_path}")

    if args.overlay:
        overlay = cv2.addWeighted(
            first_frame, 1 - args.overlay_alpha, heatmap_color, args.overlay_alpha, 0
        )
        overlay_path = os.path.splitext(output_path)[0] + "_overlay.png"
        save_image(overlay_path, overlay)
        print(f"Overlay saved to {overlay_path}")


if __name__ == "__main__":
    main()
