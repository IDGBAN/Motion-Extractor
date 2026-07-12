import argparse
import datetime
import os
import sys

import cv2
import numpy as np

DEFAULT_OUTPUT_DIR = "output"

COLORMAPS = {
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "turbo": cv2.COLORMAP_TURBO,
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
}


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
        "--no-preview", action="store_true",
        help="Don't open a preview window while processing.",
    )
    return parser.parse_args()


def resolve_video_source(args):
    """Return the video source to use, prompting interactively if nothing was given."""
    if args.webcam:
        return 0

    if args.input:
        if not os.path.isfile(args.input):
            print(f"Error: input file not found: {args.input}")
            sys.exit(1)
        return args.input

    # No flags at all -- fall back to the original interactive prompt.
    video_path = input("Enter path to video file (or press Enter for webcam): ").strip()
    if video_path and os.path.isfile(video_path):
        return video_path

    print("Using webcam...\nPress Q to exit and save the heatmap.")
    return 0


def default_output_path():
    os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(DEFAULT_OUTPUT_DIR, f"heatmap_{timestamp}.png")


def render_heatmap(heatmap, colormap):
    normalized = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    normalized = np.uint8(normalized)
    return cv2.applyColorMap(normalized, COLORMAPS[colormap])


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
        print("Error: Could not open video source.")
        sys.exit(1)

    fgbg = cv2.createBackgroundSubtractorMOG2(
        history=args.history, varThreshold=args.var_threshold, detectShadows=False
    )

    ret, first_frame = cap.read()
    if not ret:
        print("Error: Could not read first frame.")
        sys.exit(1)

    heatmap = np.zeros(first_frame.shape[:2], dtype=np.float32)
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0

    print("Processing video... (Ctrl+C or Q to stop early and save what you have)")

    def process_frame(frame):
        nonlocal frame_count
        fgmask = fgbg.apply(frame)
        _, motion_mask = cv2.threshold(fgmask, 127, 1, cv2.THRESH_BINARY)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        heatmap[:] += motion_mask
        frame_count += 1

    try:
        process_frame(first_frame)
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            process_frame(frame)

            if not args.no_preview:
                window_title = "Webcam (Press Q to stop)" if is_webcam else "Preview (Press Q to stop)"
                cv2.imshow(window_title, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if not is_webcam and frame_count % 100 == 0:
                if total_frames:
                    pct = 100 * frame_count / total_frames
                    print(f"Processed {frame_count}/{total_frames} frames ({pct:.0f}%)...")
                else:
                    print(f"Processed {frame_count} frames...")
    except KeyboardInterrupt:
        print("\nInterrupted, saving heatmap so far...")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    heatmap_color = render_heatmap(heatmap, args.colormap)
    cv2.imwrite(output_path, heatmap_color)
    print(f"Processed {frame_count} frames.\nHeatmap saved to {output_path}")

    if args.overlay:
        overlay = cv2.addWeighted(first_frame, 0.6, heatmap_color, 0.4, 0)
        overlay_path = os.path.splitext(output_path)[0] + "_overlay.png"
        cv2.imwrite(overlay_path, overlay)
        print(f"Overlay saved to {overlay_path}")


if __name__ == "__main__":
    main()
