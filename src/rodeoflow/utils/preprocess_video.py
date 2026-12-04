import cv2
from tqdm import tqdm
from pathlib import Path

def flip_vid(vid_orig, horizontal=False, vertical=False):
    vid_orig = Path(vid_orig)
    output = vid_orig.with_name(vid_orig.stem + "_flipped.mp4")
    # Reuse an existing flipped video.
    if output.exists():
        print("Video already flipped, skipping...")
        return str(output)
    # Read the original video properties.
    cap = cv2.VideoCapture(str(vid_orig))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Could not open video: {vid_orig}")
    try:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        vidlength = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Preserve the original frame dimensions and frame rate.
        vid_flipped = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))
        try:
            if not vid_flipped.isOpened():
                raise IOError(f"Could not create flipped video: {output}")
            print(f"Flipping video {vid_orig}")
            with tqdm(total=vidlength) as pbar:
                while True:
                    ok, current_frame = cap.read()
                    if not ok:
                        break
                    # Flip the image along the selected axis or axes.
                    if horizontal:
                        current_frame = cv2.flip(current_frame, 1)
                    if vertical:
                        current_frame = cv2.flip(current_frame, 0)
                    vid_flipped.write(current_frame)
                    pbar.update(1)
        finally:
            vid_flipped.release()
    finally:
        cap.release()
    return str(output)

def crop_vid(vid_orig, crop):
    vid_orig = Path(vid_orig)
    output = vid_orig.with_name(vid_orig.stem + "_cropped.mp4")
    top, bottom, left, right = [int(c) for c in crop]
    # Read the original video properties.
    cap = cv2.VideoCapture(str(vid_orig))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Could not open video: {vid_orig}")

    try:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        vidlength = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Check that the crop boundaries lie within the original frame.
        if not (0 <= top < bottom <= frame_height and 0 <= left < right <= frame_width):
            raise ValueError(
                f"Invalid crop boundaries {crop} for a video of size "
                f"{frame_width} × {frame_height} pixels.")
        # Use the dimensions of the cropped frames for the output video.
        width = right - left
        height = bottom - top
        if width % 2 or height % 2:
            raise ValueError("Please select an even crop width and height for MP4 encoding.")
        # Preserve the original frame rate, including fractional frame rates.
        vid_cropped = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        try:
            if not vid_cropped.isOpened():
                raise IOError(f"Could not create cropped video: {output}")
            print("Cropping video...")
            with tqdm(total=vidlength) as pbar:
                while True:
                    ok, current_frame = cap.read()
                    if not ok:
                        break
                    cropped_frame = current_frame[top:bottom, left:right]
                    vid_cropped.write(cropped_frame)
                    pbar.update(1)
        finally:
            vid_cropped.release()
    finally:
        cap.release()
    return str(output)

def get_video_for_marker(marker_file: Path, dlc_dir: Path):
        VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
        """
        Return the single video in dlc_dir matching the marker file.
        Assumes 0 or 1 matching video per marker.
        Match rule: video filename starts with the marker name portion before 'DLC' (case-insensitive).
        """

        marker_file = Path(marker_file)
        dlc_dir = Path(dlc_dir)

        if marker_file.suffix.lower() != ".h5":
            raise ValueError(f"Expected .h5 marker file, got: {marker_file}")

        base = marker_file.stem
        lower_base = base.lower()
        i = lower_base.find("dlc")
        if i == -1:
            i = lower_base.find("_lp_mousebody")
        prefix = base[:i] if i != -1 else base
        prefix = prefix.rstrip("_-. ")

        candidates = [
            p for p in dlc_dir.parent.iterdir()
            if (p.is_file()
                and p.suffix.lower() in VIDEO_EXTS
                and p.name.startswith(prefix)
                and "labeled" not in p.name
            )
        ]

        if not candidates:
            raise FileNotFoundError(f"No video starting with '{prefix}' in {dlc_dir.parent}")

        if len(candidates) > 1:
            raise RuntimeError(
                f"Expected at most one video for '{marker_file.name}', found: {[c.name for c in candidates]}")

        return candidates[0]


def video_info(video_path: Path | str):
        """
        Open a video and return (fps, width, height, cap).
        Caller owns 'cap' and should release it when done.
        Raises OSError if the file cannot be opened or has invalid properties.
        """
        video_path = str(video_path)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise OSError(f"Failed to open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0:
            raise OSError(f"Invalid FPS ({fps}) for: {video_path}")

        if width <= 0 or height <= 0:
            cap.release()
            raise OSError(f"Invalid frame size {width}x{height} for: {video_path}")

        return float(fps), width, height, cap