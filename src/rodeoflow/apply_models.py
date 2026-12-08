"""
Author: @Jakob Faust
Date: 10.10.2026

Includes Lighning pose and Deeplabcut wrappers for predicting keypoints on face and body.
Includes automatic download of models.
Inlcudes a custom video writer for exporting both DLC and LP labeled videos.
"""

from abc import ABC, abstractmethod
import os
import shutil
import subprocess
import tempfile
import traceback
import urllib.request
import warnings
import zipfile
from contextlib import nullcontext
from pathlib import Path

from tqdm.auto import tqdm

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
# Modern, device-agnostic autocast import
from torch.amp import autocast


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_autocast(device):
    return autocast(device_type=device) if device in ["cuda", "cpu"] else nullcontext()


def download_models(models_dir):
    models_dir = Path(models_dir)
    expected_cfg = models_dir / "face" / "dlc" / "project_config.yaml"

    if not expected_cfg.exists():
        models_dir.mkdir(parents=True, exist_ok=True)
        download_file = models_dir.parent / "rodeoflow_models_temp.zip"

        print("Downloading models...")
        nextcloud_url = "https://umg.files.academiccloud.de/s/F2BAgZM4SBDJBtn/download"
        try:
            urllib.request.urlretrieve(nextcloud_url, download_file)
        except Exception as e:
            print(f"Download failed: {e}")
            return None

        print(f"Unzipping models to {models_dir.parent}...")
        with zipfile.ZipFile(download_file) as mf_models:
            mf_models.extractall(models_dir.parent)

        if download_file.exists():
            download_file.unlink()

        # Safely move contents from the extracted folder into models_dir without deleting models_dir itself
        nested_dir = models_dir.parent / "rodeoflow_models"
        if nested_dir.exists() and nested_dir != models_dir:
            for item in nested_dir.iterdir():
                target_item = models_dir / item.name
                if target_item.exists():
                    if target_item.is_dir():
                        shutil.rmtree(target_item)
                    else:
                        target_item.unlink()
                shutil.move(str(item), str(models_dir))
            nested_dir.rmdir()

        print("...done")

    return dict(
        cfg_body_dlc = models_dir / "body/dlc/project_config.yaml",
        model_body_dlc = models_dir / "body/dlc/dlc-models-pytorch/iteration-1/MouseBodySep9-trainset95shuffle3/train/snapshot-best-260.pt",
        cfg_body_lp = models_dir / "body/lp/config.yaml",
        model_body_lp = models_dir / "body/lp/epoch=79-step=20000-best.ckpt",
        cfg_face_dlc = models_dir / "face/dlc/project_config.yaml",
        model_face_dlc = models_dir / "face/dlc/dlc-models-pytorch/iteration-0/MouseFaceAug21-trainset95shuffle2/train/snapshot-best-170.pt",
    )


def detect_engine(cfg_path):
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    if (os.path.basename(cfg_path).startswith('pytorch_')
        or cfg.get('engine') == 'pytorch'):
        return 'pytorch'
    return None


# --------------------------------------------------------------------------
# Labeled video rendering (shared by LP and DLC)
# --------------------------------------------------------------------------

def _reencode_h264(src, dst, crf=20):
    """Re-encode to browser/Slack/PowerPoint-friendly H.264. Returns dst, or None on failure."""
    try:
        import imageio_ffmpeg
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-i", str(src),
                # libx264 + yuv420p needs even dimensions
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", str(crf), "-movflags", "+faststart",
                str(dst),
            ],
            check=True,
        )
        dst = Path(dst)
        return dst if dst.is_file() and dst.stat().st_size > 0 else None
    except Exception as exc:
        warnings.warn(
            f"H.264 re-encode failed ({type(exc).__name__}: {exc}); "
            "keeping the mp4v video.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def write_labeled_video(
    video_path, preds_df, out_path,
    pcutoff=0.1, radius=3, draw_names=False, h264=False, progress=True,
):
    """
    Draw keypoints from a DLC-style predictions DataFrame onto a video.

    preds_df: MultiIndex columns (scorer, bodypart, coord) with coords x / y / likelihood.
    The video is rendered into a temp dir and only moved to out_path once complete,
    so a crash never leaves a half-written file behind.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cols = preds_df.columns
    scorer = cols.get_level_values(0)[0]
    bodyparts = list(dict.fromkeys(cols.get_level_values(1)))

    names, X, Y, L = [], [], [], []
    for bp in bodyparts:
        try:
            x = preds_df[(scorer, bp, "x")].to_numpy(float)
            y = preds_df[(scorer, bp, "y")].to_numpy(float)
            l = preds_df[(scorer, bp, "likelihood")].to_numpy(float)
        except KeyError:
            continue
        names.append(bp); X.append(x); Y.append(y); L.append(l)
    if not names:
        raise ValueError("No (x, y, likelihood) triplets found in predictions.")
    X, Y, L = (np.stack(a, axis=1) for a in (X, Y, L))  # (T, K)

    # same look as LP's "cool" colormap
    colors = cv2.applyColorMap(
        np.linspace(0, 255, len(names)).astype(np.uint8).reshape(-1, 1),
        cv2.COLORMAP_COOL,
    )[:, 0, :]
    colors = [tuple(int(c) for c in col) for col in colors]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nframes = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(preds_df))

    with tempfile.TemporaryDirectory(prefix="rodeoflow_label_") as temp_dir:
        raw_path = Path(temp_dir) / "raw.mp4"
        writer = cv2.VideoWriter(
            str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
        if not writer.isOpened():
            cap.release()
            raise IOError(f"Could not open writer: {raw_path}")

        n_written = 0
        try:
            for i in tqdm(range(nframes), desc=f"Labeling {Path(video_path).name}",
                          unit="frame", disable=not progress):
                ok, frame = cap.read()
                if not ok:
                    break
                valid = np.isfinite(X[i]) & np.isfinite(Y[i]) & (L[i] >= pcutoff)
                for k in np.flatnonzero(valid):
                    c = (int(round(X[i, k])), int(round(Y[i, k])))
                    cv2.circle(frame, c, radius, colors[k], -1, cv2.LINE_AA)
                    if draw_names:
                        cv2.putText(frame, names[k], (c[0] + 5, c[1] - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[k], 1, cv2.LINE_AA)
                writer.write(frame)
                n_written += 1
        finally:
            cap.release()
            writer.release()

        if n_written == 0 or not raw_path.is_file() or raw_path.stat().st_size == 0:
            raise RuntimeError("No frames were written to the labeled video.")

        final_tmp = raw_path
        if h264:
            final_tmp = _reencode_h264(raw_path, Path(temp_dir) / "h264.mp4") or raw_path
        shutil.move(str(final_tmp), str(out_path))

    return str(out_path)


def render_labeled_video(video_file, preds_h5, labeled_mp4, overwrite=False, **kwargs):
    """
    Render a labeled video from a saved predictions H5, reusing an existing one unless
    overwrite=True. Never raises: on failure it warns and returns None, because the
    predictions are already saved and rendering can be retried without re-predicting.
    """
    labeled_mp4 = Path(labeled_mp4)
    if not overwrite and labeled_mp4.is_file() and labeled_mp4.stat().st_size > 0:
        print(f"Using existing labeled video: {labeled_mp4}")
        return str(labeled_mp4)

    try:
        predictions = pd.read_hdf(preds_h5)
        write_labeled_video(video_file, predictions, labeled_mp4, **kwargs)
        print(f"Labeled video saved: {labeled_mp4}")
        return str(labeled_mp4)
    except Exception as exc:
        traceback.print_exc()
        warnings.warn(
            f"Tracking H5 is saved at {preds_h5}, but labeled "
            f"video creation failed: {type(exc).__name__}: {exc}. "
            "Run again with overwrite=False to retry rendering "
            "without repeating prediction.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


# --------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------

class KeypointEngine(ABC):
    @abstractmethod
    def load_model_cfg(self, model_cfg_path):
        ...

    @abstractmethod
    def detect_keypoints(self,
        video_file: str,
        out_dir: str,
        make_labeled_video: bool = False,
        overwrite: bool = False
    ) -> tuple[str | None, str | None]:
        """
        Returns (predictions_h5_path, labeled_video_path).
        Labeled videos are written to the parent of out_dir.
        labeled_video_path is None if no video was requested or rendering failed.
        """
        ...


class LPDetector(KeypointEngine):
    def __init__(self, model_cfg_path, model_path=None):
        self.model_cfg_path = Path(model_cfg_path)
        self.model_path = Path(model_path) if model_path is not None else None
        self.model_dir = self.model_cfg_path.parent
        self.device = get_device()
        self._model = None
        torch.set_float32_matmul_precision("high")
        print(f"using device: {self.device}")

    def load_model_cfg(self, model_cfg_path):
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(model_cfg_path)
        cfg.model.backbone = cfg.model.get("backbone", "resnet50")
        cfg.model.pretrained = False
        return cfg

    def _pick_reader(self):
        forced = os.environ.get("LP_VIDEO_READER")  # "dali" or "opencv" to override
        if forced:
            return forced
        return "opencv"  # safe default

    def _get_model(self):
        '''
        Load the LP model from the config and checkpoint.
        If self.model_path is provided, it will be used as the checkpoint; otherwise, the latest .ckpt in the model_dir will be used.
        The model is cached in self._model to avoid reloading.

        We need this fucntion since to keep the model download folder structure compatible with LP, we have to symlink/copy the .ckpt into the expected subfolder.
        '''
        if self._model is None:
            from lightning_pose.api.model import Model

            model = Model.from_dir(model_dir=self.model_dir)  # checkpoint not loaded yet
            model_name = model.cfg.model.model_name

            # 1) explicit weights file/dir, 2) .ckpt next to config.yaml
            src = None
            if self.model_path is not None:
                p = Path(self.model_path)
                if p.is_file():
                    src = p
                elif p.is_dir():
                    cands = sorted(p.glob("*.ckpt"))
                    src = cands[-1] if cands else None
            if src is None:
                cands = sorted(self.model_dir.glob("*.ckpt"))  # non-recursive
                src = cands[-1] if cands else None
            if src is None:
                raise FileNotFoundError(
                    f"No .ckpt found (model_path={self.model_path}, model_dir={self.model_dir})"
                )

            ckpt_dir = self.model_dir / "tb_logs" / model_name / "version_1" / "checkpoints"
            if not any(ckpt_dir.glob("*.ckpt")):
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                target = ckpt_dir / src.name
                try:
                    target.symlink_to(src.resolve())
                except OSError:
                    shutil.copy2(src, target)

            self._model = model
        return self._model

    def lp_csv_to_dlc_h5(self, csv_path, out_h5=None, scorer_name="heatmap_tracker"):
        raw = pd.read_csv(csv_path, dtype=str, low_memory=False)
        bodyparts_row = raw.iloc[0]
        coords_row    = raw.iloc[1]

        pred_cols, keep_cols = [], []
        for j, col in enumerate(raw.columns):
            if col == "scorer":
                continue
            bp  = str(bodyparts_row.iloc[j]).strip()
            crd = str(coords_row.iloc[j]).strip().lower()
            pred_cols.append((scorer_name, bp, crd))
            keep_cols.append(col)

        df = raw.iloc[2:].copy()
        df["scorer"] = pd.to_numeric(df["scorer"], errors="coerce")
        df = df.set_index("scorer").rename_axis("frame")
        df = df[keep_cols].apply(pd.to_numeric, errors="coerce")
        df.columns = pd.MultiIndex.from_tuples(pred_cols, names=["scorer", "bodyparts", "coords"])

        if out_h5 is None:
            out_h5 = Path(csv_path).with_suffix(".h5")
        df.to_hdf(out_h5, key="df_with_missing", mode="w")
        return str(out_h5)

    def detect_keypoints(
        self,
        video_file: str,
        out_dir: str,
        make_labeled_video: bool = False,
        overwrite: bool = False,
        prediction_suffix: str = "",
    ):
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        vid_stem = Path(video_file).stem
        base = vid_stem + prediction_suffix
        preds_csv = out_path / f"{base}.csv"
        preds_h5 = out_path / f"{base}.h5"
        labeled_mp4 = out_path.parent / f"{base}_labeled.mp4"

        run_prediction = overwrite or not (preds_csv.is_file() or preds_h5.is_file())
        if run_prediction:
            model = self._get_model()
            reader = self._pick_reader()
            with torch.no_grad():
                with get_autocast(self.device):
                    result = model.predict_on_video_file(
                        video_file=str(video_file),
                        output_dir=str(out_path),
                        compute_metrics=False,
                        generate_labeled_video=False,
                        reader=reader,
                    )       
            raw_csv = Path(getattr(result, "csv_file", out_path / f"{vid_stem}.csv"))
            if raw_csv.is_file() and raw_csv != preds_csv:
                shutil.move(str(raw_csv), str(preds_csv))

            if not preds_csv.is_file():
                raise FileNotFoundError(
                    f"LP did not create the prediction CSV: {preds_csv}"
                )

        # 2. Save analysis-ready H5 before any optional video rendering
        if run_prediction or not preds_h5.is_file():
            self.lp_csv_to_dlc_h5(str(preds_csv), out_h5=preds_h5)
        print(f"Tracking H5 ready: {preds_h5}")

        # 3. Render optional labeled video via your shared OpenCV renderer
        video_result = None
        if make_labeled_video:
            video_result = render_labeled_video(
                video_file, preds_h5, labeled_mp4, overwrite=overwrite
            )

        return str(preds_h5), video_result


class DLCDetector(KeypointEngine):
    def __init__(self, model_cfg_path, model_path, shuffle=3):
        self.model_path = model_path
        self.model_cfg = model_cfg_path
        self.shuffle = shuffle
        self.device = get_device()
        print(f"using device: {self.device}")

    def load_model_cfg(self, model_cfg_path):
        return os.path.join(model_cfg_path, "config.yaml")

    def _find_h5(self, video_file, out_dir):
        """Newest DLC prediction H5 for this video/shuffle, or None."""
        vid_stem = Path(video_file).stem
        candidates = sorted(
            (p for p in Path(out_dir).glob(f"{vid_stem}*shuffle{self.shuffle}*.h5")
                if p.is_file() and not p.stem.endswith("_rodeoflow")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None

    def detect_keypoints(self,
        video_file, out_dir,
        make_labeled_video = False,
        overwrite = False):

        from deeplabcut.compat import analyze_videos
        from deeplabcut.core.engine import Engine

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Predict (skipped if an H5 already exists and overwrite=False, same as LP).
        preds_h5 = self._find_h5(video_file, out_dir)
        if overwrite or preds_h5 is None:
            with torch.no_grad():
                with get_autocast(self.device):
                    analyze_videos(
                        config=self.model_cfg,
                        videos=[video_file],
                        shuffle=self.shuffle,
                        videotype=None,
                        destfolder=str(out_dir),
                        engine=Engine.PYTORCH,
                        modelprefix=os.path.dirname(self.model_cfg),
                        device=str(self.device) if self.device in ['cuda', 'mps'] else None,
                    )
            preds_h5 = self._find_h5(video_file, out_dir)
            if preds_h5 is None:
                raise FileNotFoundError(
                    f"DLC h5 output file for video {Path(video_file).stem} not found in {out_dir}"
                )
        print(f"Tracking H5 ready: {preds_h5}")

        # 2. Render the optional labeled video (outside no_grad/autocast: pure OpenCV).
        video_result = None
        if make_labeled_video:
            labeled_mp4 = out_dir.parent / f"{preds_h5.stem}_labeled.mp4"
            video_result = render_labeled_video(
                video_file, preds_h5, labeled_mp4, overwrite=overwrite
            )

        return str(preds_h5), video_result
