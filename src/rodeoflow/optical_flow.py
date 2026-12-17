'''
Author: @Jakob Faust
Date: 09.10.2026

Optical Flow class that abstracts
    1) GPU: OpenCV Farneback Optical Flow (https://docs.opencv.org/3.4/d4/dee/tutorial_optical_flow.html) with cuda support
    2) CPU: OpenCV DIS Optical flow (https://doi.org/10.48550/arXiv.1603.03590, https://docs.opencv.org/3.4/da/d06/classcv_1_1optflow_1_1DISOpticalFlow.html)

Both implementations share the same BaseOF interface to allow seamless switching between GPU Farneback and CPU DIS based approaches.
The interface also provides an easy way for integrating other optical flow algorithms into the package. 

The Farneback implementation is optimized to run on a Nvidia GPU with cuda support concentrating on efficient host-device data transfer:
We have two seperate GPU streams communicating via events.
The first stream handles copying to and from GPU storage, the second stream performs actual GPU calculations.
This results in asynchronous and highly performant Optical Flow Calculations. 

The DIS implementation concentrates on vectorizing operations on CPUs. 
'''

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from tqdm import tqdm
from pathlib import Path
import cv2
import time
from scipy import sparse
import queue
import threading
from collections import deque
import torch
import torch.nn.functional as F


from PytorchFarneback import farneback_flow, poly_expansion_kernels, pick_device

from rodeoflow.nmf import NMFBuilder


class BaseOF(ABC):
    """Common base for all optical-flow backends.
 
    Following functions are shared in this interface (so every backend behaves identically) - no matter which optical flow implementation is chosen:
      * downsample_factor validation
      * video opening / metadata (open_video, close, video_info)
      * grayscale preprocessing (to_gray): gray -> optional resize -> optional CLAHE -> optional blur
      * mask validation / resizing (_prepare_masks)
      * anchors
      * the result (pack_result)
 
    Optical flow result of run() methods in optical flow implementations (all float32 numpy arrays, T = number of flow pairs, M = number of masks):
        diff:      (T, M)           mean abs frame difference per mask
        mag:       (T, M)           magnitude of the mean flow vector per mask, in NATIVE-resolution pixels
        ang:       (T, M)           angle of the mean flow vector per mask, radians (atan2(v, u))
        flow_grid: (T, 2, gh, gw)   flow on a coarse grid in NATIVE-resolution pixels, or None if save_vectors is False
    """
 
    def __init__(self, downsample_factor=1, clahe=True, blur=False, save_vectors=False,
                 downsample_save_factor=8):
        self.downsample_factor = self._validate_downsample(downsample_factor)
        self.save_vectors = save_vectors
        self.downsample_save_factor = downsample_save_factor
 
        # preprocessing (blur and clahe)
        self.use_blur = blur
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None
 
        # video state
        self.cap = None
        self.video_path = None
        self.start = 0
        self.nframes = 0
        self.fps = 0.0
        self.height = self.width = 0
        self.height_ds = self.width_ds = 0
 
        self.anchors = None
 
    # ---------------------------- validation --------------------------------------
    @staticmethod
    def _validate_downsample(f):
        """"
        Just checks that the downsample factor is a multiple of 2 (or is 1).
        Arguments
        =========
        f : downsample factor
        Returns
        =======
        is_valid (bool) : f is a multiple of 2 (or is 1)
        """
        if f < 1 or (f != 1 and f % 2 != 0):
            print(f"downsample_factor must be 1 or a multiple of 2, got {f}; using 1")
            return 1
        return int(f)
 
    # ----------------------------- video -------------------------------------
    def open_video(self, video_path, start=0, end=None):
        """
        Opens video, reads metadata and positions the capture at `start` (no frame is consumed).
        Arguments
        =========
        video_path : str or Path
        start : int, optional
        end : int, optional
        Returns
        =======
        None
        """
        self.close()
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            self.cap = None
            raise RuntimeError(f"Cannot open video {video_path}")
        self.video_path = Path(video_path)
        self.start = start
        if start:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.nframes = total if end is None else min(end, total)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.height_ds = self.height // self.downsample_factor
        self.width_ds = self.width // self.downsample_factor
 
    def close(self):
        if getattr(self, "cap", None) is not None:
            self.cap.release()
            self.cap = None
 
    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
 
    def video_info(self):
        """
        Get metadata about the current video.

        Returns
        =========
        (nframes, fps, height, width) : tuple
        """
        return self.nframes, self.fps, self.height, self.width
 
    # ----------------------------- preprocessing -------------------------------------
    def to_gray(self, frame_bgr, size=None):
        """
        Takes a BGR frame and returns a uint8 grayscale image, optionally resized to `size=(w, h)` before applying contrast boosting and bluring.

        Arguments
        =========
        frame_bgr : np.ndarray
            BGR frame to be converted to grayscale.
        size : tuple, optional
            If provided, the frame will be resized to this size (width, height) before applying CLAHE and blurring.
            Pass None to skip resizing.
        Returns
        =======
        gray_frame : np.ndarray
        """
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if size is not None and (g.shape[1], g.shape[0]) != tuple(size):
            g = cv2.resize(g, tuple(size), interpolation=cv2.INTER_AREA)
        if self._clahe is not None:
            g = self._clahe.apply(g)
        if self.use_blur:
            g = cv2.GaussianBlur(g, (3, 3), 0)
        return g
 
    def _prepare_masks(self, masks, resize=False):
        """
        Takes facial masks, validates their shape, transposes if needed, converts to float32 and optionally resizes them to the downsampled compute resolution.

        Arguments
        =========
        masks : list of np.ndarray
            List of masks to be validated and processed.
        resize : bool, optional
            If True, the masks will be resized to the downsampled compute resolution.
        Returns
        =======
        A tuple of:
        processed_masks : list of np.ndarray
            List of processed masks, each of shape (h, w) and dtype float32.
        px_per_mask : np.ndarray
            Array of pixel counts per mask, shape (M,).
        """
        if self.height == 0 or self.width == 0:
            raise RuntimeError("call open() before set_masks() (video size is needed)")
        out = []
        for m in masks:
            m = np.asarray(m)
            if m.shape != (self.height, self.width):
                m = m.T
            if m.shape != (self.height, self.width):
                raise ValueError(f"Mask shape {m.shape} mismatch with video {(self.height, self.width)}")
            m = m.astype(np.float32)
            if resize and self.downsample_factor > 1:
                m = cv2.resize(m, (self.width_ds, self.height_ds), interpolation=cv2.INTER_AREA)
            out.append(m)
        px = np.array([max(float(m.sum()), 1.0) for m in out], dtype=np.float32)
        return out, px
 
    def set_anchors(self, anchors: pd.DataFrame):
        """
        Sets facial anchors for Optical Flow inferred dynamical  NMF masks.

        Arguments
        =========
        anchors : pd.DataFrame
            DataFrame containing facial anchor points with columns: 'nosetip', 'tearduct', 'mouthtip', 'chin', 'forehead'.
        Returns
        =======
        None
        """
        nosetip = anchors["nosetip"].values
        tearduct = anchors["tearduct"].values
        mouth = anchors["mouthtip"].values
        chin = anchors["chin"].values
        forehead = anchors["forehead"].values
        whiskerpad_center = np.vstack([nosetip, tearduct, mouth]).mean(axis=0)
        self.anchors = np.array([nosetip, whiskerpad_center, mouth, chin, tearduct, forehead])
 

    def pack_result(self, mean_u, mean_v, diff, flow_grid=None, flow_scale=1.0):
        """
        Packs the optical flow results into a dictionary format to ensure consistency across different backends.

        Arguments
        =========
        mean_u : np.ndarray
            Mean flow in the x-direction per mask, shape (T, M).
        mean_v : np.ndarray
            Mean flow in the y-direction per mask, shape (T, M).
        diff : np.ndarray
            Mean absolute frame difference per mask, shape (T, M).
        flow_grid : np.ndarray or None, optional
            Coarse flow grid in compute-resolution pixels, shape (T, 2, gh, gw), or None if not saved.
        flow_scale : float, optional
            Scale factor to convert compute-resolution pixels to native-resolution pixels. Default is 1.0.
        Returns
        =======
        result : dict
            Dictionary containing the packed optical flow results with keys:
            - 'diff': Mean absolute frame difference per mask, shape (T, M).
            - 'mag': Magnitude of the mean flow vector per mask in native-resolution pixels
            - 'ang': Angle of the mean flow vector per mask in radians.
            - 'flow_grid': Coarse flow grid in native-resolution pixels, shape (T, 2, gh, gw), or None if not saved.
        """
        mean_u = np.asarray(mean_u, dtype=np.float32)
        mean_v = np.asarray(mean_v, dtype=np.float32)
        out = dict(
            diff=np.asarray(diff, dtype=np.float32),
            mag=(np.hypot(mean_u, mean_v) * flow_scale).astype(np.float32),
            ang=np.arctan2(mean_v, mean_u).astype(np.float32),
            flow_grid=None,
        )
        if self.save_vectors and flow_grid is not None:
            out["flow_grid"] = (np.asarray(flow_grid, dtype=np.float32) * flow_scale).astype(np.float32)
        return out
 
    # ------------------------------ backend interface ------------------------------------
    @abstractmethod
    def set_masks(self, masks: list):
        """
        Takes face-region masks and converts them to the backend's native format (call after open()).
        This might be numpy arrays, torch tensors, or other backend-specific data structures.
        """
 
    @abstractmethod
    def open(self, video_path: str, start=0, end=None):
        """
        Opens the video (usually: self.open_video(...) + backend-specific setup).
        Backend specific setup might include allocating GPU memory, initializing optical flow parameters, etc.
        """
 
    @abstractmethod
    def run(self) -> dict:
        """
        Main execution function for the optical flow backend.
        Runs optical flow on all frames and returns pack_result(...).
        """

    @abstractmethod
    def compute_flow_pairs(self, prev_frames: list[np.ndarray], cur_frames: list[np.ndarray]) -> np.ndarray:
        """
        Computes dense optical flow for arbitrary pairs of BGR frames using the backend's exact grayscale
        preprocessing and whisker suppression, without temporal smoothing or warm-start propagation.

        Arguments
        =========
        prev_frames : list of np.ndarray
            List of N BGR frames at time t - 1, each of shape (height, width, 3).
        cur_frames : list of np.ndarray
            List of N BGR frames at time t, each of shape (height, width, 3).
        Returns
        =======
        flows : np.ndarray
            Dense optical flow array of shape (N, h_compute, w_compute, 2) and dtype float32, scaled to
            native-resolution pixels per frame.
        """

# --------------------------------------------------------------------------------------------------------------------------------------------------------------
# Pytorch Farneback implementation
# According to 'Two Frame Motion Estimation Based on Polynomial Expansion' (Farneback, 2003)
# Based on the OpenCV implementation (cv2.cuda_FarnebackOpticalFlow) but with a custom PyTorch implementation for easier usage without openCV with cuda support.
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
class TorchFarnebackOF(BaseOF):
    def __init__(
        self,
        config_args=None,
        n_iters=4,
        downsample_factor="auto",
        target_width=640,
        batch_size=16,
        device="auto",
        fine_iters=2,
        suppress_whiskers=True,
        noise_floor_ratio=0.0006,
        clahe=False,
        blur=False,
        save_vectors=False,
        downsample_save_factor=8,
        motion_model="translation",
    ):
        self._auto_ds = downsample_factor in ("auto", None)
        init_ds = 1 if self._auto_ds else downsample_factor
        super().__init__(
            downsample_factor=init_ds,
            clahe=clahe,
            blur=blur,
            save_vectors=save_vectors,
            downsample_save_factor=downsample_save_factor,
        )
        self.motion_model = motion_model
        self.cfg = config_args or {}
        self.n_iters = self.cfg.get("numIters", n_iters)
        self.pyr_scale = self.cfg.get("pyrScale", 0.5)
        self.batch_size = batch_size
        self.fine_iters = fine_iters
        self.device = pick_device(device)
        self.suppress_whiskers = suppress_whiskers
        self.target_width = int(target_width)
        self.noise_floor_ratio = float(noise_floor_ratio)

        # Calibrated dynamically in open() once video resolution is known
        self.num_levels = self.cfg.get("numLevels", 5)
        self.win_size = self.cfg.get("winSize", 31)
        self.poly_n = self.cfg.get("polyN", 7)
        self.poly_sigma = self.cfg.get("polySigma", 2.2)
        self.whisker_k = 7
        self.poly_filters = None
        self.masks_mat = None
        self.px_per_mask = None

    def _calibrate_spatial_scales(self):
        """
        Initialises several paramaters for the optical flow computation based on the video resolution and target width.
        Target width is chosen to ensure that the optical flow computation is efficient while maintaining sufficient detail for accurate flow estimation.
        
        Following parameters are calibrated:
        - downsample_factor: The factor by which the video frames will be downsampled for optical flow computation.
        - height_ds and width_ds: The downsampled dimensions of the video frames.
        - win_size: The size of the window used for optical flow computation.
            This is scaled based on the downsampled width to ensure that the window size is appropriate for the resolution of the downsampled frames.
        - poly_n and poly_sigma: Parameters for the polynomial expansion used in farneback optical flow.
            These are also scaled based on the downsampled width to ensure that the polynomial expansion is appropriate for the resolution of the downsampled frames.
        - poly_filters: The polynomial expansion kernels generated based on the poly_n and poly_sigma parameters
        - num_levels: The number of pyramid levels used in the optical flow computation.
            This is calculated based on the downsampled width to ensure that the pyramid levels are appropriate for the resolution of the downsampled frames.
        - whisker_k: The size of the kernel used for whisker suppression in the optical flow computation.
            This is scaled based on the downsampled width to ensure that the kernel size is appropriate for the resolution of the downsampled frames.

        Info
        =====
        The calibration is meant to ensure that the optical flow computation is efficient and accurate across different video resolutions by adapting the parameters based on the downsampled dimensions of the video frames.
        """
        if self._auto_ds:
            self.downsample_factor = max(1, int(round(self.width / float(self.target_width))))
            self.height_ds = self.height // self.downsample_factor
            self.width_ds = self.width // self.downsample_factor

        s = self.width_ds / 640.0
        self.win_size = int(self.cfg.get("winSize", max(15, int(round(31 * s)) | 1))) | 1
        self.poly_n = int(self.cfg.get("polyN", max(5, int(round(7 * s)) | 1))) | 1
        self.poly_sigma = float(self.cfg.get("polySigma", max(1.5, 2.2 * s)))
        self.poly_filters = poly_expansion_kernels(self.poly_n, self.poly_sigma, self.device)
        self.num_levels = int(self.cfg.get("numLevels", max(3, int(round(np.log2(self.width_ds / 20.0))))))
        self.whisker_k = max(5, int(round(7 * s)) | 1)

    def open(self, video_path: str, start=0, end=None):
        """
        Opens a video file and calibrates the spatial scales for optical flow computation based on the video resolution and target width.

        Arguments
        =========
        video_path : str
            Path to the video file to be opened.
        start : int, optional
            The starting frame index for processing. Default is 0.
        end : int, optional
            The ending frame index for processing. If None, the entire video will be processed. Default is None.
        Returns
        =======
        None
        """
        self.open_video(video_path, start=start, end=end)
        self._calibrate_spatial_scales()

    def set_masks(self, masks: list[np.ndarray]):
        """
        Sets facial masks for optical flow computation and prepares them for processing by converting them to torch tensors
        and optionally resizing them to the downsampled compute resolution.

        Arguments
        =========
        masks : list of np.ndarray
            List of masks to be validated and processed. Each mask should be a 2D numpy array of shape (height, width) corresponding to the video resolution.
        Returns
        =======
        None
        """
        masks_ds, px = self._prepare_masks(masks, resize=True)
        mat = torch.from_numpy(np.stack([m.reshape(-1) for m in masks_ds], axis=1)).to(
            self.device, dtype=torch.float32
        )
        self.masks_mat = mat.contiguous()
        self.px_per_mask = torch.from_numpy(px).to(self.device, dtype=torch.float32)

    def _start_prefetch_worker(self, max_frames: int, n_buffers: int = 4):
        """
        Starts a background thread to prefetch frames from the video capture and convert them to grayscale.

        Arguments
        =========
        max_frames : int
            The maximum number of frames to prefetch.
        n_buffers : int, optional
            The number of buffers to use for prefetching. Default is 4.
        Returns
        =======
        A tuple containing:
        - free_q : queue.Queue
            Queue containing free buffers for prefetching.
        - ready_q : queue.Queue
            Queue containing ready buffers for processing.
        - stop_evt : threading.Event
            Event to signal the worker thread to stop.
        - worker : threading.Thread
            The background thread running the prefetching logic.

        Info
        ====
        Buffers are allocated as torch tensors with shape (batch_size + 1, height_ds, width_ds) and dtype uint8, and are pinned to the device if using CUDA for efficient data transfer.
        The worker thread reads frames from the video capture, converts them to grayscale, and fills the buffers, which are then placed in the ready queue for processing.
        free_q is used to manage available buffers, while ready_q holds buffers that are filled with grayscale frames. The worker thread continues to read frames until the maximum number of frames is reached or the stop event is set.        """

        w_ds, h_ds, bs = self.width_ds, self.height_ds, self.batch_size
        target_size = (w_ds, h_ds) if self.downsample_factor > 1 else None
        pin = self.device.type == "cuda"
        free_q, ready_q = queue.Queue(), queue.Queue()
        for _ in range(n_buffers):
            free_q.put(torch.empty((bs + 1, h_ds, w_ds), dtype=torch.uint8, pin_memory=pin))
        stop_evt = threading.Event()

        def _worker():
            try:
                ret, f0 = self.cap.read()
                if not ret:
                    return
                prev_gray = self.to_gray(f0, size=target_size)
                done = 0
                while done < max_frames and not stop_evt.is_set():
                    buf = None
                    while buf is None and not stop_evt.is_set():
                        try:
                            buf = free_q.get(timeout=0.1)
                        except queue.Empty:
                            pass
                    if buf is None:
                        return
                    arr = buf.numpy()
                    arr[0] = prev_gray
                    n = min(bs, max_frames - done)
                    actual = 0
                    for i in range(n):
                        ret, f = self.cap.read()
                        if not ret:
                            break
                        arr[i + 1] = self.to_gray(f, size=target_size)
                        actual += 1
                    if actual == 0:
                        free_q.put(buf)
                        break
                    prev_gray = arr[actual].copy()
                    ready_q.put((buf, actual))
                    done += actual
            finally:
                ready_q.put(None)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return free_q, ready_q, stop_evt, t


    @torch.inference_mode()
    def compute_flow_pairs(self, prev_frames: list[np.ndarray], cur_frames: list[np.ndarray]) -> np.ndarray:
        """
        Computes batched Farneback optical flow for arbitrary BGR frame pairs on the configured PyTorch device.

        Arguments
        =========
        prev_frames : list of np.ndarray
            List of N BGR frames at time t - 1, each of shape (height, width, 3).
        cur_frames : list of np.ndarray
            List of N BGR frames at time t, each of shape (height, width, 3).
        Returns
        =======
        flows : np.ndarray
            Dense optical flow array of shape (N, height_ds, width_ds, 2) and dtype float32, scaled to
            native-resolution pixels per frame.
        """
        if len(prev_frames) != len(cur_frames):
            raise ValueError(f"prev_frames ({len(prev_frames)}) and cur_frames ({len(cur_frames)}) must have the same length")
        n_pairs = len(prev_frames)
        if n_pairs == 0:
            return np.empty((0, self.height_ds, self.width_ds, 2), dtype=np.float32)

        target_size = (self.width_ds, self.height_ds) if self.downsample_factor > 1 else None
        wk, wp = self.whisker_k, self.whisker_k // 2
        scale_factor = float(self.downsample_factor)
        out_chunks = []

        for start_idx in range(0, n_pairs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, n_pairs)
            prev_np = np.stack([self.to_gray(f, size=target_size) for f in prev_frames[start_idx:end_idx]], axis=0)
            cur_np = np.stack([self.to_gray(f, size=target_size) for f in cur_frames[start_idx:end_idx]], axis=0)

            prev_b = torch.from_numpy(prev_np).to(self.device, dtype=torch.float32).unsqueeze(1)
            cur_b = torch.from_numpy(cur_np).to(self.device, dtype=torch.float32).unsqueeze(1)

            if self.suppress_whiskers:
                prev_open = F.max_pool2d(-F.max_pool2d(-prev_b, wk, 1, wp), wk, 1, wp)
                prev_b = -F.max_pool2d(-F.max_pool2d(prev_open, wk, 1, wp), wk, 1, wp)
                cur_open = F.max_pool2d(-F.max_pool2d(-cur_b, wk, 1, wp), wk, 1, wp)
                cur_b = -F.max_pool2d(-F.max_pool2d(cur_open, wk, 1, wp), wk, 1, wp)

            flow = farneback_flow(
                prev_b, cur_b, self.poly_filters, self.win_size,
                self.num_levels, self.pyr_scale, self.n_iters, self.fine_iters,
                init_flow=None,
            )

            if self.noise_floor_ratio > 0:
                nf = self.noise_floor_ratio * self.width_ds
                speed = torch.linalg.vector_norm(flow, dim=1, keepdim=True)
                flow = flow * torch.clamp((speed - nf) / torch.clamp(speed, min=1e-6), min=0.0)

            flow_native = (flow * scale_factor).permute(0, 2, 3, 1).cpu().numpy()
            out_chunks.append(flow_native)

        return np.concatenate(out_chunks, axis=0)

    @torch.inference_mode()
    def run(self) -> dict:
        """
        Main execution function for the pytorch farenback optical flow backend.
        Supports cpu, Apple mps and cuda devices.
        Asynchronous prefetching of frames is used to improve performance, with a background thread reading frames from the video capture and converting them to grayscale.
        Applies optinal whisker suppression to reduce noise in the optical flow computation.
        
        Returns
        =======
        result : dict
            Dictionary containing the packed optical flow results with keys:
            - 'diff': Mean absolute frame difference per mask, shape (T, M).
            - 'mag': Magnitude of the mean flow vector per mask in native-resolution pixels
            - 'ang': Angle of the mean flow vector per mask in radians.
            - 'flow_grid': Coarse flow grid in native-resolution pixels, shape (T, 2, gh, gw), or None if not saved.
        
        Info
        ====
        torch.inference_mode() is used to disable gradient computation for improved performance during inference.
        """
        dev = self.device
        max_frames = max(0, self.nframes - (self.start + 1))
        grid_h = self.height // self.downsample_save_factor
        grid_w = self.width // self.downsample_save_factor
        M = self.masks_mat.shape[1]
        px = self.px_per_mask[None, :]
        wk, wp = self.whisker_k, self.whisker_k // 2

        res_gpu, grid_chunks = [], []
        free_q, ready_q, stop_evt, worker = self._start_prefetch_worker(max_frames)
        pending = deque()
        want_grad = self.save_vectors and self.motion_model == "affine"
        grad_chunks = []
        try:
            with tqdm(total=max_frames) as pbar:

                while True:
                    item = ready_q.get()
                    if item is None:
                        break
                    buf, actual = item
                    stack = buf[: actual + 1].to(dev, non_blocking=True)

                    if dev.type == "cuda":
                        evt = torch.cuda.Event()
                        evt.record()
                        pending.append((buf, evt))
                        while len(pending) > 1:
                            b, e = pending.popleft()
                            e.synchronize()
                            free_q.put(b)

                    stack = stack.to(torch.float32).unsqueeze(1)
                    if dev.type != "cuda":
                        if dev.type == "mps":
                            torch.mps.synchronize()
                        free_q.put(buf)

                    if self.suppress_whiskers:
                        opened = F.max_pool2d(-F.max_pool2d(-stack, wk, 1, wp), wk, 1, wp)
                        closed = -F.max_pool2d(-F.max_pool2d(opened, wk, 1, wp), wk, 1, wp)
                        prev_b, cur_b = closed[:-1], closed[1:]
                    else:
                        prev_b, cur_b = stack[:-1], stack[1:]

                    # flow = farneback_flow(
                    #     prev_b, cur_b, self.poly_filters, self.win_size,
                    #     self.num_levels, self.pyr_scale, self.n_iters, self.fine_iters,
                    # )
                    result = farneback_flow(
                        prev_b, cur_b, self.poly_filters, self.win_size,
                        self.num_levels, self.pyr_scale, self.n_iters, self.fine_iters,
                        motion_model=self.motion_model, return_grad=want_grad,
                    )
                    flow, grad = result if want_grad else (result, None)


                    def smooth(x):  # [1, 2, 1] filter over time
                        p = torch.cat([x[:1], x, x[-1:]])
                        return 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]

                    if flow.shape[0] >= 3:
                        flow = smooth(flow)
                        if want_grad:
                            grad = smooth(grad)

                    if self.noise_floor_ratio > 0:
                        nf = self.noise_floor_ratio * self.width_ds
                        speed = torch.linalg.vector_norm(flow, dim=1, keepdim=True)
                        flow = flow * torch.clamp((speed - nf) / torch.clamp(speed, min=1e-6), min=0.0)

                    diff = (cur_b - prev_b).abs_()
                    B = actual
                    stacked = torch.cat([flow[:, 0], flow[:, 1], diff[:, 0]], dim=0).reshape(3 * B, -1)
                    res_gpu.append((stacked @ self.masks_mat).view(3, B, M) / px[None])

                    if self.save_vectors:
                        if want_grad:
                            src = grad.cpu() if dev.type == "mps" else grad
                            grad_chunks.append(F.interpolate(src, size=(grid_h, grid_w), mode="area").cpu())
                        src = flow.cpu() if dev.type == "mps" else flow  # MPS can't area-resize non-divisible sizes
                        small = F.interpolate(src, size=(grid_h, grid_w), mode="area")
                        if dev.type == "cuda":
                            host = torch.empty(small.shape, dtype=torch.float32, pin_memory=True)
                            host.copy_(small, non_blocking=True)
                            grid_chunks.append(host)
                        else:
                            grid_chunks.append(small.cpu())

                    pbar.update(actual)

            if dev.type == "cuda":
                torch.cuda.synchronize()
            allres = torch.cat(res_gpu, dim=1).cpu() if res_gpu else torch.zeros((3, 0, M))
            flow_grid = (
                torch.cat(grid_chunks, dim=0).numpy()
                if (self.save_vectors and grid_chunks)
                else None
            )
            out = self.pack_result(
                mean_u=allres[0].numpy(),
                mean_v=allres[1].numpy(),
                diff=allres[2].numpy(),
                flow_grid=flow_grid,
                flow_scale=float(self.downsample_factor),
            )
            out["grad_grid"] = torch.cat(grad_chunks).numpy() if grad_chunks else None
            return out
        finally:
            stop_evt.set()
            worker.join(timeout=2.0)
            self.close()

# --------------------------------------------------------------------------------------------------------------------------------------------------------------
# Dense Inverse Search (DIS) implementation
# According to 'Real-Time Dense Inverse Search for Optical Flow Estimation' (Kroeger et al., 2016)
# Usings OpenCV's DISOpticalFlow implementation for dense optical flow estimation.
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
class DISFlowOF(BaseOF):
    def __init__(
        self,
        preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
        downsample_factor=1,
        suppress_whiskers=True,
        clahe=True,
        blur=True,
        save_vectors=True,
        downsample_save_factor=8,
    ):
        super().__init__(
            downsample_factor=downsample_factor,
            clahe=clahe,
            blur=blur,
            save_vectors=save_vectors,
            downsample_save_factor=downsample_save_factor,
        )
        self.dis = cv2.DISOpticalFlow_create(preset)
        self.finest_scale = 1 + int(np.log2(self.downsample_factor))
        self.dis.setFinestScale(self.finest_scale)
        self.suppress_whiskers = suppress_whiskers
        self._whisker_kernel = None
        self.masks_sparse = None
        self.px_per_mask = None

    def open(self, video_path: str, start=0, end=None):
        """
        Opens a video file and calibrates the spatial scales for optical flow computation based on the video resolution and target width.

        Arguments
        =========
        video_path : str
            Path to the video file to be opened.
        start : int, optional
            The starting frame index for processing. Default is 0.
        end : int, optional
            The ending frame index for processing. If None, the entire video will be processed. Default is None.
        Returns
        =======
        None
        """
        self.open_video(video_path, start=start, end=end)
        s = self.width / 640.0
        whisker_k = max(5, int(round(7 * s)) | 1)
        self._whisker_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (whisker_k, whisker_k))

    def set_masks(self, masks: list[np.ndarray]):
        """
        Sets facial masks for optical flow computation and prepares them for processing by converting them to torch tensors
        and optionally resizing them to the downsampled compute resolution.

        Arguments
        =========
        masks : list of np.ndarray
            List of masks to be validated and processed. Each mask should be a 2D numpy array of shape (height, width) corresponding to the video resolution.
        Returns
        =======
        None
        """
        masks_f32, self.px_per_mask = self._prepare_masks(masks, resize=False)
        self.masks_sparse = sparse.csr_matrix(np.array(masks_f32).reshape(len(masks_f32), -1))

    def _filter_whiskers(self, gray: np.ndarray) -> np.ndarray:
        """
        Suppresses thin, high-contrast whiskers and hairs from a grayscale frame via morphological opening and closing
        while preserving bulk tissue texture and anatomical boundaries.

        Arguments
        =========
        gray : np.ndarray
            2D uint8 grayscale image of shape (height, width).
        Returns
        =======
        filtered : np.ndarray
            2D uint8 grayscale image with thin bright shafts (opening) and dark whisker shadows (closing) removed,
            or the unmodified input image if whisker suppression is disabled.
        """
        if not self.suppress_whiskers or self._whisker_kernel is None:
            return gray
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, self._whisker_kernel)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self._whisker_kernel)
    

    def compute_flow_pairs(self, prev_frames: list[np.ndarray], cur_frames: list[np.ndarray]) -> np.ndarray:
        """
        Computes DIS optical flow for arbitrary BGR frame pairs on CPU using the backend's exact
        preprocessing and whisker suppression.

        Arguments
        =========
        prev_frames : list of np.ndarray
            List of N BGR frames at time t - 1, each of shape (height, width, 3).
        cur_frames : list of np.ndarray
            List of N BGR frames at time t, each of shape (height, width, 3).
        Returns
        =======
        flows : np.ndarray
            Dense optical flow array of shape (N, height, width, 2) and dtype float32, in native-resolution
            pixels per frame.
        """
        if len(prev_frames) != len(cur_frames):
            raise ValueError(f"prev_frames ({len(prev_frames)}) and cur_frames ({len(cur_frames)}) must have the same length")
        n_pairs = len(prev_frames)
        flows = np.empty((n_pairs, self.height, self.width, 2), dtype=np.float32)

        for i, (f1, f2) in enumerate(zip(prev_frames, cur_frames)):
            prev_in = self._filter_whiskers(self.to_gray(f1, size=None))
            cur_in = self._filter_whiskers(self.to_gray(f2, size=None))
            flows[i] = self.dis.calc(prev_in, cur_in, None)

        return flows

    def run(self) -> dict:
        """
        Main execution function for the DIS optical flow backend.
        CPU only, uses OpenCV's DISOpticalFlow implementation for dense optical flow estimation.
        
        Returns
        =======
        result : dict
            Dictionary containing the packed optical flow results with keys:
            - 'diff': Mean absolute frame difference per mask, shape (T, M).
            - 'mag': Magnitude of the mean flow vector per mask in native-resolution pixels
            - 'ang': Angle of the mean flow vector per mask in radians.
            - 'flow_grid': Coarse flow grid in native-resolution pixels, shape (T,2, gh, gw), or None if not saved.
        """
        max_frames = max(0, self.nframes - (self.start + 1))
        M = len(self.px_per_mask)
        mags_u = np.empty((max_frames, M), dtype=np.float32)
        mags_v = np.empty((max_frames, M), dtype=np.float32)
        diffs_out = np.empty((max_frames, M), dtype=np.float32)

        w_ds = self.width // self.downsample_save_factor
        h_ds = self.height // self.downsample_save_factor
        flow_grids = (
            np.empty((max_frames, 2, h_ds, w_ds), dtype=np.float32)
            if self.save_vectors else None
        )

        try:
            ret, frame0 = self.cap.read()
            if not ret or max_frames == 0:
                return self.pack_result(np.zeros((0, M)), np.zeros((0, M)), np.zeros((0, M)))

            prev_gray = self.to_gray(frame0, size=None)
            prev_flow_in = self._filter_whiskers(prev_gray)
            flow = np.zeros((self.height, self.width, 2), dtype=np.float32)
            idx = 0

            with tqdm(total=max_frames, unit="frames") as pbar:
                while idx < max_frames:
                    ret, frame = self.cap.read()
                    if not ret:
                        break
                    cur_gray = self.to_gray(frame, size=None)
                    cur_flow_in = self._filter_whiskers(cur_gray)
                    flow = self.dis.calc(prev_flow_in, cur_flow_in, flow)

                    mean_uv = self.masks_sparse.dot(flow.reshape(-1, 2)) / self.px_per_mask[:, None]
                    mags_u[idx] = mean_uv[:, 0]
                    mags_v[idx] = mean_uv[:, 1]
                    diffs_out[idx] = (
                        self.masks_sparse.dot(cv2.absdiff(cur_gray, prev_gray).ravel()) / self.px_per_mask
                    )

                    if self.save_vectors:
                        small = cv2.resize(flow, (w_ds, h_ds), interpolation=cv2.INTER_AREA)
                        flow_grids[idx] = small.transpose(2, 0, 1)

                    prev_gray = cur_gray
                    prev_flow_in = cur_flow_in
                    idx += 1
                    pbar.update(1)

            return self.pack_result(
                mean_u=mags_u[:idx],
                mean_v=mags_v[:idx],
                diff=diffs_out[:idx],
                flow_grid=flow_grids[:idx] if self.save_vectors else None,
                flow_scale=1.0,
            )
        finally:
            self.close()


class DynamicMasks:
    """
    Calibrates subject-specific anatomical facial masks via keypoint-seeded Non-negative Matrix Factorization
    (NMF) over rectified dense optical flow extracted by a `BaseOF` backend.
    """

    def __init__(self, flow_backend: BaseOF):
        if flow_backend.height == 0 or flow_backend.width == 0 or flow_backend.video_path is None:
            raise RuntimeError("Call flow_backend.open(...) before initializing DynamicMasks")
        self.backend = flow_backend
        self.video_path = flow_backend.video_path
        self.width = flow_backend.width
        self.height = flow_backend.height
        self.anchors = flow_backend.anchors
        self.masks = []
        self.px_per_mask = None

    def set_masks(self, masks: list[np.ndarray]):
        """
        Validates initial geometric masks and stores them at native video resolution for NMF fallback/matching.

        Arguments
        =========
        masks : list of np.ndarray
            List of 2D binary/float masks, each of shape (height, width).
        Returns
        =======
        None
        """
        self.masks, self.px_per_mask = self.backend._prepare_masks(masks, resize=False)
        print(f"{len(self.masks)} masks set for NMF processing")

    def set_anchors(self, anchors: pd.DataFrame):
        """
        Sets facial anatomical keypoints consistently on both DynamicMasks and the underlying BaseOF backend.

        Arguments
        =========
        anchors : pd.DataFrame
            DataFrame containing facial anchor coordinates with columns: 'nosetip', 'tearduct', 'mouthtip', 'chin', 'forehead'.
        Returns
        =======
        None
        """
        self.backend.set_anchors(anchors)
        self.anchors = self.backend.anchors

    def compute_geometric_face_mask(self, padding_pixels=35, forehead_boost_fraction=0.15):
        """
        Builds a dilated convex-hull mask around valid facial keypoints to exclude background motion.

        Arguments
        =========
        padding_pixels : int or float, optional
            Morphological dilation diameter in native pixels. Default is 35.
        forehead_boost_fraction : float, optional
            Fraction of frame height added superiorly above the highest keypoint. Default is 0.15.
        Returns
        =======
        expanded_mask : np.ndarray
            Binary uint8 mask of shape (height, width) where 1 indicates the facial region.
        """
        if self.anchors is None:
            return np.ones((self.height, self.width), dtype=np.uint8)

        padding_pixels = max(1, int(padding_pixels))
        valid_points = [
            [int(x), int(y)] for x, y in self.anchors
            if not (np.isnan(x) or np.isnan(y))
        ]

        if len(valid_points) < 3:
            return np.ones((self.height, self.width), dtype=np.uint8)

        current_min_y = min(p[1] for p in valid_points)
        max_y = max(p[1] for p in valid_points)
        boost_pixels = int(self.height * forehead_boost_fraction)
        safe_min_y = max(0, current_min_y - boost_pixels)
        center_x = int(np.median([p[0] for p in valid_points]))

        valid_points.extend([
            [center_x, safe_min_y],
            [self.width - 1, safe_min_y],
            [self.width - 1, max_y],
        ])

        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        hull = cv2.convexHull(np.array(valid_points, dtype=np.int32))
        cv2.fillPoly(mask, [hull], 1)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (padding_pixels, padding_pixels))
        return cv2.dilate(mask, kernel, iterations=1)

    def _build_nmf_calibmatrix(self, calib_frame_idxs, face_mask, w_down, h_down):
        """
        Extracts whisker-suppressed optical flow for sampled calibration frame pairs via `self.backend`,
        applies face masking, speed clipping, and full-wave rectification into 4 non-negative channels.

        Arguments
        =========
        calib_frame_idxs : list of int
            Target frame indices sampled across the recording.
        face_mask : np.ndarray
            2D binary mask of shape (height, width) restricting calibration flow to the face.
        w_down : int
            Target downsampled width for NMF fitting.
        h_down : int
            Target downsampled height for NMF fitting.
        Returns
        =======
        flow_buffer : list of np.ndarray
            List of flattened 4-channel rectified flow vectors [u_pos, u_neg, v_pos, v_neg], each of length
            4 * h_down * w_down.
        """
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            print("Error: Could not open video file.")
            return []

        if face_mask.ndim > 2:
            face_mask = face_mask.squeeze()
        w_down, h_down = int(w_down), int(h_down)

        prev_frames, cur_frames = [], []
        try:
            for target_idx in tqdm(calib_frame_idxs, desc="Reading Calibration Frames"):
                start_frame = max(0, target_idx - 1)
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
                    continue
                ret1, frame1 = cap.read()
                ret2, frame2 = cap.read()
                if ret1 and ret2 and frame1 is not None and frame2 is not None:
                    prev_frames.append(frame1)
                    cur_frames.append(frame2)
        finally:
            cap.release()

        if not prev_frames:
            return []

        flows = self.backend.compute_flow_pairs(prev_frames, cur_frames)
        del prev_frames, cur_frames

        flow_h, flow_w = flows.shape[1], flows.shape[2]
        if (flow_h, flow_w) != (self.height, self.width):
            face_mask_flow = cv2.resize(face_mask.astype(np.float32), (flow_w, flow_h), interpolation=cv2.INTER_NEAREST) > 0.5
        else:
            face_mask_flow = face_mask > 0

        flow_buffer = []
        for i in range(flows.shape[0]):
            flow_i = flows[i].copy()
            flow_i[~face_mask_flow] = 0.0
            if (flow_h, flow_w) != (h_down, w_down):
                flow_resized = cv2.resize(flow_i, (w_down, h_down), interpolation=cv2.INTER_AREA)
            else:
                flow_resized = flow_i

            flow_u_calib = flow_resized[..., 0].ravel()
            flow_v_calib = flow_resized[..., 1].ravel()

            mag = np.hypot(flow_u_calib, flow_v_calib)
            noise_floor = np.percentile(mag, 15)
            valid_motion = mag >= noise_floor
            flow_u_calib[~valid_motion] = 0.0
            flow_v_calib[~valid_motion] = 0.0

            max_valid_speed = np.percentile(mag, 99)
            valid_fast = (mag > max_valid_speed) & (mag > 0)
            flow_u_calib[valid_fast] = (flow_u_calib[valid_fast] / mag[valid_fast]) * max_valid_speed
            flow_v_calib[valid_fast] = (flow_v_calib[valid_fast] / mag[valid_fast]) * max_valid_speed

            rectified_flow = np.concatenate((
                np.maximum(flow_u_calib, 0.0),
                np.maximum(-flow_u_calib, 0.0),
                np.maximum(flow_v_calib, 0.0),
                np.maximum(-flow_v_calib, 0.0),
            ))
            flow_buffer.append(np.nan_to_num(rectified_flow, nan=0.0, posinf=0.0, neginf=0.0))

        return flow_buffer

    def generate_updated_masks(self, prev_gray):
        """
        Runs the NMF calibration pipeline and returns refined anatomical masks and pixel counts.

        Arguments
        =========
        prev_gray : np.ndarray
            Reference grayscale frame of shape (height, width) used for diagnostic mask overlay plots.
        Returns
        =======
        masks_sp : scipy.sparse.csr_matrix
            Sparse binary mask matrix of shape (M, height * width).
        px_counts : np.ndarray
            Array of active pixel counts per mask, shape (M,).
        """
        if self.anchors is None and self.backend.anchors is not None:
            self.anchors = self.backend.anchors

        spatial_scale_factor = 2 if self.width < 1024 and self.height < 1024 else 4
        h_down = int(self.height // spatial_scale_factor)
        w_down = int(self.width // spatial_scale_factor)

        nmf = NMFBuilder(
            self.width, self.height, self.masks, self.px_per_mask,
            self.anchors, n_components=12, n_channels=4, down_factor=spatial_scale_factor,
        )

        subsampled_frame_idx = nmf.get_frame_idxs(self.video_path, n_calib_frames=400)
        print(f"Gathered {len(subsampled_frame_idx)} frame pairs for NMF calibration")

        face_mask = self.compute_geometric_face_mask(padding_pixels=self.width * 0.1)
        calib_flows = self._build_nmf_calibmatrix(subsampled_frame_idx, face_mask, w_down, h_down)

        nmf.fit(calib_flows)
        del calib_flows

        return nmf.get_dynamic_masks(prev_gray, self.video_path)