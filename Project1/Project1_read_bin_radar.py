# -*- coding: utf-8 -*-
"""
Radar Reader (reusing read_bin components)

This module reuses the following symbols from read_bin.py:
  * FrameConfig
  * RawDataReader
  * bin2np_frame
  * frameReshape

It adds:
  * Range/Azimuth FFT and a 2D heatmap
  * Phase→displacement extraction for a chosen (range_bin, angle_bin)
  * Basic filtering, smoothing, and acceleration estimation
  * Simple plotting helpers and a CLI

Usage examples:
    python read_bin_radar.py <radar_bin_path> --plot-all
    python read_bin_radar.py <radar_bin_path> --range-bin 9 --angle-bin 15 --plot-phase
"""

import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
import torch
import time
import matplotlib.animation as animation
import datasets.chaos_features as chaos_features


# Reuse the low-level binary reader and frame utilities from read_bin.py
from read_bin import FrameConfig as RBFrameConfig, RawDataReader, bin2np_frame, frameReshape

from scipy.signal import butter, filtfilt, detrend, savgol_filter
from typing import Optional, Tuple, Dict, Any

# Compatibility for older NumPy versions where np.complex might be missing
if not hasattr(np, 'complex'):
    np.complex = complex


class AnalysisConfig:
    """
    Local analysis parameters (do NOT change the base frame structure).
    These control the FFT sizes and signal-processing parameters.
    """
    def __init__(self,
                 RANGE_FFT: int = None,
                 AZIM_FFT: int = None,
                 Fc: float = 77e9,
                 fs: float = 1000.0,
                 rangeResolution: float = 0.047,
                 distLimit: float = 2.0):
        self.Fc = Fc                       # Radar center frequency (Hz)
        self.fs = fs                       # Per-frame analysis sampling rate for phase series (Hz)
        self.rangeResolution = rangeResolution  # Range-bin resolution (m/bin)
        self.distLimit = distLimit         # Upper bound of range (m) for the heatmap
        self.RANGE_FFT = RANGE_FFT         # Range FFT size
        self.AZIM_FFT = AZIM_FFT           # Azimuth FFT size


class RadarReader:
    """
    Radar reader that builds on read_bin.py:
      - Loads raw ADC frames
      - Performs range/azimuth FFT
      - Extracts phase-based micro-displacement at (range_bin, angle_bin)
      - Provides plotting and saving utilities
    """
    def __init__(self, file_path: str, analysis_cfg: Optional[AnalysisConfig] = None):
        self.file_path = os.path.abspath(file_path)
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(self.file_path)

        # Base frame configuration is provided by read_bin.FrameConfig (e.g., from radar_params)
        self.rb_cfg = RBFrameConfig()

        # Analysis parameters (FFT sizes, fs, etc.)
        if analysis_cfg is None:
            analysis_cfg = AnalysisConfig(
                RANGE_FFT=self.rb_cfg.numADCSamples,
                AZIM_FFT=getattr(self.rb_cfg, "numAngleBins", 32)
            )
        self.acfg = analysis_cfg

        # Data caches
        self.raw_frames = None            # shape: (num_frames, numADCSamples, channels)
        self.processed_frames = None      # after range/azimuth FFT, shape: (num_frames, range_fft, azim_fft)
        self.radar_2d_slice = None        # time-summed 2D heatmap (dB)
        self.range_limit = None           # usable range-bin limit for plotting
        self.radar_3D_features_map = None # heatmap in realtime with features

        # Selected analysis bin (auto-chosen if not set)
        self.range_bin = None
        self.angle_bin = None

        # Filters for displacement and acceleration
        self.filter_range = [5, 100]      # (Hz) band-pass for displacement
        self.acc_filter_range = [5, 100] # (Hz) band-pass for acceleration

        print(f"[RadarReader] file: {os.path.basename(self.file_path)}")
        print(f"  frameSize(short)={self.rb_cfg.frameSize}, "
              f"ADCSamples={self.rb_cfg.numADCSamples}, "
              f"Tx={self.rb_cfg.numTxAntennas}, Rx={self.rb_cfg.numRxAntennas}, "
              f"Loops={self.rb_cfg.numLoopsPerFrame}")

    # ========= Load raw ADC frames (fully reuse read_bin's reader/reshaper) =========
    def load_data(self) -> "RadarReader":
        """
        Reads the binary file frame by frame using RawDataReader → bin2np_frame → frameReshape,
        and stores a per-frame array with shape (ADCSamples, channels).
        """
        print("[load_data] loading ADC frames ...")
        rdr = RawDataReader(self.file_path)

        all_frames = []
        frame_no = 0
        while True:
            bin_frame = rdr.getNextFrame(self.rb_cfg)
            if len(bin_frame) == 0:
                print(f"End of file at frame {frame_no}")
                break

            # Convert bytes → numpy array and reshape to the standard (Tx, Rx, Loops, Adc) layout
            np_frame = bin2np_frame(bin_frame)                   # from read_bin
            reshaped = frameReshape(np_frame, self.rb_cfg)       # from read_bin

            # Example subarray selection (consistent with your previous pipeline):
            #   - Take first 2 TX
            #   - Use Doppler index 0
            #   - Merge (Tx, Rx) into channels => shape becomes (ADCSamples, channels)
            sub_frame = reshaped[0:2, :, 0, :]                   # (Tx=2, Rx, loops=1, adc)
            sub_frame = sub_frame.transpose(2, 0, 1).reshape(self.rb_cfg.numADCSamples, -1)
            all_frames.append(sub_frame)

            frame_no += 1

        rdr.close()
        if not all_frames:
            raise RuntimeError("No frames were read; please check file and configuration.")

        self.raw_frames = np.asarray(all_frames)
        print(f"[load_data] frames={self.raw_frames.shape[0]}, per-frame shape={self.raw_frames[0].shape}")

        self._process_fft()
        return self

    # ========= FFT / heatmap =========
    def _process_fft(self, chunk_size=16384):
        """
        !!!!!
        To avoid the OpenMP runtime conflick, we Force PyTorch to use OpenBLAS instead of MKL by pip install numpy scipy --no-binary=:all:

        - fine tuning the chunk size to increase the processing speed - 8192 is not bad currently
        - can reduce the range FFT size to reduce the memory usage!!!
        !!!!!!!
        Performs range FFT on axis=1 and azimuth FFT on axis=2, then fftshift on azimuth axis.
        Builds a time-summed 2D heatmap (in dB) limited to the configured distance.
        """
        print("[_process_fft] computing range/azimuth FFT ...")
        # count the time it takes to process the frames
        start_time = time.time()
        range_fft = self.acfg.RANGE_FFT or self.rb_cfg.numADCSamples
        azim_fft  = self.acfg.AZIM_FFT   or getattr(self.rb_cfg, "numAngleBins", 32)

        num_frames = self.raw_frames.shape[0]
        self.processed_frames = None  # reset

        for start in range(0, num_frames, chunk_size):
            end = min(start + chunk_size, num_frames)
            batch = self.raw_frames[start:end]   # CPU slice

            # Move to GPU
            raw_gpu = torch.as_tensor(batch, device="cuda", dtype=torch.complex64)

            # FFTs
            imgs = torch.fft.fft(raw_gpu, n=range_fft, dim=1)
            imgs = torch.fft.fft(imgs,    n=azim_fft,  dim=2)
            imgs = torch.fft.fftshift(imgs, dim=2)

            # remove the range bin over 100
            imgs = imgs[:, :100, :]

            # Back to CPU numpy
            imgs_cpu = imgs.cpu().numpy()

            # Concatenate safely
            if self.processed_frames is None:
                self.processed_frames = imgs_cpu
            else:
                self.processed_frames = np.concatenate(
                    (self.processed_frames, imgs_cpu), axis=0
                )

            print(f"[_process_fft] processed {end}/{num_frames} frames")
        end_time = time.time()
        print(f"[_process_fft] time taken: {end_time - start_time} seconds")
        # # Range FFT along the ADC-sample axis; azimuth FFT along the “channel/angle” axis.
        # imgs = np.fft.fft(self.raw_frames, n=range_fft, axis=1) 
        # imgs = np.fft.fft(imgs,         n=azim_fft,  axis=2)     
        # imgs = np.fft.fftshift(imgs, axes=2)
        # self.processed_frames = imgs
        print(f"[_process_fft] shape of self.processed_frames: {self.processed_frames.shape}")
        self.radar_2d_slice, self.range_limit = self._create_2d_slice(
            self.processed_frames, self.acfg.rangeResolution, self.acfg.distLimit
        )
        if self.range_bin is None or self.angle_bin is None:
            self._auto_select_bin()

    def _create_2d_slice(self, imgs, range_resolution, dist_limit):
        """
        Builds a time-summed 2D slice (dB) limited to the desired distance (in meters).
        Returns (heatmap_2d, range_limit_bins).
        """
        rlim = int(np.ceil(dist_limit / range_resolution))
        data_c = imgs[:, :rlim, :]
        data_slice = 10 * np.log10(np.abs(data_c) + 1e-12)
        data_slice = np.sum(data_slice, axis=0)  # sum over time
        return data_slice, rlim

    def  _create_3d_slice(self, imgs, range_resolution, dist_limit):
        """
        Builds a time-summed 2D slice (dB) limited to the desired distance (in meters).
        Returns (heatmap_2d, range_limit_bins).
        """
        rlim = int(np.ceil(dist_limit / range_resolution))
        data_c = imgs[:, :rlim, :]
        data_slice = 10 * np.log10(np.abs(data_c) + 1e-12)
        return data_slice, rlim
    
    def create_3d_features_map(self, imgs, range_resolution, dist_limit):
        """
        Builds a time-summed 3D slice (dB) limited to the desired distance (in meters).
        Returns (heatmap_3d).
        """
        rlim = int(np.ceil(dist_limit / range_resolution))
        data_c = imgs[:, :rlim, :]

        eg = 10 * np.log10(np.abs(data_c) + 1e-12)
        # background substruction
        data_slice_bg = np.sum(eg[0:int(self.acfg.fs),:,:], axis=0)

        win_size = int(self.acfg.fs)
        step_size = int(self.acfg.fs/2)
        data_slice_originalHeatmap = np.zeros((int(data_c.shape[0]/step_size), data_c.shape[1], data_c.shape[2]))
        data_slice_originalHeatmapWithoutBackground = np.zeros((int(data_c.shape[0]/step_size), data_c.shape[1], data_c.shape[2]))
        data_slice_entropy = np.zeros((int(data_c.shape[0]/step_size), data_c.shape[1], data_c.shape[2]))
        data_slice_higuchi_fd = np.zeros((int(data_c.shape[0]/step_size), data_c.shape[1], data_c.shape[2]))
        data_slice_lle = np.zeros((int(data_c.shape[0]/step_size), data_c.shape[1], data_c.shape[2]))
        data_slice_corr_dim = np.zeros((int(data_c.shape[0]/step_size), data_c.shape[1], data_c.shape[2]))
        for i in range(0, data_c.shape[0], step_size):
            if i+win_size > data_c.shape[0]:
                break

            data_slice_originalHeatmapWithoutBackground[int(i/step_size),:,:] = np.sum(10 * np.log10(np.abs(data_c[i:i+win_size,:,:]) + 1e-12), axis=0) - data_slice_bg
            data_slice_originalHeatmap[int(i/step_size),:,:] = np.sum(10 * np.log10(np.abs(data_c[i:i+win_size,:,:]) + 1e-12), axis=0)
            for j in range(data_c.shape[1]):
                for k in range(data_c.shape[2]):
                    t = np.arange(len(data_c[i:i+win_size,j,k])) / self.acfg.fs
                    y = np.unwrap(np.angle(data_c[i:i+win_size,j,k]))
                    cfs = chaos_features.compute_chaos_features(y, t, self.acfg.fs, mode="MMG", use_windows=True)

                    data_slice_entropy[int(i/step_size),j,k] = cfs["SampEn"]
                    data_slice_higuchi_fd[int(i/step_size),j,k] = cfs["HiguchiFD"]
                    data_slice_lle[int(i/step_size),j,k] = cfs["LLE"]
                    data_slice_corr_dim[int(i/step_size),j,k] = cfs["CorrDim"]
            
            print(f"[_create_3d_slice] processed {i}/{data_c.shape[0]} frames")
           
        self.radar_3D_features_map = {"originalHeatmap": data_slice_originalHeatmap, "originalHeatmapWithoutBackground": data_slice_originalHeatmapWithoutBackground, "entropy": data_slice_entropy, "higuchi_fd": data_slice_higuchi_fd, "lle": data_slice_lle, "corr_dim": data_slice_corr_dim}

    def _auto_select_bin(self):
        """
        Auto-select a (range_bin, angle_bin) from a small search window near the radar.
        This is a simple heuristic and can be replaced by your target selection logic.
        """
        search_range = range(3, min(40, self.range_limit))
        search_angles = range(0, self.acfg.AZIM_FFT)
        sub = self.radar_2d_slice[np.ix_(list(search_range), list(search_angles))]
        lin_idx = np.argmax(sub)
        rr, cc = np.unravel_index(lin_idx, sub.shape)
        self.range_bin = list(search_range)[rr]
        self.angle_bin = list(search_angles)[cc]
        print(f"[_auto_select_bin] range_bin={self.range_bin}, angle_bin={self.angle_bin}")

    # ========= Phase→displacement & signal processing =========
    def _extract_phase_signal(self, range_bin: int, angle_bin: int):
        """
        Extracts the complex value over time at (range_bin, angle_bin),
        unwraps phase, converts to displacement, filters/smooths,
        and computes a second-derivative-based acceleration.
        """
        sig_c = self.processed_frames[:, range_bin, angle_bin]  # complex vs. frame
        dist = self._get_phase_displacement(sig_c)

        # Band-pass for displacement and a mild smoothing
        dist_f = self._bandpass_filter(dist, self.filter_range, self.acfg.fs, order=4)
        dist_s = self._smooth_savgol(dist_f, fs=self.acfg.fs, window_sec=1.0, polyorder=3)

        # Approximate acceleration via second derivative and band-pass it
        acc = self._second_derivative(dist, 1.0 / self.acfg.fs)
        acc_f = self._bandpass_filter(acc, self.acc_filter_range, self.acfg.fs, order=4)

        t = np.arange(len(dist)) / self.acfg.fs
        return {
            "time": t,
            "displacement": dist,
            "displacement_filtered": dist_f,
            "displacement_smooth": dist_s,
            "acceleration": acc,
            "acceleration_filtered": acc_f,
            "fs": self.acfg.fs
        }
    
    def _extract_raw_signal(self, range_bin: int, angle_bin: int):
        """
        Extracts the complex value over time at (range_bin, angle_bin).
        """
        return {
            "time": np.arange(len(self.processed_frames[:, range_bin, angle_bin])) / self.acfg.fs, 
            "raw": self.processed_frames[:, range_bin, angle_bin]
        }

    def _get_phase_displacement(self, complex_signal):
        """
        Convert unwrapped phase to radial displacement:
            disp = phase * c / (4*pi*Fc)
        """
        c = 3e8
        phase = np.unwrap(np.angle(complex_signal))
        phase = detrend(phase)
        disp = phase * c / (4 * np.pi * self.acfg.Fc)
        return disp

    def _bandpass_filter(self, signal, fband, fs, order=4):
        """
        Simple cascaded high-pass then low-pass (Butterworth) to form a band-pass.
        """
        # High-pass
        b, a = butter(order, fband[0] / (fs / 2), btype="high")
        y = filtfilt(b, a, signal)
        # Low-pass
        b, a = butter(order, fband[1] / (fs / 2), btype="low")
        y = filtfilt(b, a, y)
        return y

    def _second_derivative(self, x, h):
        """
        Seven-point stencil approximation of the second derivative for better stability:
            y[i] = (4*x[i] + (x[i+1]+x[i-1]) - 2*(x[i+2]+x[i-2]) - (x[i+3]+x[i-3])) / (16*h*h)
        """
        y = np.zeros_like(x)
        for i in range(3, len(x) - 3):
            y[i] = (4*x[i] + (x[i+1]+x[i-1]) - 2*(x[i+2]+x[i-2]) - (x[i+3]+x[i-3])) / (16*h*h)
        return y

    def _smooth_savgol(self, signal, fs, window_sec=1.0, polyorder=3):
        """
        Savitzky-Golay smoothing with an odd window length based on fs and window_sec.
        """
        win = max(3, int(fs*window_sec) | 1)  # force odd window length
        return savgol_filter(signal, window_length=win, polyorder=polyorder)

    # ========= Public API =========
    def get_bin_raw_data(self, range_bin: int, angle_bin: int) -> np.ndarray:
        """
        Return the raw data at the configured bin.
        """
        if self.processed_frames is None:
            raise RuntimeError("Call load_data() before getting the raw data.")
        return self.processed_frames[:, range_bin, angle_bin]

    def set_analysis_bin(self, range_bin: int, angle_bin: int) -> "RadarReader":
        """
        Set the (range_bin, angle_bin) to analyze.
        """
        if self.processed_frames is None:
            raise RuntimeError("Call load_data() before setting the analysis bin.")
        if not (0 <= range_bin < self.processed_frames.shape[1]):
            raise ValueError("range_bin out of bounds")
        if not (0 <= angle_bin < self.processed_frames.shape[2]):
            raise ValueError("angle_bin out of bounds")
        self.range_bin, self.angle_bin = range_bin, angle_bin
        print(f"[set_analysis_bin] to (r={range_bin}, a={angle_bin})")
        return self

    def get_phase_data(self) -> Dict[str, np.ndarray]:
        """
        Return the extracted time series (displacement/acceleration) at the configured bin.
        """
        if self.processed_frames is None or self.range_bin is None or self.angle_bin is None:
            raise RuntimeError("Load data and set the analysis bin first.")
        return self._extract_phase_signal(self.range_bin, self.angle_bin)

    # ========= Plotting =========
    def plot_heatmap(self, figsize=(10, 8), title=None):
        """
        Plot the time-summed 2D heatmap (range_bins × angle_bins).
        """
        if self.radar_2d_slice is None:
            raise RuntimeError("No heatmap available; call load_data() first.")
        plt.figure(figsize=figsize)
        plt.imshow(self.radar_2d_slice, aspect="auto", origin="lower",
                   extent=[0, self.acfg.AZIM_FFT, 0, self.range_limit])
        if self.range_bin is not None and self.angle_bin is not None:
            plt.plot(self.angle_bin + 0.5, self.range_bin + 0.5, 'r*', markersize=14)
        plt.xlabel("Angle bins"); plt.ylabel("Range bins")
        plt.title(title or os.path.basename(self.file_path))
        plt.colorbar(label="dB")
        plt.gca().invert_xaxis()  # optional, depending on your array convention

        return plt.gcf()

    def plot_heatmap_in_realtime(self, figsize=(10, 8), title=None, feature="originalHeatmap"):
        """
        Animate the radar_3d_slice (time × range × angle) as a dynamic heatmap.
        """

        radar_3d_slice = self.radar_3D_features_map[feature]
        if radar_3d_slice is None:
            raise RuntimeError("No heatmap available; call load_data() first.")

        T, R, A = radar_3d_slice.shape  # unpack dims

        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(radar_3d_slice[0], aspect="auto", origin="lower",
                    extent=[0, A, 0, self.range_limit], cmap="viridis")
        
        ax.set_xlabel("Angle bins")
        ax.set_ylabel("Range bins")
        ax.set_title(title or os.path.basename(self.file_path))
        fig.colorbar(im, ax=ax, label="dB")
        ax.invert_xaxis()

        # update function
        def update(frame):
            summed_slice = radar_3d_slice[frame]
            im.set_array(summed_slice) 
            ax.set_title(f"{title or os.path.basename(self.file_path)} | Time={frame:.1f}s")
            im.set_clim(vmin=summed_slice.min(), vmax=summed_slice.max())
            return [im]

        # compute frame interval from sampling frequency (in ms)
        interval_ms = 200
        ani = animation.FuncAnimation(
            fig, update, frames=T, interval=interval_ms, blit=True
        )

        plt.show()
        return ani

    def plot_phase_signals(self, figsize=(12, 8), time_range: Optional[Tuple[float, float]] = None):
        """
        Plot raw/filtered/smoothed displacement and filtered acceleration for the chosen bin.
        """
        if self.range_bin is None or self.angle_bin is None:
            raise RuntimeError("Set analysis bin first.")
        sig = self._extract_phase_signal(self.range_bin, self.angle_bin)

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        mask = slice(None)
        t = sig["time"]
        if time_range:
            mask = (t >= time_range[0]) & (t <= time_range[1])
            t = t[mask]

        axes[0,0].plot(t, sig["displacement"][mask]);           axes[0,0].set_title("Raw displacement");      axes[0,0].grid(True, alpha=.3)
        axes[0,1].plot(t, sig["displacement_filtered"][mask]);  axes[0,1].set_title("Band-passed displacement"); axes[0,1].grid(True, alpha=.3)
        axes[1,0].plot(t, sig["displacement_smooth"][mask]);    axes[1,0].set_title("Smoothed displacement");  axes[1,0].grid(True, alpha=.3)
        axes[1,1].plot(t, sig["acceleration_filtered"][mask]);  axes[1,1].set_title("Band-passed acceleration"); axes[1,1].grid(True, alpha=.3)

        for ax in axes.ravel():
            ax.set_xlabel("Time (s)")
        plt.tight_layout()
        return fig

    def plot_all(self, figsize=(20, 12), time_range: Optional[Tuple[float, float]] = None):
        """
        Convenience method: show heatmap + phase plots together.
        """
        self.plot_heatmap()
        self.plot_phase_signals(time_range=time_range)
        plt.suptitle(f"Radar Analysis - bin({self.range_bin},{self.angle_bin})")
        return plt.gcf()

    # ========= Persistence =========
    def save_processed(self, out_pkl: str):
        """
        Save processed arrays and metadata to a pickle file.
        """
        if self.processed_frames is None:
            raise RuntimeError("Nothing to save; call load_data() first.")
        data = dict(
            raw_frames=self.raw_frames,
            processed_frames=self.processed_frames,
            radar_2d_slice=self.radar_2d_slice,
            range_limit=self.range_limit,
            range_bin=self.range_bin,
            angle_bin=self.angle_bin,
            rb_cfg=self.rb_cfg.__dict__,
            acfg=self.acfg.__dict__,
            file_path=self.file_path
        )
        with open(out_pkl, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[save_processed] wrote {out_pkl}")


# ------------------------- CLI -------------------------
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Radar reader (reusing read_bin.py)")
    p.add_argument("file_path", help="Path to radar ADC binary")
    p.add_argument("--range-bin", type=int, default=None)
    p.add_argument("--angle-bin", type=int, default=None)
    p.add_argument("--plot-heatmap", action="store_true")
    p.add_argument("--plot-phase", action="store_true")
    p.add_argument("--plot-all", action="store_true")
    p.add_argument("--time-range", nargs=2, type=float, default=None)
    p.add_argument("--save-processed", default=None, help="Path to save .pkl")
    args = p.parse_args()

    reader = RadarReader(args.file_path).load_data()

    if args.range_bin is not None and args.angle_bin is not None:
        reader.set_analysis_bin(args.range_bin, args.angle_bin)

    tr = tuple(args.time_range) if args.time_range else None

    if args.plot_all:
        reader.plot_all(time_range=tr); plt.show()
    elif args.plot_phase:
        reader.plot_phase_signals(time_range=tr); plt.show()
    elif args.plot_heatmap:
        reader.plot_heatmap(); plt.show()
    else:
        # By default, show the heatmap
        reader.plot_heatmap(); plt.show()

    if args.save_processed:
        reader.save_processed(args.save_processed)
