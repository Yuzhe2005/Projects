#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced LoadCell Reader with data storage, plotting, and statistics capabilities.

File layout (little-endian):
  Header:  <I I d I>  (magic=0xDEADBEEF, version=1, start_time:f64, record_bytes=16)
  Record:  <d d>      (t_sec:f64, value:f64)

Usage:
    reader = LoadCellBinReader("data/file.bin")
    reader.load_data()  # Load data into memory
    reader.plot()       # Plot the data
    reader.show_stats() # Display statistics
    reader.save_csv("output.csv")  # Save to CSV
    reader.save_npy("output.npz")  # Save to NPZ
"""

import os
import sys
import struct
from typing import Optional, Tuple, Dict, Any
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timezone

# Optional pandas import
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

MAGIC = 0xDEADBEEF
HEADER_FMT = '<I I d I'   # magic, version, start_time, record_bytes
RECORD_FMT = '<d d'       # t_sec, value
HEADER_SIZE = struct.calcsize(HEADER_FMT)
RECORD_SIZE = struct.calcsize(RECORD_FMT)  # 16


class LoadCellBinReader:
    """Enhanced LoadCell binary file reader with data storage and analysis capabilities."""
    
    def __init__(self, file_path: str):
        """Initialize reader with file path."""
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # File metadata
        self.magic = None
        self.version = None
        self.start_time = None
        self.record_bytes = None
        self.n_records = None
        
        # Data storage
        self.t_sec = None  # Time array
        self.value = None  # Value array
        self.fs = None
        self.is_loaded = False
        
        # Statistics cache
        self._stats_cache = None
        
        # Read file header and validate
        self._read_file_info()
    
    def _read_file_info(self):
        """Read and validate file header information."""
        with open(self.file_path, 'rb') as f:
            # Read header
            buf = f.read(HEADER_SIZE)
            if len(buf) != HEADER_SIZE:
                raise ValueError("Header too short.")
            
            self.magic, self.version, self.start_time, self.record_bytes = struct.unpack(HEADER_FMT, buf)
            
            # Validate header
            if self.magic != MAGIC:
                raise ValueError(f"Wrong magic: 0x{self.magic:08X} != 0x{MAGIC:08X}")
            if self.record_bytes != RECORD_SIZE:
                raise ValueError(f"Record size mismatch: file={self.record_bytes}, expected={RECORD_SIZE}")
            
            # Calculate number of records
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size < HEADER_SIZE:
                raise ValueError("File too small for header.")
            
            payload = size - HEADER_SIZE
            if payload % RECORD_SIZE != 0:
                payload -= (payload % RECORD_SIZE)
            self.n_records = payload // RECORD_SIZE
    
    def load_data(self) -> 'LoadCellBinReader':
        """Load all data into memory for analysis and plotting."""
        if self.n_records == 0:
            self.t_sec = np.array([], dtype=np.float64)
            self.value = np.array([], dtype=np.float64)
        else:
            with open(self.file_path, 'rb') as f:
                f.seek(HEADER_SIZE, os.SEEK_SET)
                buf = f.read(self.n_records * RECORD_SIZE)
                arr = np.frombuffer(buf, dtype='<f8').reshape(-1, 2)
                self.t_sec = arr[:, 0].copy()
                self.value = arr[:, 1].copy()

        self.fs = len(self.t_sec)/(self.t_sec[-1] - self.t_sec[0])
        
        self.is_loaded = True
        self._stats_cache = None  # Reset stats cache
        return self
    
    def load_range(self, t_min: float, t_max: float, chunk_size: int = 200_000) -> 'LoadCellBinReader':
        """Load data within time range [t_min, t_max] (Unix seconds)."""
        ts_list = []
        vs_list = []
        
        with open(self.file_path, 'rb') as f:
            offset = HEADER_SIZE
            remaining = self.n_records
            
            while remaining > 0:
                n = min(chunk_size, remaining)
                f.seek(offset, os.SEEK_SET)
                buf = f.read(n * RECORD_SIZE)
                arr = np.frombuffer(buf, dtype='<f8').reshape(-1, 2)
                t, v = arr[:, 0], arr[:, 1]
                
                mask = (t >= t_min) & (t <= t_max)
                if mask.any():
                    ts_list.append(t[mask])
                    vs_list.append(v[mask])
                
                offset += n * RECORD_SIZE
                remaining -= n
        
        if not ts_list:
            self.t_sec = np.array([], dtype=np.float64)
            self.value = np.array([], dtype=np.float64)
        else:
            self.t_sec = np.concatenate(ts_list)
            self.value = np.concatenate(vs_list)
        
        self.is_loaded = True
        self._stats_cache = None
        return self
    
    def _ensure_data_loaded(self):
        """Ensure data is loaded before operations."""
        if not self.is_loaded:
            self.load_data()
    
    def get_stats(self) -> Dict[str, Any]:
        """Calculate and return comprehensive statistics."""
        self._ensure_data_loaded()
        
        if self._stats_cache is not None:
            return self._stats_cache
        
        if self.t_sec.size == 0:
            return {"empty": True, "n_records": 0}
        
        # Time statistics
        duration = self.t_sec[-1] - self.t_sec[0]
        dt = np.diff(self.t_sec)
        sample_rate = 1.0 / np.median(dt) if dt.size > 0 else float('nan')
        
        # Value statistics
        v_stats = {
            'min': np.min(self.value),
            'max': np.max(self.value),
            'mean': np.mean(self.value),
            'std': np.std(self.value),
            'median': np.median(self.value),
            'q25': np.percentile(self.value, 25),
            'q75': np.percentile(self.value, 75),
            'range': np.ptp(self.value)  # peak-to-peak
        }
        
        # Time statistics
        start_datetime = datetime.fromtimestamp(self.t_sec[0], tz=timezone.utc)
        end_datetime = datetime.fromtimestamp(self.t_sec[-1], tz=timezone.utc)
        
        stats = {
            'empty': False,
            'file_path': str(self.file_path),
            'n_records': self.t_sec.size,
            'duration_sec': duration,
            'sample_rate_hz': sample_rate,
            'start_time_unix': self.t_sec[0],
            'end_time_unix': self.t_sec[-1],
            'start_datetime': start_datetime,
            'end_datetime': end_datetime,
            'value_stats': v_stats
        }
        
        self._stats_cache = stats
        return stats
    
    def show_stats(self, detailed: bool = True):
        """Print comprehensive statistics."""
        stats = self.get_stats()
        
        if stats.get('empty', False):
            print(f"[STATS] {self.file_path.name}: No data")
            return
        
        print(f"[STATS] {self.file_path.name}")
        print("=" * 50)
        
        # Basic info
        print(f"Records     : {stats['n_records']:,}")
        print(f"Duration    : {stats['duration_sec']:.3f} s ({stats['duration_sec']/60:.2f} min)")
        print(f"Sample Rate : {stats['sample_rate_hz']:.2f} Hz")
        print()
        
        # Time range
        print("Time Range:")
        print(f"  Start: {stats['start_datetime'].strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"  End  : {stats['end_datetime'].strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"  Unix : [{stats['start_time_unix']:.6f}, {stats['end_time_unix']:.6f}]")
        print()
        
        # Value statistics
        v = stats['value_stats']
        print("Value Statistics:")
        print(f"  Min    : {v['min']:.6f}")
        print(f"  Max    : {v['max']:.6f}")
        print(f"  Mean   : {v['mean']:.6f}")
        print(f"  Median : {v['median']:.6f}")
        print(f"  Std    : {v['std']:.6f}")
        print(f"  Range  : {v['range']:.6f}")
        
        if detailed:
            print(f"  Q25    : {v['q25']:.6f}")
            print(f"  Q75    : {v['q75']:.6f}")
    
    def plot(self, figsize: Tuple[int, int] = (12, 6), time_format: str = 'unix', 
             title: Optional[str] = None, save_path: Optional[str] = None, 
             show: bool = True, start_at: int = 0) -> plt.Figure:
        """
        Plot the loaded data.
        
        Args:
            figsize: Figure size (width, height)
            time_format: 'unix' for Unix timestamps, 'datetime' for formatted dates
            title: Custom plot title
            save_path: Path to save the plot image
            show: Whether to display the plot
        """
        self._ensure_data_loaded()
        
        if self.t_sec.size == 0:
            print("No data to plot")
            return None
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if time_format == 'datetime':
            # Convert Unix timestamps to datetime objects
            times = [datetime.fromtimestamp(t, tz=timezone.utc) for t in self.t_sec]
            ax.plot(times, self.value, 'b-', linewidth=0.8)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            ax.xaxis.set_major_locator(mdates.SecondLocator(interval=max(1, int(len(times)/10))))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            ax.set_xlabel('Time (UTC)')
        else:
            ax.plot(self.t_sec[start_at:], self.value[start_at:], 'b-', linewidth=0.8)
            ax.set_xlabel('Time (Unix seconds)')
        
        ax.set_ylabel('Load Cell Value')
        ax.grid(True, alpha=0.3)
        
        # Set title
        if title is None:
            stats = self.get_stats()
            title = f"{self.file_path.name} - {stats['n_records']:,} samples, {stats['duration_sec']:.1f}s"
        ax.set_title(title)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        
        if show:
            plt.show()
        
        return fig
    
    def save_csv(self, output_path: str, include_datetime: bool = True):
        """Save data to CSV file."""
        self._ensure_data_loaded()
        
        if not HAS_PANDAS:
            # Fallback without pandas
            with open(output_path, 'w') as f:
                if include_datetime:
                    f.write("t_sec,datetime_utc,value\n")
                    for t, v in zip(self.t_sec, self.value):
                        dt = datetime.fromtimestamp(t, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S.%f')
                        f.write(f"{t:.6f},{dt},{v:.6f}\n")
                else:
                    f.write("t_sec,value\n")
                    for t, v in zip(self.t_sec, self.value):
                        f.write(f"{t:.6f},{v:.6f}\n")
        else:
            # Use pandas for better CSV handling
            data = {"t_sec": self.t_sec, "value": self.value}
            if include_datetime:
                data["datetime_utc"] = pd.to_datetime(self.t_sec, unit='s', utc=True)
            
            df = pd.DataFrame(data)
            df.to_csv(output_path, index=False, float_format='%.6f')
        
        print(f"Data saved to CSV: {output_path}")
    
    def save_npy(self, output_path: str):
        """Save data to NumPy compressed format."""
        self._ensure_data_loaded()
        
        np.savez_compressed(output_path, 
                          t_sec=self.t_sec, 
                          value=self.value,
                          start_time=self.start_time,
                          file_path=str(self.file_path))
        print(f"Data saved to NPZ: {output_path}")
    
    def save_excel(self, output_path: str):
        """Save data to Excel file (requires pandas and openpyxl)."""
        if not HAS_PANDAS:
            raise RuntimeError("pandas required for Excel export. Install with: pip install pandas openpyxl")
        
        self._ensure_data_loaded()
        
        # Create DataFrame with multiple columns
        df = pd.DataFrame({
            't_sec': self.t_sec,
            'datetime_utc': pd.to_datetime(self.t_sec, unit='s', utc=True),
            'value': self.value
        })
        
        # Add statistics sheet
        stats = self.get_stats()
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Main data
            df.to_excel(writer, sheet_name='Data', index=False)
            
            # Statistics summary
            if not stats.get('empty', True):
                stats_data = {
                    'Metric': ['Records', 'Duration (s)', 'Sample Rate (Hz)', 
                              'Value Min', 'Value Max', 'Value Mean', 'Value Std'],
                    'Value': [stats['n_records'], stats['duration_sec'], stats['sample_rate_hz'],
                             stats['value_stats']['min'], stats['value_stats']['max'], 
                             stats['value_stats']['mean'], stats['value_stats']['std']]
                }
                stats_df = pd.DataFrame(stats_data)
                stats_df.to_excel(writer, sheet_name='Statistics', index=False)
        
        print(f"Data saved to Excel: {output_path}")
    
    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the loaded data as (time, value) arrays."""
        self._ensure_data_loaded()
        return self.t_sec.copy(), self.value.copy()
    
    def get_dataframe(self):
        """Return data as pandas DataFrame (if pandas available)."""
        if not HAS_PANDAS:
            raise RuntimeError("pandas not installed. Install with: pip install pandas")
        
        self._ensure_data_loaded()
        return pd.DataFrame({
            't_sec': self.t_sec,
            'datetime_utc': pd.to_datetime(self.t_sec, unit='s', utc=True),
            'value': self.value
        })
    
    def __repr__(self):
        """String representation of the reader."""
        if not self.is_loaded:
            return f"LoadCellBinReader('{self.file_path}', {self.n_records} records, not loaded)"
        else:
            return f"LoadCellBinReader('{self.file_path}', {self.t_sec.size} records loaded)"


# Convenience function for quick usage
def quick_plot(file_path: str, **kwargs):
    """Quick plot function for immediate visualization."""
    reader = LoadCellBinReader(file_path)
    reader.load_data()
    return reader.plot(**kwargs)


# Example usage and testing
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced LoadCell Reader")
    parser.add_argument('file_path', help="Path to LoadCell binary file")
    parser.add_argument('--stats', action='store_true', help="Show statistics")
    parser.add_argument('--plot', action='store_true', help="Plot data")
    parser.add_argument('--save-csv', help="Save to CSV file")
    parser.add_argument('--save-npy', help="Save to NPZ file")
    parser.add_argument('--save-excel', help="Save to Excel file")
    parser.add_argument('--range', nargs=2, type=float, help="Time range [t_min, t_max] in Unix seconds")
    
    args = parser.parse_args()
    
    try:
        # Initialize reader
        reader = LoadCellBinReader(args.file_path)
        
        # Load data (full or range)
        if args.range:
            reader.load_range(args.range[0], args.range[1])
            print(f"Loaded data in range [{args.range[0]}, {args.range[1]}]")
        else:
            reader.load_data()
        
        # Show statistics
        if args.stats:
            reader.show_stats()
        
        # Plot data
        if args.plot:
            reader.plot()
        
        # Save data
        if args.save_csv:
            reader.save_csv(args.save_csv)
        
        if args.save_npy:
            reader.save_npy(args.save_npy)
        
        if args.save_excel:
            reader.save_excel(args.save_excel)
            
        # If no specific action requested, show basic stats
        if not any([args.stats, args.plot, args.save_csv, args.save_npy, args.save_excel]):
            reader.show_stats(detailed=False)
    
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)