#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
capture_LoadCell1000.py — binary serial capturer for a single-axis load cell.
Assumes each line from the serial port contains ONE floating-point value (ASCII).
Adds a timestamp per sample and stores records in a compact binary file.

Record layout (little-endian):
    header: <I I d I>
        - magic        (u32)  : 0xDEADBEEF
        - version      (u32)  : 1
        - start_time   (f64)  : Unix seconds at start
        - record_bytes (u32)  : 16  (sizeof(f64) + sizeof(f64))
    repeated records: <d d>
        - t_sec   (f64): Unix seconds for the sample (monotonic wall-clock)
        - value   (f64): load cell value parsed from the line

USAGE (matches your IMU script style):
    python capture_LoadCell1000.py <output_folder> [recording_time_seconds]

Examples:
    python capture_LoadCell1000.py quick_test 10
    python capture_LoadCell1000.py session_A

Notes:
- File is opened UNBUFFERED (buffering=0) for smooth cross-process streaming.
  This maximizes real-time visibility at the cost of more syscalls per sample.
- If you want a small buffer instead, set BUFFERING_BYTES to e.g. 4096 and
  optionally enable periodic flush.
"""

import os
import sys
import time
import struct
import datetime
import argparse
from typing import Optional

try:
    import serial  # pyserial
except ImportError:
    print("[ERROR] pyserial is required. Install with: pip install pyserial", file=sys.stderr)
    sys.exit(1)

import signal
from contextlib import contextmanager

# ---------------- Constants ----------------
MAGIC = 0xDEADBEEF
VERSION = 1
HEADER_FMT = '<I I d I'   # magic, version, start_time, record_bytes
RECORD_FMT = '<d d'       # t_sec (f64), value (f64)
RECORD_BYTES = struct.calcsize(RECORD_FMT)  # 16

DEFAULT_PORT = 'COM27'
DEFAULT_BAUD = 115200

# I/O buffering control
BUFFERING_BYTES = 0  # 0 = unbuffered; set e.g. 4096 to enable small buffering
FLUSH_EVERY_SAMPLES = 10  # only used if BUFFERING_BYTES > 0; 0 disables periodic flush

@contextmanager
def _ignore_sigint_temporarily():
    """Temporarily ignore Ctrl+C (SIGINT) so cleanup isn't interrupted."""
    try:
        old = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        old = None
    try:
        yield
    finally:
        if old is not None:
            try:
                signal.signal(signal.SIGINT, old)
            except Exception:
                pass

class LoadCell1000BinCapturer:
    def __init__(self, output_folder: str, recording_time: Optional[float] = None,
                 port: str = DEFAULT_PORT, baudrate: int = DEFAULT_BAUD):
        self.output_folder = output_folder
        self.recording_time = recording_time
        self.port = port
        self.baudrate = baudrate

        self.ser: Optional[serial.Serial] = None
        self.bin_file = None

        self.start_time: Optional[float] = None
        self.lines = 0
        self.errors = 0
        self.samples_since_flush = 0

        self.full_output_path: Optional[str] = None
        self.current_filename: Optional[str] = None

    # ------------- Setup -------------
    def _connect_serial(self) -> bool:
        try:
            self.ser = serial.Serial(
                self.port,
                self.baudrate,
                timeout=1.0,
                write_timeout=1.0,
            )
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            print(f"[INFO] Serial connected: {self.port} @ {self.baudrate}")
            return True
        except serial.SerialException as e:
            print(f"[ERROR] Could not open serial port {self.port}: {e}")
            return False

    def _create_output_file(self) -> None:
        ts = time.time()
        now = datetime.datetime.now()
        ts_base = now.strftime("%Y%m%d_%H%M%S")
        ms = now.microsecond // 1000
        self.current_filename = f"LoadCell_capture_{ts_base}{ms:03d}.bin"
        self.full_output_path = self.output_folder
        os.makedirs(self.full_output_path, exist_ok=True)

        bin_path = os.path.join(self.full_output_path, self.current_filename)
        # Open unbuffered for immediate visibility to other processes
        self.bin_file = open(bin_path, 'wb', buffering=BUFFERING_BYTES)

        # Write binary header
        header = struct.pack(HEADER_FMT, MAGIC, VERSION, ts, RECORD_BYTES)
        self.bin_file.write(header)
        # If using buffered I/O, consider flushing header immediately
        if BUFFERING_BYTES != 0:
            self.bin_file.flush()

        print(f"[INFO] Binary file created: {bin_path}")

    # ------------- Core capture -------------
    def run(self) -> int:
        if not self._connect_serial():
            return 1
        self._create_output_file()

        self.start_time = time.time()
        t0 = self.start_time
        print("[INFO] Capture started. Press Ctrl+C to stop.")
        print(f"       Output dir: {self.full_output_path}")
        print(f"       File: {self.current_filename}")

        try:
            while True:
                if self.recording_time is not None and (time.time() - t0) >= self.recording_time:
                    print(f"[INFO] Recording time limit ({self.recording_time}s) reached.")
                    break

                raw = self.ser.readline() if self.ser is not None else b''
                if not raw:
                    continue

                s = raw.decode('utf-8', errors='ignore').strip()
                if not s:
                    continue

                try:
                    value = float(s)
                except ValueError:
                    self.errors += 1
                    if self.errors <= 5:
                        print(f"[WARN] Non-numeric line ignored (#{self.errors}): {s!r}")
                    continue

                t_sec = time.time()
                rec = struct.pack(RECORD_FMT, t_sec, value)
                self.bin_file.write(rec)
                self.lines += 1
                self.samples_since_flush += 1

                # Optional periodic flush if buffering is enabled
                if BUFFERING_BYTES != 0 and FLUSH_EVERY_SAMPLES > 0 and \
                   self.samples_since_flush >= FLUSH_EVERY_SAMPLES:
                    self.bin_file.flush()
                    self.samples_since_flush = 0                    

        except KeyboardInterrupt:
            print("\n[INFO] KeyboardInterrupt received.")
        finally:
            self._close()

        print("[INFO] Capture stopped.")
        print(f"[INFO] Total samples: {self.lines}, errors: {self.errors}")
        if self.full_output_path and self.current_filename:
            print(f"[INFO] Binary saved to: {os.path.join(self.full_output_path, self.current_filename)}")
        return 0

    # ------------- Teardown -------------
    def _close(self) -> None:
        try:
            if self.bin_file:
                self.bin_file.flush()
                self.bin_file.close()
        except Exception:
            pass

        try:
            if self.ser and self.ser.is_open:
                if hasattr(self.ser, 'cancel_read'):
                    try:
                        self.ser.cancel_read()
                    except Exception:
                        pass
                if hasattr(self.ser, 'cancel_write'):
                    try:
                        self.ser.cancel_write()
                    except Exception:
                        pass

                time.sleep(0.01)

                with _ignore_sigint_temporarily():
                    try:
                        self.ser.close()
                    except KeyboardInterrupt:
                        pass
        except Exception:
            pass


    # ------------- Utility -------------
    def print_current_file_size(self):
        if not (self.bin_file and not self.bin_file.closed):
            print("[WARN] Binary file is not open.")
            return
        try:
            size = os.fstat(self.bin_file.fileno()).st_size
            print(f"[INFO] Current file size: {size} bytes")
        except Exception as e:
            print(f"[WARN] Cannot stat file: {e}")


# ------------- CLI -------------

def parse_arguments():
    if len(sys.argv) < 2:
        print("Usage: python capture_LoadCell1000.py <output_folder> [recording_time_seconds]")
        print("  output_folder: Subfolder under ./data to save the binary")
        print("  recording_time_seconds: Optional duration (default: continuous)")
        print("\nExamples:")
        print("  python capture_LoadCell1000.py quick_test 10")
        print("  python capture_LoadCell1000.py session_A")
        sys.exit(1)

    output_folder = sys.argv[1]
    recording_time = None

    if len(sys.argv) >= 3:
        try:
            recording_time = float(sys.argv[2])
            if recording_time <= 0:
                print("[ERROR] Recording time must be positive")
                sys.exit(1)
        except ValueError:
            print("[ERROR] Recording time must be a valid number")
            sys.exit(1)

    port = os.environ.get('LOADCELL_PORT', DEFAULT_PORT)
    try:
        baud = int(os.environ.get('LOADCELL_BAUD', DEFAULT_BAUD))
    except ValueError:
        baud = DEFAULT_BAUD

    return output_folder, recording_time, port, baud


def main() -> int:
    output_folder, recording_time, port, baud = parse_arguments()
    print("LoadCell1000 Capturer (Binary)")
    print("==============================")
    print(f"Output folder: {output_folder}")
    if recording_time:
        print(f"Recording time: {recording_time} seconds")
    else:
        print("Recording time: Continuous (until stopped)")
    print(f"Serial: {port} @ {baud}")
    print()

    capturer = LoadCell1000BinCapturer(
        output_folder=output_folder,
        recording_time=recording_time,
        port=port,
        baudrate=baud,
    )
    return capturer.run()


if __name__ == '__main__':
    raise SystemExit(main())
    # python capture_LoadCell1000.py data/realtime_test 3600
