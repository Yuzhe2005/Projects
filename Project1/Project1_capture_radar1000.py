from steaming import adcCapThread
import time
import sys
from radar_params import FRAME_RATE  # kept for parity; not used for timing control
import os
import datetime

def main():
    # ---- Parse arguments ----
    if len(sys.argv) < 3:
        print("Usage: python capture.py <output_dir> <duration_seconds>")
        print("Example: python capture.py .\\data\\test 10")
        sys.exit(1)

    out_dir = sys.argv[1]
    try:
        duration = float(sys.argv[2])
        if duration <= 0:
            raise ValueError
    except ValueError:
        print("[ERROR] duration must be a positive number (seconds)")
        sys.exit(1)

    # ---- Ensure output directory exists ----
    os.makedirs(out_dir, exist_ok=True)

    # ---- Build filename with millisecond resolution: YYYYMMDD_HHMMSSmmm ----
    now = datetime.datetime.now()
    ts_base = now.strftime("%Y%m%d_%H%M%S")
    ms = now.microsecond // 1000
    filename = f"Radar_capture_{ts_base}{ms:03d}.bin"
    filepath = os.path.join(out_dir, filename)

    # ---- Start capture thread and timing ----
    a = adcCapThread(1, "adc")
    a.start()

    print(f"Recording from radar to {filepath} for {duration} seconds")
    start_time = time.time()
    stop_time = start_time + duration

    # Open unbuffered so another process can tail the file smoothly if needed
    f = open(filepath, "wb", buffering=0)
    try:
        while True:
            # Stop by wall clock, not by frame counting
            if time.time() >= stop_time:
                break

            readItem, itemNum, lostPacketFlag = a.getFrame()

            if itemNum > 0:
                # Assume readItem is a NumPy array-like object
                f.write(readItem.tobytes())

            elif itemNum == -1:
                # Device or data error; readItem may contain an error message
                print(readItem)

            elif itemNum == -2:
                # No data available momentarily; sleep briefly to avoid busy-wait
                time.sleep(0.04)

    except KeyboardInterrupt:
        print("\n[INFO] KeyboardInterrupt received.")
    finally:
        # Signal the capture thread to stop and close resources
        a.whileSign = False
        try:
            f.close()
        except Exception:
            pass
        # Optionally wait a bit for the thread to finish if it provides join()
        try:
            a.join(timeout=1.0)
        except Exception:
            pass

    print("Done")
    print('\a')  # Beep on completion

if __name__ == '__main__':
    main()
