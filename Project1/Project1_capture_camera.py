import time
import scipy.io as sio
import os
import datetime
import sys
import cv2

# ------------- CLI -------------

def parse_arguments():
    if len(sys.argv) < 2:
        print("Usage: python capture_camera.py <output_folder> [recording_time_seconds]")
        print("  output_folder: folder to save the binary")
        print("  recording_time_seconds: Optional duration (default: 10 seconds)")
        print("\nExamples:")
        print("  python capture_camera.py quick_test 10")
        print("  python capture_camera.py session_A")
        sys.exit(1)

    output_folder = sys.argv[1]
    recording_time = 10

    if len(sys.argv) >= 3:
        try:
            recording_time = float(sys.argv[2])
            if recording_time <= 0:
                print("[ERROR] Recording time must be positive")
                sys.exit(1)
        except ValueError:
            print("[ERROR] Recording time must be a valid number")
            sys.exit(1)

    return output_folder, recording_time


def main():
    output_folder, recording_time = parse_arguments()
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera.")
        exit()

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ts = time.time()
    now = datetime.datetime.now()
    ts_base = now.strftime("%Y%m%d_%H%M%S")
    ms = now.microsecond // 1000
    folder_name = f"camera_capture_{ts_base}{ms:03d}"

    output_folder = os.path.join(output_folder, folder_name)
    os.makedirs(output_folder, exist_ok=True)

    print("camera capturing started")
    print("==============================")
    print(f"Output folder: {output_folder}")
    print(f"Recording time: {recording_time} seconds")
    print(f"frame width: {frame_width}, frame height: {frame_height}")
    print()

    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            # timestamp refered to ts in seconds
            relative_time = time.time() - ts

            filename = os.path.join(output_folder, f"frame_{frame_idx:04d}_{relative_time}.jpg")
            cv2.imwrite(filename, frame)
            frame_idx += 1

            if time.time() - ts >= recording_time:
                break

        cap.release()
        cv2.destroyAllWindows()
        print(f"Saved {frame_idx} frames to folder: {output_folder}")


    except ConnectionResetError:
        print("Connection closed by client.")



if __name__ == '__main__':
    main()