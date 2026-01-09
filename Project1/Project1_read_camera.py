# import cv2
# import glob
# import os
# import numpy as np
# import subprocess

# def images_to_video(input_folder, output_file):
#     """
#     Convert sequential images with timestamps in filenames into a video.

#     Parameters:
#         input_folder (str): Path to folder containing images (frame_XXXX_<timestamp>.jpg).
#         output_file (str): Path to output video file (.mp4).
#     """
#     # if output_file exists, delete it, stop the function
#     if os.path.exists(output_file):
#         print(f"Output file already exists: {output_file}")
#         return

#     # Collect images sorted by frame index
#     images = sorted(glob.glob(os.path.join(input_folder, "frame_*.jpg")))
#     if not images:
#         raise ValueError(f"No images found in {input_folder}")

#     # Extract timestamps from filenames
#     timestamps = []
#     for f in images:
#         ts_str = os.path.basename(f).split("_")[2].replace(".jpg", "")
#         timestamps.append(float(ts_str))

#     # Estimate FPS from median difference
#     diffs = np.diff(timestamps)
#     fps = round(1 / np.median(diffs)) if len(diffs) > 0 else 10  # fallback 10 FPS
#     print(f"Estimated FPS: {fps}")

#     # Read first image to get size
#     frame0 = cv2.imread(images[0])
#     h, w, _ = frame0.shape

#     # Create video writer
#     out = cv2.VideoWriter(output_file, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

#     for img in images:
#         frame = cv2.imread(img)
#         out.write(frame)

#     out.release()
#     print(f"Video saved at: {output_file}")


# mp4_dir_output = os.path.dirname(aligner.camera.path)
# mp4_output = mp4_dir_output + "/video_raw.mp4"
# vit_location_capture_output = os.path.join(mp4_dir_output, "vit_location_capture")
# images_to_video(aligner.camera.path, mp4_output)

# # if video_raw_result_points.csv exist in vit_location_capture, skip the command
# if os.path.exists(os.path.join(vit_location_capture_output, "video_raw_result_points.csv")):
#     print("video_raw_result_points.csv already exists, skipping command")
# else:
#   cmd = [
#       r".\DatasetGenerator_vit_helper.bat",
#       mp4_output,
#       vit_location_capture_output
#   ]
#   # Run the command and wait until it finishes
#   result = subprocess.run(cmd, shell=True)

# # .\DatasetGenerator_vit_helper.bat 
# # 0928_Jiangyifei_CC\0928_cc_left_5lb_40cm_r1\camera_capture_20250928_183844291\frame_0000_1.4312574863433838.jpg 
# # 0928_Jiangyifei_CC\0928_cc_left_5lb_40cm_r1\vit_location_capture

import glob
import os
import numpy as np
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple
import pandas as pd
import cv2
import math



class CameraReader:
    """
    Reader class for loading and processing sequential camera images with timestamps.
    
    Expected filename format: frame_XXXX_<timestamp>.jpg
    Example: frame_0000_1.4312574863433838.jpg
    """
    
    def __init__(self, image_folder_path: str):
        """
        Initialize the CameraReader.
        
        Parameters:
            image_folder_path (str): Path to folder containing timestamped image frames
        """
        self.image_folder_path = Path(image_folder_path)
        self.images: List[str] = []
        self.timestamps: List[float] = []
        self.fps: Optional[float] = None
        self.frame_shape: Optional[Tuple[int, int, int]] = None
        self.video_path: Optional[str] = None
        self.vit_output_path: Optional[str] = None
        self.shift_ms: Optional[int] = None
        
        if not self.image_folder_path.exists():
            raise ValueError(f"Image folder does not exist: {image_folder_path}")
    
    def load_data(self):
        """
        Load image paths and extract timestamps from filenames.
        Automatically calculates FPS from timestamp differences.
        """
        # Collect images sorted by frame index
        pattern = str(self.image_folder_path / "frame_*.jpg")
        self.images = sorted(glob.glob(pattern))
        
        if not self.images:
            raise ValueError(f"No images found in {self.image_folder_path}")
        
        print(f"Found {len(self.images)} images")
        
        # Extract timestamps from filenames
        self.timestamps = []
        for img_path in self.images:
            try:
                # Parse: frame_0000_1.4312574863433838.jpg -> 1.4312574863433838
                filename = os.path.basename(img_path)
                ts_str = filename.split("_")[2].replace(".jpg", "")
                self.timestamps.append(float(ts_str))
            except (IndexError, ValueError) as e:
                raise ValueError(f"Invalid filename format: {img_path}. Expected: frame_XXXX_<timestamp>.jpg") from e
        
        self.timestamps = np.array(self.timestamps)

        # Calculate FPS from median timestamp difference
        if len(self.timestamps) > 1:
            diffs = np.diff(self.timestamps)
            median_diff = np.median(diffs)
            self.fps = round(1 / median_diff) if median_diff > 0 else 10
        else:
            self.fps = 10  # Default fallback
        
        print(f"Estimated FPS: {self.fps}")
        
        # Get frame dimensions from first image
        first_frame = cv2.imread(self.images[0])
        if first_frame is None:
            raise ValueError(f"Could not read first image: {self.images[0]}")
        self.frame_shape = first_frame.shape
        print(f"Frame shape: {self.frame_shape} (H, W, C)")
        
        return self
    
    def create_video(self, output_path: Optional[str] = None, 
                    codec: str = 'mp4v', 
                    overwrite: bool = False) -> str:
        """
        Create a video from the loaded images.
        
        Parameters:
            output_path (str, optional): Output video path. Defaults to video_raw.mp4 in parent folder
            codec (str): FourCC codec ('mp4v', 'avc1', 'H264', 'XVID')
            overwrite (bool): If True, overwrite existing video file
            
        Returns:
            str: Path to created video file
        """
        if not self.images:
            raise RuntimeError("No images loaded. Call load_data() first.")
        
        # Default output path
        if output_path is None:
            parent_dir = self.image_folder_path.parent
            output_path = str(parent_dir / "video_raw.mp4")
        
        self.video_path = output_path
        
        # Check if file exists
        if os.path.exists(output_path) and not overwrite:
            print(f"Video already exists: {output_path}")
            return output_path
        
        # Create video writer
        h, w = self.frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (w, h))
        
        if not out.isOpened():
            raise RuntimeError(f"Failed to create video writer with codec '{codec}'")
        
        # Write frames
        print(f"Creating video: {output_path}")
        for i, img_path in enumerate(self.images):
            frame = cv2.imread(img_path)
            if frame is None:
                print(f"Warning: Could not read frame {i}: {img_path}")
                continue
            out.write(frame)
        
        out.release()
        print(f"Video saved: {output_path}")
        
        return output_path
    
    def run_vit_processing(self, batch_script_path: str = r".\DatasetGenerator_vit_helper.bat",
                          output_folder: Optional[str] = None,
                          skip_if_exists: bool = True) -> int:
        """
        Run external ViT helper batch script to process the video.
        
        Parameters:
            batch_script_path (str): Path to the batch script
            output_folder (str, optional): Output folder for results. Defaults to vit_location_capture
            skip_if_exists (bool): Skip if result CSV already exists
            
        Returns:
            int: Return code from subprocess (0 = success)
        """
        if self.video_path is None:
            raise RuntimeError("No video created yet. Call create_video() first.")
        
        # Default output folder
        if output_folder is None:
            parent_dir = Path(self.video_path).parent
            output_folder = str(parent_dir / "vit_location_capture")
        
        # Check if results already exist
        result_csv = os.path.join(output_folder, "video_raw_result_points.csv")
        self.vit_output_path = result_csv
        if skip_if_exists and os.path.exists(result_csv):
            print(f"Results already exist: {result_csv}")
            return 0
        
        # Create output folder if needed
        os.makedirs(output_folder, exist_ok=True)
        
        # Run batch script
        cmd = [batch_script_path, self.video_path, output_folder]
        print(f"Running command: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"Error running batch script:")
            print(f"Return code: {result.returncode}")
            print(f"stderr: {result.stderr}")
        else:
            print(f"ViT processing completed successfully")
            
        return result.returncode
    
    def get_frame(self, index: int) -> np.ndarray:
        """
        Load and return a specific frame by index.
        
        Parameters:
            index (int): Frame index
            
        Returns:
            numpy.ndarray: Frame image
        """
        if not self.images:
            raise RuntimeError("No images loaded. Call load_data() first.")
        
        if index < 0 or index >= len(self.images):
            raise IndexError(f"Frame index {index} out of range [0, {len(self.images)-1}]")
        
        frame = cv2.imread(self.images[index])
        if frame is None:
            raise ValueError(f"Could not read frame {index}: {self.images[index]}")
        
        return frame
    
    def __len__(self) -> int:
        """Return number of frames."""
        return len(self.images)
    
    def __repr__(self) -> str:
        return (f"CameraReader(path='{self.image_folder_path}', "
                f"frames={len(self.images)}, fps={self.fps})")

    def visualize_keypoints(self, 
                           person_id: int = 1,
                           keypoint_indices: Optional[List[int]] = None,
                           output_suffix: str = "keypoints",
                           draw_skeleton: bool = True,
                           show_labels: bool = True,
                           confidence_threshold: float = 0.3) -> str:
        """
        Create a video with keypoint visualizations overlaid on frames.
        
        Parameters:
            person_id (int): ID of person to visualize (default: 1)
            keypoint_indices (list, optional): List of keypoint indices to show. 
                                              If None, shows all keypoints (0-16)
            output_suffix (str): Suffix for output filename (default: "keypoints")
            draw_skeleton (bool): Whether to draw skeleton connections (default: True)
            show_labels (bool): Whether to show keypoint labels (default: True)
            confidence_threshold (float): Minimum confidence to show labels (default: 0.3)
            
        Returns:
            str: Path to output video file
            
        Raises:
            RuntimeError: If VIT processing hasn't been run yet
        """
        if self.vit_output_path is None or not os.path.exists(self.vit_output_path):
            raise RuntimeError("VIT results not found. Run run_vit_processing() first.")
        
        if self.video_path is None or not os.path.exists(self.video_path):
            raise RuntimeError("Video not found. Run create_video() first.")
        
        # Default to all keypoints if not specified
        if keypoint_indices is None:
            keypoint_indices = list(range(17))  # 0-16 for standard pose keypoints
        
        # Load VIT results
        print(f"Loading keypoint data from: {self.vit_output_path}")
        df = pd.read_csv(self.vit_output_path)
        
        if person_id == -1:
            # only pick the first person if there is multipule people at single frame
            df_filtered = df[df['frame'].isin(df['frame'].unique())].copy()
            df_filtered = df_filtered[df_filtered['kpt_idx'].isin(keypoint_indices)].copy()
        else:
            # Filter for selected person and keypoints
            df_person = df[df['person_id'] == person_id].copy()
            df_filtered = df_person[df_person['kpt_idx'].isin(keypoint_indices)].copy()
        
        if len(df_filtered) == 0:
            print(f"Warning: No keypoints found for person_id={person_id}")
            return None
        
        print(f"Found {len(df_filtered)} keypoint detections for person {person_id}")
        
        # Open input video
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Output path in same directory
        video_dir = Path(self.video_path).parent
        output_path = str(video_dir / f"video_{output_suffix}_person{person_id}.mp4")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            raise RuntimeError(f"Failed to create video writer: {output_path}")
        
        # Color map for different keypoints (BGR format)
        colors = {
            0: (255, 0, 0),      # nose - blue
            1: (255, 100, 0),    # left_eye - cyan-ish
            2: (255, 0, 100),    # right_eye - light blue
            3: (200, 150, 0),    # left_ear
            4: (200, 0, 150),    # right_ear
            5: (0, 255, 0),      # left_shoulder - green
            6: (0, 0, 255),      # right_shoulder - red
            7: (0, 255, 255),    # left_elbow - yellow
            8: (255, 0, 255),    # right_elbow - magenta
            9: (100, 255, 100),  # left_wrist - light green
            10: (100, 100, 255), # right_wrist - light red
            11: (200, 200, 0),   # left_hip - cyan-ish
            12: (200, 0, 200),   # right_hip - purple
            13: (150, 255, 150), # left_knee
            14: (150, 150, 255), # right_knee
            15: (50, 255, 50),   # left_ankle
            16: (50, 50, 255),   # right_ankle
        }
        
        # Define skeleton connections
        skeleton = [
            (5, 7), (7, 9),      # left arm: shoulder -> elbow -> wrist
            (6, 8), (8, 10),     # right arm
            (5, 6),              # shoulders
            (5, 11), (6, 12),    # torso
            (11, 12),            # hips
            (11, 13), (13, 15),  # left leg
            (12, 14), (14, 16),  # right leg
            (0, 1), (0, 2),      # nose to eyes
            (1, 3), (2, 4),      # eyes to ears
        ]
        
        frame_idx = 0
        print(f"Processing video with person_id={person_id} keypoints...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Get keypoints for current frame
            frame_kpts = df_filtered[df_filtered['frame'] == frame_idx]
            
            # Draw skeleton connections first (so they appear under keypoints)
            if draw_skeleton and len(frame_kpts) > 0:
                for kpt1_idx, kpt2_idx in skeleton:
                    # Only draw if both keypoints are in our selected set
                    if kpt1_idx not in keypoint_indices or kpt2_idx not in keypoint_indices:
                        continue
                    
                    kpt1 = frame_kpts[frame_kpts['kpt_idx'] == kpt1_idx]
                    kpt2 = frame_kpts[frame_kpts['kpt_idx'] == kpt2_idx]
                    
                    if len(kpt1) > 0 and len(kpt2) > 0:
                        x1, y1 = int(kpt1.iloc[0]['x']), int(kpt1.iloc[0]['y'])
                        x2, y2 = int(kpt2.iloc[0]['x']), int(kpt2.iloc[0]['y'])
                        score1, score2 = kpt1.iloc[0]['score'], kpt2.iloc[0]['score']
                        
                        # Draw line if both points are visible and confident
                        if (0 <= x1 < width and 0 <= y1 < height and 
                            0 <= x2 < width and 0 <= y2 < height and
                            score1 > confidence_threshold and score2 > confidence_threshold):
                            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw keypoints on top
            for _, row in frame_kpts.iterrows():
                x = int(row['x'])
                y = int(row['y'])
                kpt_idx = int(row['kpt_idx'])
                kpt_name = row['kpt_name']
                score = row['score']
                
                # Only draw if keypoint is within frame bounds
                if 0 <= x < width and 0 <= y < height:
                    # Get color for this keypoint
                    color = colors.get(kpt_idx, (255, 255, 255))  # default white
                    
                    # Draw circle for keypoint
                    radius = 6 if score > confidence_threshold else 4
                    cv2.circle(frame, (x, y), radius, color, -1)
                    
                    # Draw keypoint name and confidence
                    if show_labels and score > confidence_threshold:
                        label = f"{kpt_name[:3]} {score:.2f}"
                        cv2.putText(frame, label, (x + 10, y - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Add frame counter
            cv2.putText(frame, f"Frame: {frame_idx}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Person: {person_id}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            out.write(frame)
            frame_idx += 1
            
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx}/{total_frames} frames...")
        
        cap.release()
        out.release()
        
        print(f"✓ Video with keypoints saved: {output_path}")
        print(f"Total frames processed: {frame_idx}")
        
        return output_path


    def compute_elbow_angles(self,
                            person_id: int = 1,
                            confidence_threshold: float = 0.3) -> str:
        """
        Compute right elbow joint angle (shoulder–elbow–wrist) for each frame
        using ViT pose output and the recorded video metadata.

        Assumes:
            - self.vit_output_path points to ViT keypoint CSV
            - self.video_path points to your existing video (e.g., video_arm_person1.mp4)

        Returns:
            str: Path to saved CSV with columns [frame, angle_deg]
        """
        if not self.vit_output_path or not os.path.exists(self.vit_output_path):
            raise RuntimeError("VIT results not found. Run run_vit_processing() first.")

        df = pd.read_csv(self.vit_output_path)
        df_person = df[df["person_id"] == person_id].copy()
        if df_person.empty:
            raise ValueError(f"No keypoint data found for person_id={person_id}")

        # --- Right arm only: (shoulder=6, elbow=8, wrist=10) ---
        shoulder, elbow, wrist = 6, 8, 10
        results = []

        for frame_id in sorted(df_person["frame"].unique()):
            frame_data = df_person[df_person["frame"] == frame_id]

            k1 = frame_data[frame_data["kpt_idx"] == shoulder]
            k2 = frame_data[frame_data["kpt_idx"] == elbow]
            k3 = frame_data[frame_data["kpt_idx"] == wrist]

            if (len(k1) and len(k2) and len(k3) and
                k1.iloc[0]["score"] > confidence_threshold and
                k2.iloc[0]["score"] > confidence_threshold and
                k3.iloc[0]["score"] > confidence_threshold):
                
                s = np.array([k1.iloc[0]["x"], k1.iloc[0]["y"]])
                e = np.array([k2.iloc[0]["x"], k2.iloc[0]["y"]])
                w = np.array([k3.iloc[0]["x"], k3.iloc[0]["y"]])

                v1, v2 = s - e, e - w
                norm_v1, norm_v2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if norm_v1 > 1e-5 and norm_v2 > 1e-5:
                    cos_theta = np.clip(np.dot(v1, v2) / (norm_v1 * norm_v2), -1.0, 1.0)
                    angle_deg = math.degrees(math.acos(cos_theta))
                    # from self.image_folder_path, get the timestamp of the frame
                    timestamp = self.timestamps[frame_id]
                    if self.shift_ms is not None:
                        timestamp += self.shift_ms / 1000
                    results.append({
                        "frame": frame_id,
                        "angle_deg": angle_deg,
                        "timestamp": timestamp
                    })

        if not results:
            raise RuntimeError("No right elbow angles computed — check confidence or data.")

        df_out = pd.DataFrame(results)

        output_path = str(Path(self.image_folder_path).with_name(f"right_elbow_angle_person{person_id}.csv"))
        df_out.to_csv(output_path, index=False)

        print(f"✓ Right elbow angles computed and saved to: {output_path}")
        print(df_out.head())
        return output_path


    def visualize_radar_range_angle_pair(self, 
                       range_angle_pair_selection: Optional[np.ndarray] = None,
                       grouping: Optional[np.ndarray] = None,
                       output_suffix: str = "radar_range_angle_pair",
                       show_labels: bool = True) -> str:
        """
        Create a video with radar range-angle pair visualizations overlaid on frames.
        
        Parameters:
            range_angle_pair_selection (np.ndarray, optional): Array of shape (num_frames, num_dots, 2)
                                                          where last dimension is [range_bin, angle_bin].
                                                          Only angle_bin (index 1) will be used for positioning.
                                                          If None, no points will be drawn.
            grouping (np.ndarray, optional): Array of shape (num_dots,) indicating group membership.
                                            Dots with same group number will have same color but different opacity.
                                            If None, each dot gets a unique color.
            output_suffix (str): Suffix for output filename (default: "radar_range_angle_pair")
            show_labels (bool): Whether to show labels for the points (default: True)
            
        Returns:
            str: Path to output video file
            
        Raises:
            RuntimeError: If video not found
        """
        if self.video_path is None or not os.path.exists(self.video_path):
            raise RuntimeError("Video not found. Run create_video() first.")
        
        # Open input video
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Output path in same directory
        video_dir = Path(self.video_path).parent
        output_path = str(video_dir / f"video_{output_suffix}.mp4")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            raise RuntimeError(f"Failed to create video writer: {output_path}")
        
        # Generate distinct colors for different groups
        def generate_distinct_colors(n):
            """Generate n visually distinct colors"""
            colors = []
            for i in range(n):
                hue = (i * 360 / n) % 360
                # Convert HSV to BGR
                import colorsys
                rgb = colorsys.hsv_to_rgb(hue/360, 1.0, 1.0)
                bgr = (int(rgb[2]*255), int(rgb[1]*255), int(rgb[0]*255))
                colors.append(bgr)
            return colors
        
        # Prepare color and opacity mapping
        dot_colors = []
        dot_opacities = []
        
        if range_angle_pair_selection is not None:
            num_dots = range_angle_pair_selection.shape[1]
            
            if grouping is not None:
                # Validate grouping array
                if len(grouping) != num_dots:
                    raise ValueError(f"Grouping array length ({len(grouping)}) must match number of dots ({num_dots})")
                
                # Get unique groups and assign colors
                unique_groups = np.unique(grouping)
                num_groups = len(unique_groups)
                group_colors = generate_distinct_colors(num_groups)
                
                # Map each group to a color and assign opacity based on order within group
                group_to_color = {group: group_colors[i] for i, group in enumerate(unique_groups)}
                
                # Count dots per group to calculate opacity levels
                group_counts = {}
                for group in grouping:
                    group_counts[group] = group_counts.get(group, 0) + 1
                
                # Track which dot index within each group
                group_dot_index = {}
                
                for dot_idx in range(num_dots):
                    group = grouping[dot_idx]
                    
                    # Assign base color from group
                    dot_colors.append(group_to_color[group])
                    
                    # Calculate opacity: evenly spaced between 0.4 and 1.0 within group
                    if group not in group_dot_index:
                        group_dot_index[group] = 0
                    
                    current_index = group_dot_index[group]
                    total_in_group = group_counts[group]
                    
                    # Opacity from 0.4 (most transparent) to 1.0 (most opaque)
                    if total_in_group == 1:
                        opacity = 1.0
                    else:
                        opacity = 0.4 + (0.6 * current_index / (total_in_group - 1))
                    
                    dot_opacities.append(opacity)
                    group_dot_index[group] += 1
                
                print(f"Using grouping: {num_groups} groups, dots per group: {group_counts}")
            else:
                # No grouping: each dot gets unique color with full opacity
                dot_colors = generate_distinct_colors(num_dots)
                dot_opacities = [1.0] * num_dots
        
        frame_idx = 0
        print(f"Processing video with radar range-angle pairs...")
        
        # Validate input array shape if provided
        if range_angle_pair_selection is not None:
            expected_frames = range_angle_pair_selection.shape[0]
            num_dots = range_angle_pair_selection.shape[1]
            print(f"Input array shape: {range_angle_pair_selection.shape}")
            print(f"Expected frames: {expected_frames}, Dots per frame: {num_dots}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Draw radar range-angle pairs if provided and frame_idx is within bounds
            if (range_angle_pair_selection is not None and 
                frame_idx < range_angle_pair_selection.shape[0]):
                
                # Get pairs for current frame
                frame_pairs = range_angle_pair_selection[frame_idx]  # Shape: (num_dots, 2)
                
                # Create overlay for transparency support
                overlay = frame.copy()
                
                occupied_positions = []  # Track occupied positions for this frame
                
                for dot_idx in range(frame_pairs.shape[0]):
                    range_bin, angle_bin = frame_pairs[dot_idx]
                    
                    # Skip if invalid values (e.g., NaN or negative)
                    if np.isnan(angle_bin) or np.isnan(range_bin):
                        continue
                    
                    # Calculate y position based on angle bin: y = 720/7*(12-anglebin)
                    # y_pixel = int(np.ceil(720 / 7 * (12 - angle_bin)))
                    y_pixel = int(height/2)
                    
                    # x position is middle of frame width
                    # x_pixel = width // 2
                    x_pixel = int((angle_bin-2)*(1280/14))
                    
                    # Check if this position is already occupied
                    while any(abs(x_pixel - occupied_x) < 50 and abs(y_pixel - occupied_y) < 50 
                            for occupied_x, occupied_y in occupied_positions):
                        # x_pixel -= 100  # Move 100 pixels left
                        y_pixel -= 100  # Move 100 pixels bottom
                    
                    # Add this position to occupied list
                    occupied_positions.append((x_pixel, y_pixel))
                    
                    # Only draw if within frame bounds
                    if 0 <= x_pixel < width and 0 <= y_pixel < height:
                        # Get color and opacity for this dot
                        color = dot_colors[dot_idx % len(dot_colors)] if dot_colors else (255, 255, 255)
                        opacity = dot_opacities[dot_idx] if dot_opacities else 1.0
                        
                        # Draw circle for the point on overlay
                        radius = 8
                        cv2.circle(overlay, (x_pixel, y_pixel), radius, color, -1)
                        
                        # Draw border for better visibility
                        cv2.circle(overlay, (x_pixel, y_pixel), radius + 2, (0, 0, 0), 2)
                        
                        # Draw label if requested
                        if show_labels:
                            group_label = f"G{grouping[dot_idx]}" if grouping is not None else ""
                            label = f"{group_label}D{dot_idx} R{range_bin:.1f}A{angle_bin:.1f}"
                            # Position label to avoid overlapping with circle
                            label_x = x_pixel + 15
                            label_y = y_pixel - 15
                            
                            # Draw label background for better readability
                            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            cv2.rectangle(overlay, (label_x - 2, label_y - label_h - 2), 
                                        (label_x + label_w + 2, label_y + 2), (0, 0, 0), -1)
                            
                            # Draw label text
                            cv2.putText(overlay, label, (label_x, label_y), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                # Blend overlay with original frame using opacity
                # For simplicity, we'll use a weighted blend approach
                # Note: This applies a global opacity; for per-dot opacity, we'd need to draw each dot separately
                # Here's a simpler approach: blend the entire overlay
                if range_angle_pair_selection is not None:
                    # Average opacity for the frame (or you can draw dots one by one with individual blending)
                    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
            # Add frame counter and info
            cv2.putText(frame, f"Frame: {frame_idx}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if range_angle_pair_selection is not None:
                cv2.putText(frame, f"Data frames: {range_angle_pair_selection.shape[0]}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            out.write(frame)
            frame_idx += 1
            
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx}/{total_frames} frames...")
        
        cap.release()
        out.release()
        
        print(f"✓ Video with radar range-angle pairs saved: {output_path}")
        print(f"Total frames processed: {frame_idx}")
        if range_angle_pair_selection is not None:
            print(f"Data array shape: {range_angle_pair_selection.shape}")
        if grouping is not None:
            print(f"Grouping: {grouping}")
        
        return output_path

    def get_keypoint_trajectory(self,
                               person_id: int = 1,
                               keypoint_index: Optional[int] = None,
                               keypoint_name: Optional[str] = None) -> np.ndarray:
        """
        Get the (x, y) trajectory of a single keypoint across all frames.
        
        Parameters:
            person_id (int): ID of person (default: 1)
            keypoint_index (int, optional): Index of keypoint (e.g., 9 for left_wrist)
            keypoint_name (str, optional): Name of keypoint (e.g., 'left_wrist')
                                          If both provided, index takes priority
        
        Returns:
            np.ndarray: Array of shape (n_frames, 3) containing [x, y, score] for each frame
                       Missing frames will have NaN values
        
        Raises:
            ValueError: If neither index nor name is provided
            RuntimeError: If VIT processing hasn't been run yet
        """
        if keypoint_index is None and keypoint_name is None:
            raise ValueError("Must provide either keypoint_index or keypoint_name")
        
        if self.vit_output_path is None or not os.path.exists(self.vit_output_path):
            raise RuntimeError("VIT results not found. Run run_vit_processing() first.")
        
        # Load and filter data
        df = pd.read_csv(self.vit_output_path)
        if person_id == -1:
            # only pick the first person if there is multipule people at single frame
            df_person = df[df['frame'].isin(df['frame'].unique())].copy()
        else:
            df_person = df[df['person_id'] == person_id]

        
        # Filter by keypoint
        if keypoint_index is not None:
            df_kpt = df_person[df_person['kpt_idx'] == keypoint_index]
            kpt_label = f"index {keypoint_index}"
        else:
            df_kpt = df_person[df_person['kpt_name'] == keypoint_name]
            kpt_label = f"name '{keypoint_name}'"
        
        if len(df_kpt) == 0:
            print(f"Warning: No data found for person {person_id}, keypoint {kpt_label}")
            return np.array([])
        
        # Get max frame to create full trajectory array
        max_frame = df_kpt['frame'].max()
        n_frames = max_frame + 1
        
        # Initialize trajectory array with NaN
        trajectory = np.full((n_frames, 3), np.nan)
        
        # Fill in available data
        for _, row in df_kpt.iterrows():
            frame_idx = int(row['frame'])
            trajectory[frame_idx] = [row['x'], row['y'], row['score']]
        
        kpt_name_actual = df_kpt.iloc[0]['kpt_name']
        print(f"Extracted trajectory for person {person_id}, {kpt_name_actual}")
        print(f"Shape: {trajectory.shape}, Valid frames: {np.sum(~np.isnan(trajectory[:, 0]))}")
        
        return trajectory


# Example usage
if __name__ == "__main__":
    # Initialize and load data
    reader = CameraReader("path/to/camera/frames")
    reader.load_data()
    
    # Create video
    video_path = reader.create_video(overwrite=False)
    
    # Run ViT processing (optional)
    reader.run_vit_processing()
    
    # Access individual frames
    first_frame = reader.get_frame(0)
    print(f"First frame shape: {first_frame.shape}")