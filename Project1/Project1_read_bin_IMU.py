import struct
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import datetime
from pathlib import Path

class IMUBinaryReader:
    def __init__(self, binary_file_path):
        """
        Initialize IMU Binary Reader
        
        Args:
            binary_file_path: Path to the .bin file
        """
        self.binary_file_path = binary_file_path
        self.header = {}
        self.imu_data = {
            'timestamps': [],
            'imu0': {'ax': [], 'ay': [], 'az': []},
            'imu1': {'ax': [], 'ay': [], 'az': []},
            'imu2': {'ax': [], 'ay': [], 'az': []}
        }
        self.packet_count = 0
        self.fs = None
        
    def read_header(self, file_handle):
        header_fmt = '<I I d I I I'  # 28 bytes
        header_size = struct.calcsize(header_fmt)
        header_data = file_handle.read(header_size)
        if len(header_data) < header_size:
            raise ValueError(f"Invalid file: header too short ({len(header_data)}<{header_size})")

        magic, version, start_time, num_imus, packet_size, sampling_rate = struct.unpack(header_fmt, header_data)
        if magic != 0xDEADBEEF:
            raise ValueError(f"Invalid file: wrong magic number 0x{magic:08X}")

        self.header = {
            'magic': magic,
            'version': version,
            'start_time': start_time,
            'num_imus': num_imus,
            'packet_size': packet_size,
            'sampling_rate': sampling_rate
        }
        return True
    
    def read_binary_file(self):
        """Read and parse the entire binary file"""
        print(f"[INFO] Reading binary file: {self.binary_file_path}")
        
        if not os.path.exists(self.binary_file_path):
            raise FileNotFoundError(f"Binary file not found: {self.binary_file_path}")
        
        with open(self.binary_file_path, 'rb') as f:
            # Read header
            self.read_header(f)
            
            # Read data packets
            packet_size = self.header['packet_size']
            
            while True:
                packet_data = f.read(packet_size)
                if len(packet_data) < packet_size:
                    break  # End of file
                
                # Parse packet
                if self._parse_packet(packet_data):
                    self.packet_count += 1
                    
                    # Progress indicator
                    if self.packet_count % 1000 == 0:
                        print(f"\r[INFO] Read {self.packet_count} packets...", end='', flush=True)
        
        print(f"\n[INFO] Successfully read {self.packet_count} packets")
        
        # Convert lists to numpy arrays for easier processing
        self._convert_to_numpy_arrays()
        
        return True
    
    def _parse_packet(self, packet_data):
        """Parse a single packet and extract IMU data"""
        try:
            # Check packet header
            if packet_data[0] != 0xAA or packet_data[1] != 0x55:
                return False
            
            # Extract data portion (skip 2-byte header)
            data_portion = packet_data[2:]
            
            # Unpack as floats (little-endian)
            # Format: timestamp + 9 float values (3 IMUs × 3 axes each)
            values = struct.unpack('<10f', data_portion)
            
            # Extract values
            timestamp = values[0]
            imu0_data = values[1:4]  # ax, ay, az for IMU0
            imu1_data = values[4:7]  # ax, ay, az for IMU1
            imu2_data = values[7:10] # ax, ay, az for IMU2
            
            # Store data
            self.imu_data['timestamps'].append(timestamp)
            
            self.imu_data['imu0']['ax'].append(imu0_data[0])
            self.imu_data['imu0']['ay'].append(imu0_data[1])
            self.imu_data['imu0']['az'].append(imu0_data[2])
            
            self.imu_data['imu1']['ax'].append(imu1_data[0])
            self.imu_data['imu1']['ay'].append(imu1_data[1])
            self.imu_data['imu1']['az'].append(imu1_data[2])
            
            self.imu_data['imu2']['ax'].append(imu2_data[0])
            self.imu_data['imu2']['ay'].append(imu2_data[1])
            self.imu_data['imu2']['az'].append(imu2_data[2])
            
            return True
            
        except struct.error as e:
            print(f"[WARNING] Packet parsing error: {e}")
            return False
    
    def _convert_to_numpy_arrays(self):
        """Convert lists to numpy arrays for efficient processing"""
        self.imu_data['timestamps'] = np.array(self.imu_data['timestamps'])
        
        for imu_name in ['imu0', 'imu1', 'imu2']:
            for axis in ['ax', 'ay', 'az']:
                self.imu_data[imu_name][axis] = np.array(self.imu_data[imu_name][axis])
        
        self.fs = len(self.imu_data["timestamps"])/(self.imu_data["timestamps"][-1]-self.imu_data["timestamps"][0])*1000 # ms to s

    def calculate_statistics(self):
        """Calculate and display statistics"""
        if self.packet_count == 0:
            print("[WARNING] No data to analyze")
            return
        
        timestamps = self.imu_data['timestamps']
        duration = timestamps[-1] - timestamps[0]
        actual_sample_rate = self.packet_count / duration if duration > 0 else 0
        
        print(f"\n[INFO] Data Statistics:")
        print(f"  Total samples: {self.packet_count}")
        print(f"  Duration: {duration:.2f} seconds")
        print(f"  Actual sampling rate: {actual_sample_rate:.1f} Hz")
        print(f"  Expected sampling rate: {self.header.get('sampling_rate', 'Unknown')} Hz")
        
        # Calculate statistics for each IMU
        for imu_idx, imu_name in enumerate(['imu0', 'imu1', 'imu2']):
            print(f"\n  IMU {imu_idx} Statistics:")
            for axis in ['ax', 'ay', 'az']:
                data = self.imu_data[imu_name][axis]
                print(f"    {axis.upper()}: mean={np.mean(data):.3f}, std={np.std(data):.3f}, "
                      f"min={np.min(data):.3f}, max={np.max(data):.3f}")
    
    def plot_data(self, save_plots=False, output_dir=None):
        """Generate plots for all IMU data"""
        if self.packet_count == 0:
            print("[WARNING] No data to plot")
            return
        
        print("[INFO] Generating plots...")
        
        # Create time axis (convert to relative time in seconds)
        timestamps = self.imu_data['timestamps']
        time_axis = timestamps - timestamps[0]
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle('IMU Accelerometer Data', fontsize=16)
        
        colors = ['red', 'green', 'blue']
        axis_names = ['X', 'Y', 'Z']
        
        for imu_idx, imu_name in enumerate(['imu0', 'imu1', 'imu2']):
            for axis_idx, axis in enumerate(['ax', 'ay', 'az']):
                ax = axes[imu_idx, axis_idx]
                
                # Plot data
                ax.plot(time_axis, self.imu_data[imu_name][axis], 
                       color=colors[axis_idx], linewidth=0.5, alpha=0.8)
                
                # Customize plot
                ax.set_title(f'IMU {imu_idx} - {axis_names[axis_idx]} Axis')
                ax.set_xlabel('Time (seconds)')
                ax.set_ylabel('Acceleration')
                ax.grid(True, alpha=0.3)
                
                # Add statistics text
                data = self.imu_data[imu_name][axis]
                stats_text = f'μ={np.mean(data):.2f}\nσ={np.std(data):.2f}'
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                       verticalalignment='top', fontsize=8,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        # Save or show plot
        if save_plots:
            if output_dir is None:
                output_dir = os.path.dirname(self.binary_file_path)
            
            base_name = os.path.splitext(os.path.basename(self.binary_file_path))[0]
            plot_filename = os.path.join(output_dir, f"{base_name}_plots.png")
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            print(f"[INFO] Plot saved to: {plot_filename}")
        
        plt.show()
        
        # Create summary plot (all IMUs on same axes)
        self._create_summary_plot(time_axis, save_plots, output_dir)
    
    def _create_summary_plot(self, time_axis, save_plots, output_dir):
        """Create a summary plot with all IMUs on the same axes"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('IMU Accelerometer Data - All IMUs Comparison', fontsize=16)
        
        colors = ['red', 'green', 'blue']
        imu_labels = ['IMU 0', 'IMU 1', 'IMU 2']
        axis_names = ['X Axis', 'Y Axis', 'Z Axis']
        axis_keys = ['ax', 'ay', 'az']
        
        for axis_idx, (axis_name, axis_key) in enumerate(zip(axis_names, axis_keys)):
            ax = axes[axis_idx]
            
            # Plot all IMUs on the same axis
            for imu_idx, imu_name in enumerate(['imu0', 'imu1', 'imu2']):
                ax.plot(time_axis, self.imu_data[imu_name][axis_key], 
                       color=colors[imu_idx], linewidth=0.7, alpha=0.8,
                       label=imu_labels[imu_idx])
            
            ax.set_title(f'Accelerometer {axis_name}')
            ax.set_xlabel('Time (seconds)')
            ax.set_ylabel('Acceleration')
            ax.grid(True, alpha=0.3)
            ax.legend()
        
        plt.tight_layout()
        
        if save_plots:
            if output_dir is None:
                output_dir = os.path.dirname(self.binary_file_path)
            
            base_name = os.path.splitext(os.path.basename(self.binary_file_path))[0]
            plot_filename = os.path.join(output_dir, f"{base_name}_summary.png")
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            print(f"[INFO] Summary plot saved to: {plot_filename}")
        
        plt.show()
    
    def export_to_csv(self, output_path=None):
        """Export data to CSV format"""
        if self.packet_count == 0:
            print("[WARNING] No data to export")
            return
        
        if output_path is None:
            base_name = os.path.splitext(self.binary_file_path)[0]
            output_path = f"{base_name}.csv"
        
        print(f"[INFO] Exporting data to CSV: {output_path}")
        
        # Prepare data for CSV
        timestamps = self.imu_data['timestamps']
        relative_time = timestamps - timestamps[0]
        
        # Create header
        header = "timestamp,relative_time,"
        header += "imu0_ax,imu0_ay,imu0_az,"
        header += "imu1_ax,imu1_ay,imu1_az,"
        header += "imu2_ax,imu2_ay,imu2_az"
        
        # Write CSV file
        with open(output_path, 'w') as f:
            f.write(header + '\n')
            
            for i in range(self.packet_count):
                row = f"{timestamps[i]:.6f},{relative_time[i]:.6f},"
                row += f"{self.imu_data['imu0']['ax'][i]:.6f},"
                row += f"{self.imu_data['imu0']['ay'][i]:.6f},"
                row += f"{self.imu_data['imu0']['az'][i]:.6f},"
                row += f"{self.imu_data['imu1']['ax'][i]:.6f},"
                row += f"{self.imu_data['imu1']['ay'][i]:.6f},"
                row += f"{self.imu_data['imu1']['az'][i]:.6f},"
                row += f"{self.imu_data['imu2']['ax'][i]:.6f},"
                row += f"{self.imu_data['imu2']['ay'][i]:.6f},"
                row += f"{self.imu_data['imu2']['az'][i]:.6f}"
                f.write(row + '\n')
        
        print(f"[INFO] CSV export completed: {output_path}")

def parse_arguments():
    """Parse command line arguments"""
    if len(sys.argv) < 2:
        print("Usage: python read_bin_IMU.py <binary_file_path> [options]")
        print("  binary_file_path: Path to the .bin file to read")
        print("\nOptions:")
        print("  --save-plots: Save plots as PNG files")
        print("  --export-csv: Export data to CSV format")
        print("  --no-plot: Skip plotting (useful for batch processing)")
        print("\nExamples:")
        print("  python read_bin_IMU.py data/IMU_capture_20241215_143022.bin")
        print("  python read_bin_IMU.py data/IMU_capture_20241215_143022.bin --save-plots --export-csv")
        sys.exit(1)
    
    binary_file_path = sys.argv[1]
    save_plots = '--save-plots' in sys.argv
    export_csv = '--export-csv' in sys.argv
    no_plot = '--no-plot' in sys.argv
    
    return binary_file_path, save_plots, export_csv, no_plot

def main():
    """Main function for standalone execution"""
    # Parse command line arguments
    binary_file_path, save_plots, export_csv, no_plot = parse_arguments()
    
    try:
        print("IMU Binary Reader")
        print("=================")
        print(f"Input file: {binary_file_path}")
        print()
        
        # Create reader and process file
        reader = IMUBinaryReader(binary_file_path)
        reader.read_binary_file()
        
        # Calculate and display statistics
        reader.calculate_statistics()
        
        # Export to CSV if requested
        if export_csv:
            reader.export_to_csv()
        
        # Generate plots if requested
        if not no_plot:
            reader.plot_data(save_plots=save_plots)
        
        print("\n[INFO] Processing completed successfully!")
        
    except Exception as e:
        print(f"[ERROR] Processing failed: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
    # python read_bin_IMU.py data/IMU_capture_20250902_223806.bin