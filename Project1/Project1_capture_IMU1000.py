import time
import threading
import queue
import serial
import struct
import numpy as np
import os
import datetime
import sys
from collections import deque

class IMU1000Capturer:
    def __init__(self, 
                 port="COM40",
                 baudrate=1000000,
                 output_folder="imu_captures",
                 recording_time=None):
        """
        Initialize IMU1000Capturer for binary data storage
        
        Args:
            port: Serial port for IMU connection
            baudrate: Serial communication baudrate
            base_dir: Base directory for saving data
            output_folder: Subfolder name for organizing captures
            recording_time: Duration to record in seconds (None for continuous)
        """
        self.port = port
        self.baudrate = baudrate
        self.output_folder = output_folder
        self.recording_time = recording_time
        
        # Serial connection
        self.ser = None
        self.packet_size = 4 * 3 * 3 + 4 + 2  # 3 IMUs * 3 axes * 4 bytes + timestamp + header
        
        # Threading and async controls
        self.running = False
        self.data_queue = queue.Queue()
        self.save_thread = None
        self.read_thread = None
        
        # File management
        self.start_time = None
        self.current_filename = None
        self.full_output_path = None
        self.binary_file = None
        
        # Statistics
        self.packets_received = 0
        self.packets_saved = 0
        self.data_lock = threading.Lock()

    def _connect_serial(self):
        """Establish serial connection"""
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=1)
            print(f"[INFO] Successfully connected to {self.port}")
            return True
        except serial.SerialException as e:
            print(f"[ERROR] Could not open serial port {self.port}: {e}")
            return False

    def _create_output_file(self):
        """Create output directory and binary file with timestamp-based filename"""
        self.start_time = time.time()
        now = datetime.datetime.now()
        ts_base = now.strftime("%Y%m%d_%H%M%S")
        ms = now.microsecond // 1000
        self.current_filename = f"IMU_capture_{ts_base}{ms:03d}.bin"
        
        # Create directory
        self.full_output_path = self.output_folder
        os.makedirs(self.full_output_path, exist_ok=True)
        
        # Create binary file
        binary_filepath = os.path.join(self.full_output_path, self.current_filename)
        self.binary_file = open(binary_filepath, "ab")
        
        # Write header information
        self._write_file_header()
        
        print(f"[INFO] Binary file created: {binary_filepath}")

    def _write_file_header(self):
        """Write header information to binary file"""
        # Header format: 
        # - Magic number (4 bytes): 0xDEADBEEF
        # - Version (4 bytes): 1
        # - Start timestamp (8 bytes, double)
        # - Number of IMUs (4 bytes): 3
        # - Packet size (4 bytes)
        # - Sampling rate estimate (4 bytes): 1000 Hz
        
        header = struct.pack('<I I d I I I', 
                           0xDEADBEEF,      # Magic number
                           1,               # Version
                           self.start_time, # Start timestamp
                           3,               # Number of IMUs
                           self.packet_size,# Packet size
                           1000)            # Expected sampling rate
        
        self.binary_file.write(header)
        self.binary_file.flush()

    def _read_data_thread(self):
        """Thread function to continuously read data from serial port"""
        raw_buffer = bytearray()
        capture_start = time.time()
        pkt_cnt = 0
        
        while self.running:
            try:
                # Check if recording time limit is reached
                if self.recording_time is not None:
                    elapsed_time = time.time() - capture_start
                    if elapsed_time >= self.recording_time:
                        print(f"[INFO] Total samples: {pkt_cnt}, sample rate: {pkt_cnt/elapsed_time:.1f} Hz")
                        print(f"[INFO] Recording time limit ({self.recording_time}s) reached")
                        self.running = False
                        break
                
                # Read data from serial port
                r_amount = 1
                data_chunk = self.ser.read(self.packet_size * r_amount)  # Read multiple packets at once DO NOT WHICH WOULD MAKE THE WRITER WRITING SLOWER SLOWING THE REALTIME
                pkt_cnt += r_amount
                if data_chunk:
                    raw_buffer.extend(data_chunk)
                    
                    # Process complete packets
                    self._process_raw_buffer(raw_buffer)
                    
            except Exception as e:
                print(f"[ERROR] Data reading error: {e}")
                break

    # def _process_raw_buffer(self, raw_buffer):
    #     """Process raw buffer to extract IMU packets"""
    #     i = 0
    #     processed_packets = []
        
    #     while i <= len(raw_buffer) - self.packet_size:
    #         if raw_buffer[i] == 0xAA and raw_buffer[i+1] == 0x55:
    #             # Extract complete packet including header
    #             packet_data = raw_buffer[i:i+self.packet_size]
    #             if len(packet_data) == self.packet_size:
    #                 processed_packets.append(bytes(packet_data))
    #                 with self.data_lock:
    #                     self.packets_received += 1
    #             i += self.packet_size
    #         else:
    #             i += 1
        
    #     # Remove processed data from buffer
    #     if processed_packets:
    #         last_packet_end = i
    #         del raw_buffer[:last_packet_end]
            
    #         # Queue processed packets for async saving
    #         for packet in processed_packets:
    #             self.data_queue.put(packet)

    # _process_raw when one is ready immediately put it in the queue
    def _process_raw_buffer(self, raw_buffer: bytearray):
        """Incrementally extract complete IMU packets from raw_buffer.

        Queues each packet immediately when complete, and trims the buffer
        to keep memory usage low. Robust to header splits across reads.
        """
        # We’ll search for 0xAA 0x55, then check if a full packet follows.
        HEADER = b'\xAA\x55'

        while True:
            # Find next candidate header from the beginning
            j = raw_buffer.find(HEADER)
            if j == -1:
                # No header in buffer. Keep at most one trailing 0xAA in case
                # the header is split across reads (... 0xAA | 0x55 ...).
                if raw_buffer:
                    if raw_buffer[-1] == 0xAA:
                        # keep last byte; drop the rest
                        del raw_buffer[:-1]
                    else:
                        raw_buffer.clear()
                break

            # If we found a header but don't yet have an entire packet, stop now.
            # (Leave the header in the buffer for the next read.)
            if len(raw_buffer) - j < self.packet_size:
                # Discard any noise before the header to avoid growth
                if j > 0:
                    del raw_buffer[:j]
                break

            # We have at least one full packet after the header position.
            start = j
            end = j + self.packet_size
            packet = bytes(raw_buffer[start:end])

            # Sanity check: header bytes should match (already ensured by find)
            # If you want an extra guard, uncomment:
            # if packet[0] != 0xAA or packet[1] != 0x55:
            #     # Skip this byte and continue searching (rare)
            #     del raw_buffer[:j+1]
            #     continue

            # Immediately queue the complete packet
            self.data_queue.put(packet)
            with self.data_lock:
                self.packets_received += 1

            # Remove the processed bytes (up to end of this packet) and continue
            del raw_buffer[:end]
            # Loop continues to look for the next header in the trimmed buffer


    def _save_data_thread(self):
        pkts_since_flush = 0
        """Thread function to asynchronously save binary data to file"""
        while self.running or not self.data_queue.empty():
            try:
                # Get packet from queue (with timeout)
                try:
                    packet_data = self.data_queue.get(timeout=1.0)
                    
                    # Write raw packet data directly to binary file
                    self.binary_file.write(packet_data)
                    # ----------------------------------------------
                    # Flush periodically to ensure data is written
                    freq_flush = 10 # Flush every xx packets
                    # ----------------------------------------------
                    pkts_since_flush += 1
                    if pkts_since_flush >= freq_flush:
                        self.binary_file.flush()
                        pkts_since_flush = 0
                    
                    with self.data_lock:
                        self.packets_saved += 1
                        
                        # # Periodic status update
                        # if self.packets_saved % 1000 == 0:
                        #     print(f"[INFO] Saved {self.packets_saved} packets")
                    
                    self.data_queue.task_done()
                    
                except queue.Empty:
                    # Flush file periodically even if no new data
                    if self.binary_file:
                        self.binary_file.flush()
                    
            except Exception as e:
                print(f"[ERROR] Save thread error: {e}")

    def start_capture(self):
        """Start the IMU data capture process"""
        if self.running:
            print("[WARNING] Capture is already running")
            return False
            
        # Connect to serial port
        if not self._connect_serial():
            return False
        
        # Clear serial buffers
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        
        # Reset counters
        with self.data_lock:
            self.packets_received = 0
            self.packets_saved = 0
        
        # Start capture
        self.running = True

        # Create output file
        self._create_output_file()
        
        # Start threads
        self.read_thread = threading.Thread(target=self._read_data_thread, daemon=True)
        self.save_thread = threading.Thread(target=self._save_data_thread, daemon=True)
        
        self.read_thread.start()
        self.save_thread.start()
        
        start_time_str = datetime.datetime.fromtimestamp(self.start_time).strftime('%Y-%m-%d %H:%M:%S')
        print(f"[INFO] IMU capture started at {start_time_str}")
        print(f"[INFO] Binary data will be saved to: {os.path.join(self.full_output_path, self.current_filename)}")
        
        return True

    def stop_capture(self):
        """Stop the IMU data capture process"""
        if not self.running:
            return
            
        print("[INFO] Stopping capture...")
        self.running = False
        
        # Wait for threads to finish
        if self.read_thread and self.read_thread.is_alive():
            self.read_thread.join(timeout=5)
            
        if self.save_thread and self.save_thread.is_alive():
            self.save_thread.join(timeout=10)
        
        # Close binary file
        if self.binary_file:
            self.binary_file.flush()
            self.binary_file.close()
            
        # Close serial connection
        if self.ser and self.ser.is_open:
            self.ser.close()
            
        end_time_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"[INFO] IMU capture stopped at {end_time_str}")
        
        with self.data_lock:
            print(f"[INFO] Total packets received: {self.packets_received}")
            print(f"[INFO] Total packets saved: {self.packets_saved}")
        
        print(f"[INFO] Binary data saved to: {os.path.join(self.full_output_path, self.current_filename)}")

    def get_status(self):
        """Get current capture status"""
        with self.data_lock:
            status = {
                'running': self.running,
                'port': self.port,
                'output_file': os.path.join(self.full_output_path, self.current_filename) if self.current_filename else None,
                'queue_size': self.data_queue.qsize() if hasattr(self, 'data_queue') else 0,
                'packets_received': self.packets_received,
                'packets_saved': self.packets_saved
            }
        return status

def parse_arguments():
    """Parse command line arguments"""
    if len(sys.argv) < 2:
        print("Usage: python IMU1000capturer.py <output_folder> [recording_time_seconds]")
        print("  output_folder: Name of the folder to save data")
        print("  recording_time_seconds: Duration to record (optional, default: continuous)")
        print("\nExamples:")
        print("  python IMU1000capturer.py test_session")
        print("  python IMU1000capturer.py experiment_1 60")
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
    
    return output_folder, recording_time

def main():
    """Main function for standalone execution"""
    # Parse command line arguments
    output_folder, recording_time = parse_arguments()
    
    # Configuration
    capturer = IMU1000Capturer(
        port="COM40",  # Adjust as needed
        output_folder=output_folder,
        recording_time=recording_time
    )
    
    try:
        print("IMU1000 Capturer (Binary Mode)")
        print("==============================")
        print(f"Output folder: {output_folder}")
        if recording_time:
            print(f"Recording time: {recording_time} seconds")
        else:
            print("Recording time: Continuous (until stopped)")
        print()
                
        if capturer.start_capture():
            if recording_time:
                print(f"\nCapture is running for {recording_time} seconds...")
                print("Press Ctrl+C to stop early")
                
                # Wait for the specified duration or manual stop
                start_time = time.time()
                try:
                    while capturer.running and (time.time() - start_time) < recording_time:
                        time.sleep(1)
                        elapsed = time.time() - start_time
                except KeyboardInterrupt:
                    print("\nInterrupt received...")
                
                print()  # New line after the progress display
            else:
                print("\nCapture is running continuously. Commands:")
                print("  'status' - Show current status")
                print("  'stop' or 'quit' - Stop capture and exit")
                
                while capturer.running:
                    try:
                        command = input().strip().lower()
                        if command in ['stop', 'quit', 'exit']:
                            break
                        elif command == 'status':
                            status = capturer.get_status()
                            print(f"Status: {'Running' if status['running'] else 'Stopped'}")
                            print(f"Queue size: {status['queue_size']}")
                            print(f"Packets received: {status['packets_received']}")
                            print(f"Packets saved: {status['packets_saved']}")
                            print(f"Output file: {status['output_file']}")
                    except KeyboardInterrupt:
                        break
                    except EOFError:
                        break
        
    except KeyboardInterrupt:
        print("\nInterrupt received...")
    finally:
        capturer.stop_capture()
        print("Program ended.")

if __name__ == '__main__':
    main()
    # python data/capture_IMU1000.py quick_test 10