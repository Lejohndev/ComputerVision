import cv2
import numpy as np
from traffic_detector import TrafficViolationDetector
from config import Config
import os
import json
import time
import torch
from datetime import datetime

class VideoProcessor:
    def __init__(self):
        self.config = Config()
        self.detector = TrafficViolationDetector()
        self.violation_log = []
        
    def process_video(self, input_path, output_path=None):
        """Process video file for traffic violations with progress logging"""
        import time
        import numpy as np
        from datetime import datetime
        import torch
        import cv2
        import os

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")
        
        if output_path is None:
            output_path = self.config.OUTPUT_VIDEO_PATH
        
        # Open input video
        cap = cv2.VideoCapture(input_path)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        except Exception:
            pass
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {input_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sync detector FPS
        try:
            self.detector.config.FPS = fps
        except Exception:
            pass

        print(f"Processing video: {os.path.basename(input_path)}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")

        # Setup output writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_number = 0
        start_time = time.time()
        fps_log = []

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_number += 1
                t_frame = time.time()

                # Process frame
                tracked_vehicles, violations = self.detector.process_frame(frame, frame_number)
                annotated_frame = self.detector.draw_annotations(frame, tracked_vehicles, violations)

                # --- FPS tracking ---
                elapsed = time.time() - t_frame
                fps_current = 1.0 / elapsed if elapsed > 0 else 0.0
                fps_log.append(fps_current)
                if len(fps_log) > 50:
                    fps_log.pop(0)
                avg_fps = float(np.mean(fps_log))

                # Write annotated frame
                out.write(annotated_frame)

                # Log violations
                for violation in violations:
                    self.violation_log.append({
                        'frame': frame_number,
                        'timestamp': datetime.now().isoformat(),
                        'violation': violation
                    })

                # --- Progress logging mỗi 50 frames ---
                if frame_number % 50 == 0 or frame_number == total_frames:
                    progress = (frame_number / max(total_frames, 1)) * 100.0
                    elapsed_total = time.time() - start_time
                    avg_fps_overall = frame_number / max(elapsed_total, 0.001)
                    print(f"📊 Progress: {progress:.1f}% ({frame_number}/{total_frames}) | Avg FPS: {avg_fps_overall:.1f}")

        except KeyboardInterrupt:
            print("\n⛔ Processing interrupted by user.")

        except KeyboardInterrupt:
            print("\n⛔ Processing interrupted by user.")
        
        finally:
            # Cleanup
            cap.release()
            out.release()
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print("🧹 GPU cache cleared after processing video.")

            # Optional report
            if hasattr(self, "generate_report"):
                try:
                    self.generate_report()
                except Exception as e:
                    print(f"Error generating report: {e}")

            total_time = time.time() - start_time
            print(f"\nProcessing completed in {total_time:.2f} seconds")
            print(f"Output video saved to: {output_path}")
            print(f"Total violations detected: {len(self.violation_log)}")

        return output_path

    def generate_report(self):
        """Generate violation report"""
        if not self.violation_log:
            print("No violations detected")
            return
            # In danh sách biển số duy nhất

        # Thêm plate_number vào violations nếu có
        plates = set()
        for log_entry in self.violation_log:
            violation = log_entry['violation']
            plate = violation.get('plate_number')
            if plate and plate not in plates:
                print(f"  Violation with plate: {plate}")
                plates.add(plate)
        # Count violations by type
        violation_counts = {}
        for log_entry in self.violation_log:
            violation_type = log_entry['violation']['type']
            violation_counts[violation_type] = violation_counts.get(violation_type, 0) + 1
        
        print("\n" + "="*50)
        print("TRAFFIC VIOLATION REPORT")
        print("="*50)
        print(f"Total violations: {len(self.violation_log)}")
        print("\nViolation breakdown:")
        
        for violation_type, count in violation_counts.items():
            description = self.config.VIOLATION_TYPES.get(violation_type, violation_type)
            print(f"  {description}: {count}")
        
        # Save detailed report to JSON
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'total_violations': len(self.violation_log),
            'violation_counts': violation_counts,
            'violations': self.violation_log
        }
        
        report_file = f"violation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        print(f"\nDetailed report saved to: {report_file}")
    
    def process_realtime(self, camera_index=0):
        """Process real-time video from camera"""
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open camera {camera_index}")
        
        print("Starting real-time traffic violation detection...")
        print("Press 'q' to quit, 's' to save screenshot")
        
        frame_number = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                tracked_vehicles, violations = self.detector.process_frame(frame, frame_number)
                
                # Draw annotations
                annotated_frame = self.detector.draw_annotations(frame, tracked_vehicles, violations)
                
                # Display frame
                cv2.imshow('Real-time Traffic Violation Detection', annotated_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_name = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(screenshot_name, annotated_frame)
                    print(f"Screenshot saved: {screenshot_name}")
                
                frame_number += 1
                
        except KeyboardInterrupt:
            print("\nReal-time processing stopped")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def batch_process(self, input_folder, output_folder=None):
        """Process multiple videos in a folder"""
        if not os.path.exists(input_folder):
            raise FileNotFoundError(f"Input folder not found: {input_folder}")
        
        if output_folder is None:
            output_folder = os.path.join(input_folder, "processed")
        
        os.makedirs(output_folder, exist_ok=True)
        
        # Find all video files
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv']
        video_files = []
        
        for file in os.listdir(input_folder):
            if any(file.lower().endswith(ext) for ext in video_extensions):
                video_files.append(file)
        
        if not video_files:
            print(f"No video files found in {input_folder}")
            return
        
        print(f"Found {len(video_files)} video files to process")
        
        for i, video_file in enumerate(video_files, 1):
            input_path = os.path.join(input_folder, video_file)
            output_filename = f"processed_{video_file}"
            output_path = os.path.join(output_folder, output_filename)
            
            print(f"\nProcessing {i}/{len(video_files)}: {video_file}")
            
            try:
                self.process_video(input_path, output_path)
            except Exception as e:
                print(f"Error processing {video_file}: {str(e)}")
                continue
        
        print(f"\nBatch processing completed. Output saved to: {output_folder}")

