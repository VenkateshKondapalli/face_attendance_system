"""
Face Recognition System Module - FIXED VERSION
Handles real-time face recognition and attendance marking
WITH PROPER FRAME FORMAT HANDLING
"""

import cv2
import face_recognition
import numpy as np
from src.utils import (
    load_encodings, enhance_image, draw_face_box, 
    log_event, is_good_lighting, validate_face_size, show_message
)
from src.attendance_manager import AttendanceManager
from src.anti_spoofing import AntiSpoofing


class FaceRecognitionSystem:
    def __init__(self, use_anti_spoofing=True):
        """
        Initialize face recognition system
        
        Args:
            use_anti_spoofing (bool): Whether to enable anti-spoofing checks
        """
        self.known_encodings = load_encodings()
        self.known_names = list(self.known_encodings.keys())
        self.spoof_check_interval = 15
        if len(self.known_names) == 0:
            log_event("No registered faces found. Please register users first.", "WARNING")
        else:
            log_event(f"Loaded {len(self.known_names)} registered faces")
        
        self.attendance_manager = AttendanceManager()
        self.use_anti_spoofing = use_anti_spoofing
        
        if use_anti_spoofing:
            self.anti_spoof = AntiSpoofing()
            log_event("Anti-spoofing enabled")
        else:
            self.anti_spoof = None
            log_event("Anti-spoofing disabled")
        
        # Recognition settings
        self.tolerance = 0.6
        self.process_every_n_frames = 3
        self.frame_count = 0
        
        # Cooldown to prevent multiple marks
        self.last_recognition = {}
        self.cooldown_seconds = 10
    
    def ensure_valid_frame(self, frame):
        """
        Ensure frame is in proper format for face_recognition
        Fixes the "Unsupported image type" error
        """
        if frame is None or frame.size == 0:
            return None
        
        if not isinstance(frame, np.ndarray):
            return None
        
        if frame.ndim != 3 or frame.shape[2] != 3:
            return None
        
        # Force uint8 type
        if frame.dtype != np.uint8:
            if frame.max() > 255:
                frame = (frame / frame.max() * 255).astype(np.uint8)
            else:
                frame = frame.astype(np.uint8)
        
        # Ensure contiguous array
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        
        return frame
    
    def recognize_face(self, face_encoding):
        """
        Recognize a face from encoding
        
        Args:
            face_encoding: 128-dimensional face encoding
            
        Returns:
            tuple: (name, confidence) or (None, None) if no match
        """
        if len(self.known_names) == 0:
            return None, None
        
        # Compare with all known faces
        matches = face_recognition.compare_faces(
            list(self.known_encodings.values()), 
            face_encoding, 
            tolerance=self.tolerance
        )
        
        # Calculate distances
        face_distances = face_recognition.face_distance(
            list(self.known_encodings.values()), 
            face_encoding
        )
        
        if True in matches:
            best_match_index = np.argmin(face_distances)
            
            if matches[best_match_index]:
                name = self.known_names[best_match_index]
                confidence = max(0.0, 1 - face_distances[best_match_index])
                return name, confidence
        
        return None, None
    
    def check_cooldown(self, name):
        """Check if person is in cooldown period"""
        import time
        current_time = time.time()
        
        if name in self.last_recognition:
            time_diff = current_time - self.last_recognition[name]
            if time_diff < self.cooldown_seconds:
                return False
        
        self.last_recognition[name] = current_time
        return True
    
    def process_frame(self, frame):
        self.frame_count += 1
        
        # Ensure valid frame format - CRITICAL FIX
        frame = self.ensure_valid_frame(frame)
        
        if frame is None:
            return frame, []
        
        display_frame = frame.copy()

        # Skip heavy processing
        if self.frame_count % self.process_every_n_frames != 0:
            self._add_system_info(display_frame)
            return display_frame, []

        recognitions = []

        try:
            # Convert to RGB properly
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = self.ensure_valid_frame(rgb_frame)
            
            if rgb_frame is None:
                self._add_system_info(display_frame)
                return display_frame, []
            
            # Detect faces
            face_locations = face_recognition.face_locations(rgb_frame, model="hog")

            if len(face_locations) > 0:
                # Encode faces
                face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

                for face_encoding, face_location in zip(face_encodings, face_locations):

                    if not validate_face_size(face_location):
                        draw_face_box(display_frame, face_location, "Too small")
                        continue

                    # Anti-spoofing
                    if self.use_anti_spoofing and self.anti_spoof:
                        if self.frame_count % self.spoof_check_interval == 0:
                            liveness = self.anti_spoof.is_real_face(
                                frame,
                                face_location,
                                check_blink=False,
                                check_motion=True
                            )
                            if not liveness["is_real"]:
                                draw_face_box(display_frame, face_location, "Spoof")
                                continue
                    
                    # Recognize
                    name, confidence = self.recognize_face(face_encoding)

                    if name:
                        recognitions.append((name, confidence, face_location))
                        draw_face_box(display_frame, face_location, name, confidence)
                    else:
                        draw_face_box(display_frame, face_location, "Unknown")

        except Exception as e:
            log_event(f"Frame processing error: {e}", "ERROR")

        self._add_system_info(display_frame)
        return display_frame, recognitions
    
    def _add_system_info(self, frame):
        """Add system information overlay to frame"""
        height, width = frame.shape[:2]
        
        # Semi-transparent overlay at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # System info
        info_text = [
            f"Registered Users: {len(self.known_names)}",
            f"Anti-Spoofing: {'ON' if self.use_anti_spoofing else 'OFF'}",
            f"Press 'q' to quit | 'r' to reload | 's' to screenshot"
        ]
        
        y_offset = 20
        for text in info_text:
            cv2.putText(frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20
    
    def mark_attendance(self, name):
        """
        Mark attendance for recognized person
        
        Args:
            name (str): Name of the person
            
        Returns:
            str: Status message
        """
        # Check cooldown
        if not self.check_cooldown(name):
            return None
        
        # Get current status
        status = self.attendance_manager.get_status(name)
        
        if status == 'not_recorded':
            # Mark punch-in
            success = self.attendance_manager.mark_punch_in(name)
            if success:
                return f"✓ Punch-in recorded for {name}"
        
        elif status == 'punched_in':
            # Mark punch-out
            success = self.attendance_manager.mark_punch_out(name)
            if success:
                return f"✓ Punch-out recorded for {name}"
            else:
                return f"⚠️ Too soon to punch-out. Wait at least 30 minutes."
        
        elif status == 'punched_out':
            return None
        
        return None
    
    def run(self, auto_mark_attendance=True):
        """
        Run the face recognition system
        
        Args:
            auto_mark_attendance (bool): Automatically mark attendance on recognition
        """
        print("\n" + "="*80)
        print("FACE RECOGNITION ATTENDANCE SYSTEM")
        print("="*80)
        print("\nStarting camera...")
        
        # Initialize camera with DirectShow (Windows)
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            log_event("Failed to open camera", "ERROR")
            print("❌ Error: Cannot access camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        
        # Warm up camera
        print("⏳ Warming up camera...")
        for _ in range(30):
            cap.read()
        
        print("✓ Camera started successfully")
        print("\nControls:")
        print("  'q' - Quit")
        print("  'r' - Reload face encodings")
        print("  's' - Take screenshot")
        print("  'a' - Toggle auto attendance")
        print("\nLooking for faces...\n")
        
        message_display = None
        message_timer = 0
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret or frame is None:
                    log_event("Failed to read frame", "WARNING")
                    continue
                
                # Process frame
                display_frame, recognitions = self.process_frame(frame)
                
                if display_frame is None:
                    continue
                
                # Handle recognitions
                for name, confidence, face_location in recognitions:
                    if auto_mark_attendance:
                        result = self.mark_attendance(name)
                        if result:
                            print(result)
                            message_display = result
                            message_timer = 60
                
                # Display message if any
                if message_display and message_timer > 0:
                    show_message(display_frame, message_display)
                    message_timer -= 1
                    if message_timer == 0:
                        message_display = None
                
                # Show frame
                cv2.imshow('Face Recognition Attendance System', display_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\nShutting down...")
                    break
                
                elif key == ord('r'):
                    print("\nReloading face encodings...")
                    self.known_encodings = load_encodings()
                    self.known_names = list(self.known_encodings.keys())
                    print(f"✓ Reloaded {len(self.known_names)} faces")
                
                elif key == ord('s'):
                    import time
                    filename = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"✓ Screenshot saved: {filename}")
                
                elif key == ord('a'):
                    auto_mark_attendance = not auto_mark_attendance
                    status = "enabled" if auto_mark_attendance else "disabled"
                    print(f"\n✓ Auto attendance {status}")
        
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n✓ System shutdown complete")


def main():
    """Test face recognition system"""
    import sys
    
    print("Face Recognition System Test")
    print("="*60)
    
    # Check if faces are registered
    encodings = load_encodings()
    if len(encodings) == 0:
        print("\n❌ No faces registered!")
        print("Please register faces first using:")
        print("  python main.py --register")
        return
    
    # Initialize and run
    system = FaceRecognitionSystem(use_anti_spoofing=False)
    system.run(auto_mark_attendance=True)


if __name__ == "__main__":
    main()