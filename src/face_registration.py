"""
Face Registration Module
ULTRA-FIXED VERSION - Handles problematic camera formats
"""

import cv2
import face_recognition
import numpy as np
import os
import time
from src.utils import save_encoding, log_event, validate_face_size


class FaceRegistration:
    def __init__(self):
        self.samples_needed = 6
        self.capture_interval = 1.0
        self.encodings = []

    def convert_to_rgb_safe(self, bgr_frame):
        """
        Ultra-safe BGR to RGB conversion
        This is the CRITICAL fix for the image type error
        """
        try:
            # Ensure input is valid
            if bgr_frame is None or bgr_frame.size == 0:
                return None
            
            # Make sure it's uint8
            if bgr_frame.dtype != np.uint8:
                bgr_frame = np.clip(bgr_frame, 0, 255).astype(np.uint8)
            
            # Create a fresh RGB array with explicit memory layout
            height, width = bgr_frame.shape[:2]
            rgb_frame = np.zeros((height, width, 3), dtype=np.uint8, order='C')
            
            # Manual channel swap (most reliable method)
            rgb_frame[:, :, 0] = bgr_frame[:, :, 2]  # R = B
            rgb_frame[:, :, 1] = bgr_frame[:, :, 1]  # G = G
            rgb_frame[:, :, 2] = bgr_frame[:, :, 0]  # B = R
            
            # Ensure it's contiguous
            rgb_frame = np.ascontiguousarray(rgb_frame)
            
            return rgb_frame
            
        except Exception as e:
            print(f"RGB conversion error: {e}")
            return None

    def register_new_user(self, name):
        print("\n" + "=" * 60)
        print(f"REGISTERING NEW USER: {name}")
        print("=" * 60)
        print("AUTO-CAPTURE MODE")
        print(f"• {self.samples_needed} samples will be captured")
        print("• Look at camera and slowly turn your head\n")

        # Try different camera backends
        cap = None
        backends = [
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "Media Foundation"),
            (cv2.CAP_ANY, "Default")
        ]
        
        for backend, name_backend in backends:
            print(f"Trying {name_backend} backend...")
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                print(f"✓ {name_backend} backend working")
                break
            cap = None
        
        if cap is None or not cap.isOpened():
            print("❌ Cannot access camera with any backend")
            return False

        # Configure camera
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer
        
        # Warm up and flush
        print("⏳ Warming up camera...")
        time.sleep(1.5)
        
        for _ in range(20):
            cap.read()
        
        time.sleep(0.5)

        self.encodings = []
        last_capture_time = 0
        frame_failures = 0
        max_frame_failures = 50

        print("✓ Ready to capture!\n")

        while len(self.encodings) < self.samples_needed:
            ret, frame = cap.read()
            
            if not ret or frame is None:
                frame_failures += 1
                if frame_failures > max_frame_failures:
                    print("❌ Too many camera errors")
                    cap.release()
                    cv2.destroyAllWindows()
                    return False
                continue
            
            frame_failures = 0

            # Validate frame basics
            if frame.size == 0 or frame.ndim != 3:
                continue
            
            # Force correct type
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            
            # Ensure contiguous
            frame = np.ascontiguousarray(frame)

            # Display frame
            display = frame.copy()

            # Timing check
            current_time = time.time()
            can_capture = (current_time - last_capture_time) >= self.capture_interval

            # Try face detection
            try:
                # CRITICAL: Use our safe RGB conversion
                rgb_frame = self.convert_to_rgb_safe(frame)
                
                if rgb_frame is None:
                    print("⚠️  RGB conversion failed")
                    continue
                
                # Verify RGB frame format
                if rgb_frame.dtype != np.uint8:
                    print(f"⚠️  Wrong dtype: {rgb_frame.dtype}")
                    continue
                
                if not rgb_frame.flags['C_CONTIGUOUS']:
                    print("⚠️  Not contiguous")
                    rgb_frame = np.ascontiguousarray(rgb_frame)
                
                # NOW detect faces
                face_locations = face_recognition.face_locations(rgb_frame, model="hog")

            except Exception as e:
                print(f"⚠️  Detection error: {e}")
                continue

            # Draw faces
            for (top, right, bottom, left) in face_locations:
                color = (0, 255, 0) if can_capture else (255, 165, 0)
                cv2.rectangle(display, (left, top), (right, bottom), color, 2)

            # Status text
            cv2.putText(display, f"Samples: {len(self.encodings)}/{self.samples_needed}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if can_capture:
                cv2.putText(display, "READY", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                wait = self.capture_interval - (current_time - last_capture_time)
                cv2.putText(display, f"Wait: {wait:.1f}s", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

            cv2.imshow("Registration", display)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n❌ Cancelled")
                cap.release()
                cv2.destroyAllWindows()
                return False

            # Skip if not ready
            if not can_capture:
                continue

            # Validate
            if len(face_locations) != 1:
                if len(face_locations) == 0:
                    print("⚠️  No face detected")
                else:
                    print("⚠️  Multiple faces - ensure only one person visible")
                continue

            if not validate_face_size(face_locations[0], min_size=80):
                print("⚠️  Face too small - move closer")
                continue

            # Encode
            try:
                face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

                if not face_encodings:
                    print("⚠️  Encoding failed")
                    continue

                # SUCCESS
                self.encodings.append(face_encodings[0])
                last_capture_time = current_time
                
                print(f"✓ Captured {len(self.encodings)}/{self.samples_needed}")

                # Save image
                sample_dir = f"data/faces/{name}"
                os.makedirs(sample_dir, exist_ok=True)
                cv2.imwrite(f"{sample_dir}/sample_{len(self.encodings)}.jpg", frame)
                
                # Visual feedback
                cv2.putText(display, "CAPTURED!", (200, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.imshow("Registration", display)
                cv2.waitKey(400)

            except Exception as e:
                print(f"❌ Encoding error: {e}")
                continue

        # Done
        cap.release()
        cv2.destroyAllWindows()

        if len(self.encodings) == self.samples_needed:
            avg_encoding = np.mean(self.encodings, axis=0)
            save_encoding(name, avg_encoding)
            
            print(f"\n✅ SUCCESS: {name} registered!")
            print(f"📁 Images: data/faces/{name}/")
            return True
        else:
            print(f"\n❌ FAILED: Only {len(self.encodings)} samples captured")
            return False


def main():
    print("="*60)
    print("FACE REGISTRATION - ULTRA-FIXED")
    print("="*60)

    name = input("\nEnter name to register: ").strip()
    if not name:
        print("❌ Invalid name")
        return

    registration = FaceRegistration()
    registration.register_new_user(name)


if __name__ == "__main__":
    main()