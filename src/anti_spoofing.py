"""
Anti-Spoofing Module
Basic liveness detection to prevent photo/video spoofing
"""

import cv2
import numpy as np
import dlib
from scipy.spatial import distance as dist


class AntiSpoofing:
    def __init__(self):
        # Eye aspect ratio threshold for blink detection
        self.EAR_THRESHOLD = 0.25
        self.CONSECUTIVE_FRAMES = 2
        
        # Face motion tracking
        self.previous_face_location = None
        self.motion_threshold = 10

        self.previous_face_locations = None
        
        # Initialize dlib's face detector and facial landmark predictor
        try:
            self.detector = dlib.get_frontal_face_detector()
            # Note: You'll need to download the shape predictor file
            # Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
            predictor_path = "models/shape_predictor_68_face_landmarks.dat"
            self.predictor = dlib.shape_predictor(predictor_path)
            self.use_dlib = True
        except:
            print("⚠️  Warning: dlib facial landmarks not available")
            print("   Blink detection disabled. Download shape predictor from:")
            print("   http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            print("   and place in models/ directory")
            self.use_dlib = False
        
        self.blink_counter = 0
        self.total_blinks = 0
    
    def eye_aspect_ratio(self, eye):
        """
        Calculate eye aspect ratio (EAR)
        EAR is used to detect blinks
        """
        # Vertical eye landmarks
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        
        # Horizontal eye landmarks
        C = dist.euclidean(eye[0], eye[3])
        
        # Calculate EAR
        ear = (A + B) / (2.0 * C)
        return ear
    
    def detect_blink(self, frame):
        """
        Detect eye blinks in frame
        
        Args:
            frame: BGR image
            
        Returns:
            bool: True if blink detected
        """
        if not self.use_dlib:
            return None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray, 0)
        
        if len(faces) == 0:
            return False
        
        for face in faces:
            # Get facial landmarks
            landmarks = self.predictor(gray, face)
            
            # Extract eye coordinates
            left_eye = []
            right_eye = []
            
            # Left eye landmarks (36-41)
            for n in range(36, 42):
                x = landmarks.part(n).x
                y = landmarks.part(n).y
                left_eye.append((x, y))
            
            # Right eye landmarks (42-47)
            for n in range(42, 48):
                x = landmarks.part(n).x
                y = landmarks.part(n).y
                right_eye.append((x, y))
            
            # Calculate EAR for both eyes
            left_ear = self.eye_aspect_ratio(left_eye)
            right_ear = self.eye_aspect_ratio(right_eye)
            
            # Average EAR
            ear = (left_ear + right_ear) / 2.0
            
            # Check for blink
            if ear < self.EAR_THRESHOLD:
                self.blink_counter += 1
            else:
                if self.blink_counter >= self.CONSECUTIVE_FRAMES:
                    self.total_blinks += 1
                    self.blink_counter = 0
                    return True
                self.blink_counter = 0
        
        return False
    
    def detect_motion(self, face_location,face_id=0):
        """
        Detect face motion between frames
        Real faces move naturally, photos/screens don't
        
        Args:
            face_location: Tuple of (top, right, bottom, left)
            
        Returns:
            bool: True if significant motion detected
        """
        if face_id not in self.previous_face_locations:
            self.previous_face_locations[face_id] = face_location
            return False

        prev = self.previous_face_locations[face_id]
        self.previous_face_locations[face_id] = face_location

        prev_center = ((prev[1] + prev[3]) / 2, (prev[0] + prev[2]) / 2)
        curr_center = ((face_location[1] + face_location[3]) / 2,
                    (face_location[0] + face_location[2]) / 2)

        movement = np.linalg.norm(np.array(curr_center) - np.array(prev_center))
        return movement > self.motion_threshold
    
    def analyze_texture(self, face_image):
        """
        Analyze image texture to detect printed photos
        Real faces have more texture variation than printed photos
        
        Args:
            face_image: Cropped face region (BGR)
            
        Returns:
            float: Texture score (higher = more likely real face)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        
        # Calculate Laplacian variance (measures sharpness/blur)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Calculate local binary pattern variance
        # High variance indicates more texture (real face)
        # Low variance indicates flat surface (photo)
        
        return laplacian_var
    
    def check_color_diversity(self, face_image):
        """
        Check color diversity in face region
        Real faces have more color variation than printed photos
        
        Args:
            face_image: Cropped face region (BGR)
            
        Returns:
            float: Color diversity score
        """
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(face_image, cv2.COLOR_BGR2HSV)
        
        # Calculate standard deviation of hue and saturation
        h_std = np.std(hsv[:, :, 0])
        s_std = np.std(hsv[:, :, 1])
        
        # Combined score
        color_score = (h_std + s_std) / 2
        
        return color_score
    
    def is_real_face(self, frame, face_location, check_blink=True, check_motion=True):
        """
        Comprehensive liveness check
        
        Args:
            frame: Full frame (BGR)
            face_location: Tuple of (top, right, bottom, left)
            check_blink: Whether to check for blinks
            check_motion: Whether to check for motion
            
        Returns:
            dict: {
                'is_real': bool,
                'confidence': float,
                'checks': dict of individual check results
            }
        """
        checks = {
            'blink': None,
            'motion': None,
            'texture': None,
            'color': None
        }
        
        # Extract face region
        top, right, bottom, left = face_location
        face_image = frame[top:bottom, left:right]
        
        if face_image.size == 0:
            return {'is_real': False, 'confidence': 0.0, 'checks': checks}
        
        # Check 1: Blink detection
        if check_blink and self.use_dlib:
            blink_detected = self.detect_blink(frame)
            checks['blink'] = blink_detected
        
        # Check 2: Motion detection
        if check_motion:
            motion_detected = self.detect_motion(face_location)
            checks['motion'] = motion_detected
        
        # Check 3: Texture analysis
        texture_score = self.analyze_texture(face_image)
        checks['texture'] = texture_score > 100  # Threshold for real face
        
        # Check 4: Color diversity
        color_score = self.check_color_diversity(face_image)
        checks['color'] = color_score > 10  # Threshold for real face
        
        # Calculate confidence
        passed_checks = sum(1 for v in checks.values() if v is True)
        total_checks = sum(1 for v in checks.values() if v is not None)
        
        if total_checks == 0:
            confidence = 0.5  # Neutral if no checks available
        else:
            confidence = passed_checks / total_checks
        
        # Determine if real (at least 60% confidence)
        is_real = confidence >= 0.6
        
        return {
            'is_real': is_real,
            'confidence': confidence,
            'checks': checks
        }
    
    def reset(self):
        """Reset tracking variables"""
        self.previous_face_location = None
        self.blink_counter = 0
        self.total_blinks = 0


def main():
    """Test anti-spoofing module"""
    print("Anti-Spoofing Module Test")
    print("="*60)
    print("Testing liveness detection...")
    print("Look at camera and blink naturally")
    print("Press 'q' to quit")
    
    anti_spoof = AntiSpoofing()
    cap = cv2.VideoCapture(0)

    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces
        import face_recognition
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        
        display_frame = frame.copy()
        
        for face_location in face_locations:
            # Run liveness check every 10 frames
            if frame_count % 10 == 0:
                result = anti_spoof.is_real_face(frame, face_location)
                
                top, right, bottom, left = face_location
                
                # Draw box
                color = (0, 255, 0) if result['is_real'] else (0, 0, 255)
                cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
                
                # Display result
                label = f"Real: {result['is_real']} ({result['confidence']:.2f})"
                cv2.putText(display_frame, label, (left, top - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Display individual checks
                y_offset = bottom + 20
                for check_name, check_result in result['checks'].items():
                    if check_result is not None:
                        check_text = f"{check_name}: {'✓' if check_result else '✗'}"
                        cv2.putText(display_frame, check_text, (left, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                        y_offset += 15
        
        cv2.imshow('Anti-Spoofing Test', display_frame)
        
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()