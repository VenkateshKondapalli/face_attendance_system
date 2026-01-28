"""
Utility functions for face attendance system
"""

import os
import pickle
import cv2
import numpy as np
from datetime import datetime


def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        'data',
        'data/faces',
        'data/encodings',
        'models'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✓ Directories created/verified")


def save_encoding(name, encoding):
    """Save face encoding to pickle file"""
    filepath = f"data/encodings/{name}.pkl"
    with open(filepath, 'wb') as f:
        pickle.dump(encoding, f)
    print(f"✓ Encoding saved for {name}")


def load_encodings():
    """Load all saved face encodings"""
    encodings_dir = "data/encodings"
    encodings = {}
    
    if not os.path.exists(encodings_dir):
        return encodings
    
    for filename in os.listdir(encodings_dir):
        if filename.endswith('.pkl'):
            name = filename[:-4]  # Remove .pkl extension
            filepath = os.path.join(encodings_dir, filename)
            with open(filepath, 'rb') as f:
                encodings[name] = pickle.load(f)
    
    print(f"✓ Loaded {len(encodings)} face encodings")
    return encodings


def enhance_image(image):
    """Enhance image for better face detection in varying lighting"""
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    # Merge channels
    enhanced_lab = cv2.merge([l, a, b])
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    
    return enhanced_bgr


def draw_face_box(frame, face_location, name, confidence=None):
    """Draw bounding box and label on detected face"""
    top, right, bottom, left = face_location
    
    # Choose color based on recognition
    if name == "Unknown":
        color = (0, 0, 255)  # Red for unknown
    else:
        color = (0, 255, 0)  # Green for recognized
    
    # Draw rectangle
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    
    # Draw label background
    cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
    
    # Put text
    font = cv2.FONT_HERSHEY_DUPLEX
    label = f"{name}"
    if confidence:
        label += f" ({confidence:.2f})"
    
    cv2.putText(frame, label, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)
    
    return frame


def get_timestamp():
    """Get current timestamp in readable format"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate_brightness(image):
    """Calculate average brightness of image"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)


def is_good_lighting(image, min_brightness=40, max_brightness=220):
    """Check if image has adequate lighting"""
    brightness = calculate_brightness(image)
    return min_brightness < brightness < max_brightness


def validate_face_size(face_location, min_size=50):
    """Check if detected face is large enough"""
    top, right, bottom, left = face_location
    width = right - left
    height = bottom - top
    return width >= min_size and height >= min_size


def format_duration(seconds):
    """Format duration in seconds to readable format"""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    
    if hours > 0:
        return f"{int(hours)}h {int(minutes)}m"
    elif minutes > 0:
        return f"{int(minutes)}m {int(secs)}s"
    else:
        return f"{int(secs)}s"


def show_message(frame, message, duration=2, position='top'):
    """Display message on frame"""
    height, width = frame.shape[:2]
    
    if position == 'top':
        y = 50
    else:
        y = height - 50
    
    # Draw background
    cv2.rectangle(frame, (10, y - 30), (width - 10, y + 10), (0, 0, 0), -1)
    
    # Draw text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, message, (20, y), font, 0.7, (255, 255, 255), 2)
    
    return frame


def log_event(message, level="INFO"):
    """Log events with timestamp"""
    timestamp = get_timestamp()
    print(f"[{timestamp}] [{level}] {message}")


def calculate_face_distance_metric(encoding1, encoding2):
    """Calculate similarity between two face encodings"""
    # Using Euclidean distance
    distance = np.linalg.norm(encoding1 - encoding2)
    # Convert to similarity score (0-1, higher is more similar)
    similarity = 1 / (1 + distance)
    return similarity


def get_user_input(prompt, input_type=str, default=None):
    """Get validated user input"""
    while True:
        try:
            user_input = input(prompt)
            if not user_input and default is not None:
                return default
            return input_type(user_input)
        except ValueError:
            print(f"Invalid input. Please enter a valid {input_type.__name__}")
        except KeyboardInterrupt:
            print("\n\nOperation cancelled by user")
            return None