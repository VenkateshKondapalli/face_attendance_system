"""
Component Testing Script
Test individual components of the system
"""

import sys
import os
import cv2
import numpy as np


def test_camera():
    """Test if camera is accessible"""
    print("\n" + "=" * 60)
    print("TESTING CAMERA")
    print("=" * 60)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Camera not accessible")
        print("\nTroubleshooting:")
        print("1. Check if camera is connected")
        print("2. Try different camera index (1, 2, etc.)")
        print("3. Check camera permissions")
        return False

    print("✓ Camera accessible")

    ret, frame = cap.read()
    if not ret or frame is None:
        print("❌ Cannot capture frame")
        cap.release()
        return False

    print("✓ Frame captured successfully")
    print(f"  Resolution: {frame.shape[1]}x{frame.shape[0]}")

    cap.release()
    return True


def test_dependencies():
    """Test if all dependencies are installed"""
    print("\n" + "=" * 60)
    print("TESTING DEPENDENCIES")
    print("=" * 60)

    dependencies = {
        "opencv": "cv2",
        "face_recognition": "face_recognition",
        "numpy": "numpy",
        "PIL": "PIL",
        "dlib": "dlib",
    }

    all_ok = True

    for name, module in dependencies.items():
        try:
            __import__(module)
            print(f"✓ {name} installed")
        except ImportError:
            print(f"❌ {name} NOT installed")
            all_ok = False

    return all_ok


def test_face_detection():
    """Test face detection functionality"""
    print("\n" + "=" * 60)
    print("TESTING FACE DETECTION")
    print("=" * 60)

    try:
        import face_recognition
        print("✓ face_recognition library loaded")
    except ImportError:
        print("❌ face_recognition not installed")
        return False

    print("\nOpening camera for face detection test...")
    print("Press 'q' to quit\n")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Cannot open camera")
        return False

    faces_detected = False
    frame_count = 0

    while frame_count < 100:  # ~3 seconds
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Defensive checks (IMPORTANT)
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame, model="hog")
        except Exception:
            continue

        for (top, right, bottom, left) in face_locations:
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            faces_detected = True

        status = f"Faces detected: {len(face_locations)}"
        cv2.putText(
            frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Face Detection Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()

    if faces_detected:
        print("\n✓ Face detection working")
        return True
    else:
        print("\n⚠️  No faces detected (check lighting or camera position)")
        return False


def test_database():
    """Test database functionality"""
    print("\n" + "=" * 60)
    print("TESTING DATABASE")
    print("=" * 60)

    try:
        from src.attendance_manager import AttendanceManager

        manager = AttendanceManager()
        print("✓ Database initialized")

        success = manager.mark_punch_in("Test User")
        if success:
            print("✓ Database write successful")
        else:
            print("⚠️  Database write returned False (already punched in)")

        records = manager.get_today_records()
        print(f"✓ Database read successful ({len(records)} records)")

        return True

    except Exception as e:
        print(f"❌ Database test failed: {e}")
        return False


def test_directory_structure():
    """Test if all required directories exist"""
    print("\n" + "=" * 60)
    print("TESTING DIRECTORY STRUCTURE")
    print("=" * 60)

    required_dirs = [
        "data",
        "data/faces",
        "data/encodings",
        "models",
        "src",
    ]

    all_ok = True

    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✓ {directory}/ exists")
        else:
            print(f"❌ {directory}/ missing")
            all_ok = False

    return all_ok


def run_all_tests():
    """Run all component tests"""
    print("\n" + "=" * 80)
    print("FACE ATTENDANCE SYSTEM - COMPONENT TESTS")
    print("=" * 80)

    tests = [
        ("Directory Structure", test_directory_structure),
        ("Dependencies", test_dependencies),
        ("Camera", test_camera),
        ("Database", test_database),
        ("Face Detection", test_face_detection),
    ]

    results = {}

    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n❌ {test_name} test crashed: {e}")
            results[test_name] = False

    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)

    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:<30} {status}")

    passed = sum(results.values())
    total = len(results)

    print(f"\n{passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! System is ready to use.")
    else:
        print("\n⚠️  Some tests failed. Please fix issues before using the system.")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Test system components")
    parser.add_argument(
        "--test",
        choices=["camera", "deps", "detection", "database", "all"],
        default="all",
        help="Which test to run",
    )

    args = parser.parse_args()

    if args.test == "all":
        run_all_tests()
    elif args.test == "camera":
        test_camera()
    elif args.test == "deps":
        test_dependencies()
    elif args.test == "detection":
        test_face_detection()
    elif args.test == "database":
        test_database()


if __name__ == "__main__":
    main()
