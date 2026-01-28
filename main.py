"""
Face Authentication Attendance System
Main Entry Point

AI/ML Intern Assignment
"""

import sys
import argparse
from src.utils import create_directories, log_event
from src.face_registration import FaceRegistration
from src.face_recognition import FaceRecognitionSystem
from src.attendance_manager import AttendanceManager


def print_banner():
    """Print system banner"""
    banner = """
    ╔════════════════════════════════════════════════════════════╗
    ║                                                            ║
    ║     FACE AUTHENTICATION ATTENDANCE SYSTEM                  ║
    ║     AI/ML Intern Assignment                                ║
    ║                                                            ║
    ╚════════════════════════════════════════════════════════════╝
    """
    print(banner)


def register_user():
    """Register a new user"""
    print("\n" + "="*60)
    print("USER REGISTRATION")
    print("="*60)
    
    name = input("\nEnter name to register (or 'q' to quit): ").strip()
    
    if name.lower() == 'q':
        print("Registration cancelled")
        return
    
    if not name:
        print("❌ Invalid name")
        return
    
    # Check if already registered
    import os
    if os.path.exists(f"data/encodings/{name}.pkl"):
        print(f"\n⚠️  {name} is already registered.")
        response = input("Do you want to re-register? (y/n): ")
        if response.lower() != 'y':
            print("Registration cancelled")
            return
    
    # Start registration
    registration = FaceRegistration()
    success = registration.register_new_user(name)
    
    if success:
        print(f"\n{'='*60}")
        print(f"SUCCESS! {name} has been registered.")
        print(f"{'='*60}")
    else:
        print(f"\n{'='*60}")
        print(f"FAILED! Could not register {name}.")
        print(f"{'='*60}")


def run_attendance_system():
    """Run the attendance system"""
    print("\n" + "="*60)
    print("STARTING ATTENDANCE SYSTEM")
    print("="*60)
    
    # Check if any users are registered
    from src.utils import load_encodings
    encodings = load_encodings()
    
    if len(encodings) == 0:
        print("\n❌ No users registered!")
        print("\nPlease register users first:")
        print("  python main.py --register")
        return
    
    print(f"\n✓ Found {len(encodings)} registered users")
    
    # Ask about anti-spoofing
    print("\nEnable anti-spoofing? (Basic liveness detection)")
    print("Note: Requires shape_predictor_68_face_landmarks.dat in models/")
    response = input("Enable anti-spoofing? (y/n) [default: n]: ").strip().lower()
    
    use_anti_spoofing = response == 'y'
    
    # Initialize and run system
    system = FaceRecognitionSystem(use_anti_spoofing=use_anti_spoofing)
    system.run(auto_mark_attendance=True)


def show_reports(report_type='today'):
    """Show attendance reports"""
    manager = AttendanceManager()
    
    if report_type == 'today':
        manager.generate_report('today')
    elif report_type == 'all':
        manager.generate_report('all')
    elif report_type == 'person':
        name = input("\nEnter person's name: ").strip()
        if name:
            records = manager.get_person_records(name)
            if records:
                print(f"\n{'='*80}")
                print(f"ATTENDANCE RECORDS FOR {name.upper()}")
                print(f"{'='*80}")
                print(f"\n{'Date':<15} {'Punch-In':<20} {'Punch-Out':<20} {'Duration':<15}")
                print(f"{'-'*80}")
                
                from src.utils import format_duration
                for record in records:
                    date = record[0]
                    punch_in = record[1].split()[1] if len(record[1].split()) > 1 else record[1]
                    punch_out = record[2].split()[1] if record[2] and len(record[2].split()) > 1 else "---"
                    duration = format_duration(record[3]) if record[3] else "In Progress"
                    
                    print(f"{date:<15} {punch_in:<20} {punch_out:<20} {duration:<15}")
                
                print(f"{'='*80}\n")
            else:
                print(f"\n❌ No records found for {name}")
    else:
        manager.generate_report('today')


def list_registered_users():
    """List all registered users"""
    from src.utils import load_encodings
    
    encodings = load_encodings()
    
    print("\n" + "="*60)
    print("REGISTERED USERS")
    print("="*60)
    
    if len(encodings) == 0:
        print("\nNo users registered yet.")
    else:
        print(f"\nTotal: {len(encodings)} users\n")
        for i, name in enumerate(sorted(encodings.keys()), 1):
            print(f"  {i}. {name}")
    
    print("="*60 + "\n")


def show_menu():
    """Show interactive menu"""
    while True:
        print("\n" + "="*60)
        print("MAIN MENU")
        print("="*60)
        print("\n1. Register new user")
        print("2. Run attendance system")
        print("3. View today's attendance")
        print("4. View all attendance records")
        print("5. View person's attendance")
        print("6. List registered users")
        print("7. Exit")
        
        choice = input("\nEnter choice (1-7): ").strip()
        
        if choice == '1':
            register_user()
        elif choice == '2':
            run_attendance_system()
        elif choice == '3':
            show_reports('today')
        elif choice == '4':
            show_reports('all')
        elif choice == '5':
            show_reports('person')
        elif choice == '6':
            list_registered_users()
        elif choice == '7':
            print("\nGoodbye!")
            break
        else:
            print("\n❌ Invalid choice. Please try again.")


def main():
    """Main function"""
    print_banner()
    
    # Create necessary directories
    create_directories()
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Face Authentication Attendance System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Interactive menu
  python main.py --register         # Register new user
  python main.py --attendance       # Run attendance system
  python main.py --report           # View today's attendance
  python main.py --report --all     # View all attendance records
  python main.py --list             # List registered users
        """
    )
    
    parser.add_argument('--register', action='store_true',
                       help='Register a new user')
    parser.add_argument('--attendance', action='store_true',
                       help='Run the attendance system')
    parser.add_argument('--report', action='store_true',
                       help='View attendance reports')
    parser.add_argument('--all', action='store_true',
                       help='Show all records (use with --report)')
    parser.add_argument('--today', action='store_true',
                       help='Show today\'s records (use with --report)')
    parser.add_argument('--person', type=str,
                       help='Show records for specific person')
    parser.add_argument('--list', action='store_true',
                       help='List all registered users')
    
    args = parser.parse_args()
    
    try:
        # Handle command line arguments
        if args.register:
            register_user()
        
        elif args.attendance:
            run_attendance_system()
        
        elif args.report:
            if args.all:
                show_reports('all')
            elif args.person:
                show_reports('person')
            else:
                show_reports('today')
        
        elif args.list:
            list_registered_users()
        
        else:
            # No arguments provided, show interactive menu
            show_menu()
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Operation interrupted by user")
        print("Goodbye!")
    
    except Exception as e:
        log_event(f"Unexpected error: {str(e)}", "ERROR")
        print(f"\n❌ Error: {str(e)}")
        print("Please check the logs and try again.")


if __name__ == "__main__":
    main()