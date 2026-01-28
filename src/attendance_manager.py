"""
Attendance Manager Module
Handles database operations for attendance tracking
"""

import sqlite3
from datetime import datetime, timedelta
from src.utils import log_event, format_duration


class AttendanceManager:
    def __init__(self, db_path="data/attendance.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database and create tables"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create attendance table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    punch_in TEXT NOT NULL,
                    punch_out TEXT,
                    duration INTEGER,
                    date TEXT NOT NULL
                )
            ''')
            
            # Create index for faster queries
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_name_date 
                ON attendance(name, date)
            ''')
            
            conn.commit()
            conn.close()
            
            log_event("Database initialized successfully")
            
        except Exception as e:
            log_event(f"Database initialization error: {str(e)}", "ERROR")
    
    def mark_punch_in(self, name):
        """
        Mark punch-in for a user
        
        Args:
            name (str): Name of the person
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            current_time = datetime.now()
            date_str = current_time.strftime("%Y-%m-%d")
            time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Check if already punched in today
            cursor.execute('''
                SELECT id, punch_out FROM attendance 
                WHERE name = ? AND date = ?
                ORDER BY id DESC LIMIT 1
            ''', (name, date_str))
            
            result = cursor.fetchone()
            
            if result:
                record_id, punch_out = result
                if punch_out is None:
                    conn.close()
                    log_event(f"{name} is already punched in", "WARNING")
                    return False
            
            # Insert new punch-in record
            cursor.execute('''
                INSERT INTO attendance (name, punch_in, date)
                VALUES (?, ?, ?)
            ''', (name, time_str, date_str))
            
            conn.commit()
            conn.close()
            
            log_event(f"Punch-in recorded for {name} at {time_str}")
            return True
            
        except Exception as e:
            log_event(f"Error marking punch-in: {str(e)}", "ERROR")
            return False
    
    def mark_punch_out(self, name):
        """
        Mark punch-out for a user
        
        Args:
            name (str): Name of the person
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            current_time = datetime.now()
            date_str = current_time.strftime("%Y-%m-%d")
            time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Find the latest punch-in without punch-out for today
            cursor.execute('''
                SELECT id, punch_in FROM attendance 
                WHERE name = ? AND date = ? AND punch_out IS NULL
                ORDER BY id DESC LIMIT 1
            ''', (name, date_str))
            
            result = cursor.fetchone()
            
            if not result:
                conn.close()
                log_event(f"No punch-in found for {name} today", "WARNING")
                return False
            
            record_id, punch_in_str = result
            
            # Calculate duration
            punch_in_time = datetime.strptime(punch_in_str, "%Y-%m-%d %H:%M:%S")
            duration = int((current_time - punch_in_time).total_seconds())
            
            # Check if punch-out is too soon (less than 30 minutes)
            if duration < 1800:  # 30 minutes in seconds
                conn.close()
                remaining = 1800 - duration
                log_event(f"Punch-out too soon for {name}. Wait {remaining}s more", "WARNING")
                return False
            
            # Update record with punch-out
            cursor.execute('''
                UPDATE attendance 
                SET punch_out = ?, duration = ?
                WHERE id = ?
            ''', (time_str, duration, record_id))
            
            conn.commit()
            conn.close()
            
            log_event(f"Punch-out recorded for {name} at {time_str}. Duration: {format_duration(duration)}")
            return True
            
        except Exception as e:
            log_event(f"Error marking punch-out: {str(e)}", "ERROR")
            return False
    
    def get_status(self, name):
        """
        Get current attendance status for a user
        
        Args:
            name (str): Name of the person
            
        Returns:
            str: 'punched_in', 'punched_out', or 'not_recorded'
        """
        try:
            date_str = datetime.now().strftime("%Y-%m-%d")
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT punch_out FROM attendance 
                WHERE name = ? AND date = ?
                ORDER BY id DESC LIMIT 1
            ''', (name, date_str))
            
            result = cursor.fetchone()
            conn.close()
            
            if not result:
                return 'not_recorded'
            
            punch_out = result[0]
            if punch_out is None:
                return 'punched_in'
            else:
                return 'punched_out'
                
        except Exception as e:
            log_event(f"Error getting status: {str(e)}", "ERROR")
            return 'error'
    
    def get_today_records(self):
        """Get all attendance records for today"""
        try:
            date_str = datetime.now().strftime("%Y-%m-%d")
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT name, punch_in, punch_out, duration 
                FROM attendance 
                WHERE date = ?
                ORDER BY punch_in DESC
            ''', (date_str,))
            
            records = cursor.fetchall()
            conn.close()
            
            return records
            
        except Exception as e:
            log_event(f"Error fetching today's records: {str(e)}", "ERROR")
            return []
    
    def get_records_by_date(self, date_str):
        """Get all attendance records for a specific date"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT name, punch_in, punch_out, duration 
                FROM attendance 
                WHERE date = ?
                ORDER BY punch_in DESC
            ''', (date_str,))
            
            records = cursor.fetchall()
            conn.close()
            
            return records
            
        except Exception as e:
            log_event(f"Error fetching records for {date_str}: {str(e)}", "ERROR")
            return []
    
    def get_all_records(self, limit=100):
        """Get all attendance records"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT name, punch_in, punch_out, duration, date 
                FROM attendance 
                ORDER BY punch_in DESC
                LIMIT ?
            ''', (limit,))
            
            records = cursor.fetchall()
            conn.close()
            
            return records
            
        except Exception as e:
            log_event(f"Error fetching all records: {str(e)}", "ERROR")
            return []
    
    def get_person_records(self, name, days=30):
        """Get attendance records for a specific person"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT date, punch_in, punch_out, duration 
                FROM attendance 
                WHERE name = ?
                ORDER BY date DESC, punch_in DESC
                LIMIT ?
            ''', (name, days))
            
            records = cursor.fetchall()
            conn.close()
            
            return records
            
        except Exception as e:
            log_event(f"Error fetching records for {name}: {str(e)}", "ERROR")
            return []
    
    def generate_report(self, report_type='today'):
        """
        Generate attendance report
        
        Args:
            report_type (str): 'today', 'week', 'month', or 'all'
        """
        print(f"\n{'='*80}")
        print(f"ATTENDANCE REPORT - {report_type.upper()}")
        print(f"{'='*80}")
        
        if report_type == 'today':
            records = self.get_today_records()
            print(f"Date: {datetime.now().strftime('%Y-%m-%d')}")
        else:
            records = self.get_all_records(limit=1000)
            print(f"Showing last 1000 records")
        
        if not records:
            print("\nNo records found.")
            return
        
        print(f"\nTotal Records: {len(records)}")
        print(f"{'-'*80}")
        print(f"{'Name':<20} {'Punch-In':<20} {'Punch-Out':<20} {'Duration':<15}")
        print(f"{'-'*80}")
        
        for record in records:
            name = record[0]
            punch_in = record[1].split()[1] if len(record[1].split()) > 1 else record[1]
            punch_out = record[2].split()[1] if record[2] and len(record[2].split()) > 1 else "---"
            duration = format_duration(record[3]) if record[3] else "In Progress"
            
            print(f"{name:<20} {punch_in:<20} {punch_out:<20} {duration:<15}")
        
        print(f"{'='*80}\n")


def main():
    """Test attendance manager module"""
    manager = AttendanceManager()
    
    print("Attendance Manager Test")
    print("="*60)
    
    # Test operations
    test_name = "Test User"
    
    print(f"\n1. Testing punch-in for {test_name}")
    manager.mark_punch_in(test_name)
    
    print(f"\n2. Checking status")
    status = manager.get_status(test_name)
    print(f"Status: {status}")
    
    print(f"\n3. Generating today's report")
    manager.generate_report('today')


if __name__ == "__main__":
    main()