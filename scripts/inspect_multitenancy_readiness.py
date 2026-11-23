import sqlite3
from pathlib import Path

DB_PATH = Path("data/inventra.db")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

print("DATABASE INSPECTION")

# 1. Database integrity
print(" DATABASE INTEGRITY ")
cursor.execute("PRAGMA integrity_check;")
print(cursor.fetchone()[0])

# 2. List tables
print(" TABLES ")
cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    AND name NOT LIKE 'sqlite_%'
    ORDER BY name;
""")

tables = [row[0] for row in cursor.fetchall()]

for table in tables:
    print(f"\nTable: {table}")

    # Record count
    cursor.execute(f'SELECT COUNT(*) FROM "{table}"')
    print(f"Records: {cursor.fetchone()[0]}")

    # Columns
    cursor.execute(f'PRAGMA table_info("{table}")')
    columns = cursor.fetchall()

    print("Columns:")
    for column in columns:
        print(f"  {column[1]} ({column[2]})")

# 3. Foreign key relationships
print(" FOREIGN KEY RELATIONSHIPS ")

for table in tables:
    cursor.execute(f'PRAGMA foreign_key_list("{table}")')
    foreign_keys = cursor.fetchall()

    if foreign_keys:
        print(f"\n{table}:")
        for fk in foreign_keys:
            print(f"  {fk[3]} -> {fk[2]}.{fk[4]}")

# 4. Database integrity and foreign key checks
print(" FOREIGN KEY CHECK ")
cursor.execute("PRAGMA foreign_key_check;")
violations = cursor.fetchall()

if violations:
    for violation in violations:
        print(violation)
else:
    print("No foreign key violations.")

conn.close()

print("INSPECTION COMPLETE")