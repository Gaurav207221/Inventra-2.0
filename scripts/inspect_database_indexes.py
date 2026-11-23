import sqlite3

DB_PATH = "data/inventra.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

tables = cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    AND name NOT LIKE 'sqlite_%'
    ORDER BY name
""").fetchall()

print("DATABASE INDEX INSPECTION")

for (table_name,) in tables:
    print(f"\nTABLE: {table_name}")

    indexes = cursor.execute(
        f'PRAGMA index_list("{table_name}")'
    ).fetchall()

    if not indexes:
        print("  No indexes found.")
        continue

    for index in indexes:
        index_name = index[1]
        is_unique = bool(index[2])

        print(f"\n  Index: {index_name}")
        print(f"  Unique: {is_unique}")

        index_columns = cursor.execute(
            f'PRAGMA index_info("{index_name}")'
        ).fetchall()

        columns = [column[2] for column in index_columns]
        print(f"  Columns: {columns}")

conn.close()

print("INSPECTION COMPLETE")