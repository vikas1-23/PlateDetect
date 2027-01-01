import sqlite3

conn = sqlite3.connect(":memory:")

try:
    result = conn.execute(
        "SELECT name FROM pragma_module_list WHERE name = 'sqlite_dbpage'"
    ).fetchall()
    print("Recovery module check:", result)
finally:
    conn.close()
