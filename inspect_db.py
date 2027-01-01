import sqlite3

source = r"instance\platedetect.db"
destination = r"instance\vehicle_recovery.db"

src = sqlite3.connect(source)
dst = sqlite3.connect(destination)

try:
    result = src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    print("Tables found:", result)

    for (table,) in result:
        print("\nChecking table:", table)
        try:
            rows = src.execute(
                'SELECT * FROM "' + table.replace('"', '""') + '"'
            ).fetchmany(10)
            print("Recoverable sample rows:", rows)
        except sqlite3.DatabaseError as e:
            print("Could not read this table:", e)

    print("\nThis was a read-only inspection; no records were copied.")
finally:
    dst.close()
    src.close()
