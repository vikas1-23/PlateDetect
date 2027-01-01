import sqlite3

source = r"instance\platedetect.db"
destination = r"instance\platedetect_recovered.db"

src = sqlite3.connect(source)
dst = sqlite3.connect(destination)

try:
    src.backup(dst)
    print("Recovery copy created:", destination)
except sqlite3.DatabaseError as e:
    print("Recovery failed:", e)
finally:
    dst.close()
    src.close()
