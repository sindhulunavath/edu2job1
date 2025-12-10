import sqlite3

conn = sqlite3.connect("edu2job_users.db")
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    email TEXT UNIQUE,
    password TEXT,
    security_question TEXT,
    security_answer TEXT
)
""")

conn.commit()
conn.close()

print("Users table created!")
