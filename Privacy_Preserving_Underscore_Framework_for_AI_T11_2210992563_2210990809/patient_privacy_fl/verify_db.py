"""Quick script to verify the SQLite database."""
import sqlite3
import pandas as pd
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

conn = sqlite3.connect("dataset/patient_privacy_fl.db")
cursor = conn.cursor()

# List all tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()
print("TABLES IN DATABASE:")
print("=" * 60)
for t in tables:
    cursor.execute(f"SELECT COUNT(*) FROM {t[0]}")
    count = cursor.fetchone()[0]
    print(f"  {t[0]:<25} {count} records")

print()
print("SAMPLE: patients (first 5)")
print("-" * 60)
df = pd.read_sql("SELECT * FROM patients LIMIT 5", conn)
print(df.to_string(index=False))

print()
print("SAMPLE: hospitals")
print("-" * 60)
df2 = pd.read_sql("SELECT * FROM hospitals", conn)
print(df2.to_string(index=False))

print()
print("SAMPLE: experiment_results")
print("-" * 60)
df3 = pd.read_sql("SELECT * FROM experiment_results", conn)
print(df3.to_string(index=False))

print()
print("SAMPLE: privacy_metrics (first 5)")
print("-" * 60)
df4 = pd.read_sql("SELECT * FROM privacy_metrics LIMIT 5", conn)
print(df4.to_string(index=False))

conn.close()
print("\nDatabase verified successfully!")
