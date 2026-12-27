from connection import get_connection

conn = get_connection()

print("TiDB Connected Successfully!")

cursor = conn.cursor()
cursor.execute("SELECT VERSION()")
print(cursor.fetchone())

cursor.close()
conn.close()