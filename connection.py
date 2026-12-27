import pandas as pd
import mysql.connector

def load_sql_data(query):
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="sachin0704",
        database="equity_research"
    )

    df = pd.read_sql(query, conn)
    conn.close()

    return df