
from member2.graph import execute_query, close_connection

try:
    print(execute_query("RETURN 1 AS test"))
finally:
    close_connection()
