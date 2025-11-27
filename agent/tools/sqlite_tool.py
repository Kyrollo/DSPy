import os
import sqlite3
from typing import List, Dict, Any, Tuple

THIS_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "northwind.sqlite")

class SQLiteTool:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def get_tables(self) -> List[str]:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
            return [r[0] for r in cur.fetchall()]

    def get_schema(self) -> Dict[str, List[Tuple[str, str]]]:
        schema: Dict[str, List[Tuple[str, str]]] = {}
        with self._connect() as conn:
            cur = conn.cursor()
            for table in self.get_tables():
                cur.execute(f"PRAGMA table_info('{table}');")
                cols = [(row[1], row[2]) for row in cur.fetchall()]
                schema[table] = cols
        return schema

    def execute(self, sql: str) -> Dict[str, Any]:
        result: Dict[str, Any] = {"columns": [], "rows": [], "error": None}
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                cur.execute(sql)
                rows = cur.fetchall()
                cols = [desc[0] for desc in cur.description] if cur.description else []
                result["columns"] = cols
                result["rows"] = rows
        except Exception as e:
            result["error"] = str(e)
        return result

    def infer_tables_from_sql(self, sql: str) -> List[str]:
        candidates = ["Orders", "Order Details", "Products", "Customers", "Categories"]
        found: List[str] = []
        sql_lower = sql.lower()
        for t in candidates:
            if t.lower() in sql_lower:
                if t == "Order Details":
                    found.append('"Order Details"')
                else:
                    found.append(t)
        return found
