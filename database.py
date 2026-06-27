"""database.py — SQLite persistence for RAG Document Q&A.
Author: Avatar Putra Sigit | GitHub: qurrrrsebastian-prog
"""
import os
import sqlite3
from datetime import datetime
from typing import List, Optional

import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "app.db")


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with row access by name."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables. Call once at app start."""
    conn = get_connection()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, session_id TEXT, question TEXT, answer TEXT,
            sources TEXT, relevance_score REAL);
        CREATE TABLE IF NOT EXISTS uploaded_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, upload_time TEXT,
            doc_size INTEGER, chunk_count INTEGER, doc_hash TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, user TEXT,
            action TEXT, details TEXT);
        """
    )
    conn.commit()
    conn.close()


def add_log(action: str, details: str = "", user: str = "anonymous") -> None:
    """Append an entry to the audit log."""
    conn = get_connection()
    conn.execute(
        "INSERT INTO audit_log (timestamp, user, action, details) VALUES (?, ?, ?, ?)",
        (datetime.now().isoformat(timespec="seconds"), user, action, details),
    )
    conn.commit()
    conn.close()


# --------------------------------------------------------------------------- #
# Conversations
# --------------------------------------------------------------------------- #
def add_conversation(session_id: str, question: str, answer: str, sources: str,
                     relevance_score: float) -> int:
    """Persist a Q&A turn and return its row id."""
    conn = get_connection()
    cur = conn.execute(
        """INSERT INTO conversations
           (timestamp, session_id, question, answer, sources, relevance_score)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (datetime.now().isoformat(timespec="seconds"), session_id, question,
         answer, sources, relevance_score),
    )
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_conversations(session_id: Optional[str] = None,
                      limit: int = 200) -> pd.DataFrame:
    """Return conversation history, newest first."""
    conn = get_connection()
    if session_id:
        df = pd.read_sql_query(
            "SELECT * FROM conversations WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            conn, params=[session_id, limit])
    else:
        df = pd.read_sql_query(
            "SELECT * FROM conversations ORDER BY id DESC LIMIT ?", conn, params=[limit])
    conn.close()
    return df


def clear_conversations(session_id: Optional[str] = None) -> None:
    """Delete conversations (for one session, or all)."""
    conn = get_connection()
    if session_id:
        conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
    else:
        conn.execute("DELETE FROM conversations")
    conn.commit()
    conn.close()


# --------------------------------------------------------------------------- #
# Uploaded documents
# --------------------------------------------------------------------------- #
def add_uploaded_doc(filename: str, doc_size: int, chunk_count: int,
                     doc_hash: str) -> bool:
    """Record an uploaded document. Returns False if a duplicate hash exists."""
    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO uploaded_docs
               (filename, upload_time, doc_size, chunk_count, doc_hash)
               VALUES (?, ?, ?, ?, ?)""",
            (filename, datetime.now().isoformat(timespec="seconds"), doc_size,
             chunk_count, doc_hash),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_uploaded_docs() -> pd.DataFrame:
    """Return metadata for all uploaded documents."""
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM uploaded_docs ORDER BY id DESC", conn)
    conn.close()
    return df


def delete_uploaded_doc(doc_id: int) -> Optional[str]:
    """Delete an uploaded-doc record; return its hash so the caller can clean up."""
    conn = get_connection()
    row = conn.execute("SELECT doc_hash FROM uploaded_docs WHERE id = ?",
                       (doc_id,)).fetchone()
    conn.execute("DELETE FROM uploaded_docs WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()
    return row["doc_hash"] if row else None


def doc_count() -> int:
    """Return the number of uploaded documents."""
    conn = get_connection()
    n = conn.execute("SELECT COUNT(*) AS c FROM uploaded_docs").fetchone()["c"]
    conn.close()
    return int(n)
