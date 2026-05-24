import sqlite3
import os
import logging
from typing import List, Union
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

logger = logging.getLogger(__name__)

class SQLiteMemoryService:
    """
    A service that manages short-term conversational memory using SQLite3.
    Keeps a sliding window of the last K messages per thread_id, and automatically
    sanitizes messages to remove base64 visual frame data to prevent context explosion.
    """
    def __init__(self, db_path: str = "chat_history.db", max_history_len: int = 10):
        self.db_path = db_path
        self.max_history_len = max_history_len
        self._init_db()

    def _init_db(self):
        """Initialize the database and create tables if they do not exist."""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Create an index on thread_id for faster retrieval
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_thread_id ON chat_history (thread_id)")
            conn.commit()
            logger.info(f"SQLite database initialized at {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize SQLite database: {e}")
        finally:
            if conn:
                conn.close()

    def get_history(self, thread_id: str) -> List[BaseMessage]:
        """Fetch the last K messages for a thread_id, in chronological order."""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT role, content FROM chat_history 
                WHERE thread_id = ? 
                ORDER BY id DESC 
                LIMIT ?
            """, (thread_id, self.max_history_len))
            rows = cursor.fetchall()
            
            # The DESC query returns newest messages first.
            # We reverse it to return them in chronological order.
            rows.reverse()
            
            messages = []
            for role, content in rows:
                if role == "human":
                    messages.append(HumanMessage(content=content))
                elif role == "ai":
                    messages.append(AIMessage(content=content))
            return messages
        except Exception as e:
            logger.error(f"Error fetching history for thread {thread_id}: {e}")
            return []
        finally:
            if conn:
                conn.close()

    def add_message(self, thread_id: str, message: BaseMessage):
        """Add a message to the database, automatically sanitizing multimodal messages."""
        try:
            role = None
            if isinstance(message, HumanMessage):
                role = "human"
            elif isinstance(message, AIMessage):
                role = "ai"
            else:
                # Unsupported message types (e.g. SystemMessage, ToolMessage) are skipped
                # for clean context preservation.
                return

            content = self._sanitize_message_content(message.content)
            if not content.strip():
                return

            conn = None
            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO chat_history (thread_id, role, content)
                    VALUES (?, ?, ?)
                """, (thread_id, role, content))
                conn.commit()
            finally:
                if conn:
                    conn.close()
        except Exception as e:
            logger.error(f"Error adding message to database for thread {thread_id}: {e}")

    def _sanitize_message_content(self, content: Union[str, List[Union[str, dict]]]) -> str:
        """Sanitizes multimodal message contents to keep only clean text, stripping base64 image strings."""
        if isinstance(content, str):
            return content
        elif isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    text_parts.append(item)
            return "\n".join(text_parts)
        return ""

    def clear_history(self, thread_id: str):
        """Helper to clear history for a specific thread."""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chat_history WHERE thread_id = ?", (thread_id,))
            conn.commit()
            logger.info(f"Cleared chat history for thread {thread_id}")
        except Exception as e:
            logger.error(f"Error clearing history for thread {thread_id}: {e}")
        finally:
            if conn:
                conn.close()

# Global singleton instance
memory_service = SQLiteMemoryService()
