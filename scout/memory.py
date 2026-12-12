"""A LangGraph Store on SQLite, so preferences survive between runs."""
import sqlite3

from langgraph.store.sqlite import SqliteStore

DEFAULT_PATH = ".scout_memory.db"


def open_store(path: str = DEFAULT_PATH) -> SqliteStore:
    connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    store = SqliteStore(connection)
    store.setup()
    return store
