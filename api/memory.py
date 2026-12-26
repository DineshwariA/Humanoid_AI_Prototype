import os
import mysql.connector

from dotenv import load_dotenv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


DB_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": "humanoid_memory"
}


def get_connection():
    return mysql.connector.connect(**DB_CONFIG)


# ==================================================
# SHORT-TERM MEMORY
# ==================================================

def save_message(session_id, user_id, role, message):

    connection = get_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO chat_history
            (session_id, user_id, role, message)
            VALUES (%s, %s, %s, %s)
            """,
            (session_id, user_id, role, message)
        )

        connection.commit()

    finally:
        cursor.close()
        connection.close()


def get_chat_history(session_id, limit=12):

    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(
            """
            SELECT role, message
            FROM chat_history
            WHERE session_id = %s
            ORDER BY id DESC
            LIMIT %s
            """,
            (session_id, limit)
        )

        messages = cursor.fetchall()

        return list(reversed(messages))

    finally:
        cursor.close()
        connection.close()


def clear_chat_history(session_id):

    connection = get_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            "DELETE FROM chat_history WHERE session_id = %s",
            (session_id,)
        )

        connection.commit()

    finally:
        cursor.close()
        connection.close()


# ==================================================
# LONG-TERM MEMORY
# ==================================================

def save_memory(user_id, memory_key, memory_value):

    connection = get_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO user_memory
            (user_id, memory_key, memory_value)
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE
            memory_value = VALUES(memory_value)
            """,
            (user_id, memory_key, memory_value)
        )

        connection.commit()

    finally:
        cursor.close()
        connection.close()


def get_user_memories(user_id):

    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(
            """
            SELECT id, memory_key, memory_value
            FROM user_memory
            WHERE user_id = %s
            ORDER BY updated_at DESC
            """,
            (user_id,)
        )

        return cursor.fetchall()

    finally:
        cursor.close()
        connection.close()


def delete_memory(user_id, memory_id):

    connection = get_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            DELETE FROM user_memory
            WHERE id = %s AND user_id = %s
            """,
            (memory_id, user_id)
        )

        connection.commit()

        return cursor.rowcount > 0

    finally:
        cursor.close()
        connection.close()


def format_memories(user_id):

    memories = get_user_memories(user_id)

    if not memories:
        return "No saved memories."

    return "\n".join(
        f"{item['memory_key']}: {item['memory_value']}"
        for item in memories
    )