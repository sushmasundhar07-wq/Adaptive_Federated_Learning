import hashlib
import hmac
import secrets
import sqlite3
from pathlib import Path


# Store the account database in the project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "users.db"


def create_database():
    """Create the users table if it does not already exist."""
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL
            )
            """
        )


def hash_password(password, salt=None):
    """Hash a password using scrypt and a random salt."""
    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt),
        n=2**14,
        r=8,
        p=1,
    )

    return password_hash.hex(), salt


def register_user(username, password):
    """Create a user account. Returns (success, message)."""
    username = username.strip()

    if len(username) < 3:
        return False, "Username must contain at least 3 characters."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    password_hash, salt = hash_password(password)

    try:
        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.execute(
                """
                INSERT INTO users (username, password_hash, salt)
                VALUES (?, ?, ?)
                """,
                (username, password_hash, salt),
            )
        return True, "Account created. You can now log in."

    except sqlite3.IntegrityError:
        return False, "That username already exists."


def verify_user(username, password):
    """Check the submitted username and password."""
    username = username.strip()

    with sqlite3.connect(DATABASE_PATH) as connection:
        row = connection.execute(
            """
            SELECT password_hash, salt
            FROM users
            WHERE username = ?
            """,
            (username,),
        ).fetchone()

    if row is None:
        return False

    stored_hash, salt = row
    submitted_hash, _ = hash_password(password, salt)

    return hmac.compare_digest(stored_hash, submitted_hash)


create_database()