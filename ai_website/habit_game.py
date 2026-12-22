"""Database-backed authentication and state for the QuestLog habit game."""

import json
from typing import Any

import psycopg
from flask import Blueprint, current_app, jsonify, request, session
from psycopg.types.json import Jsonb
from werkzeug.security import check_password_hash, generate_password_hash

habit_bp = Blueprint("habit", __name__)


class HabitDatabaseConfigurationError(RuntimeError):
    """Indicate that the habit database has not been configured."""


def _json_object_body() -> dict[str, Any] | None:
    """Return the request JSON object, or ``None`` for an invalid body.

    Returns:
        dict[str, Any] | None: Parsed request object, or ``None`` when invalid.
    """
    payload = request.get_json(silent=True)
    if payload is None:
        return {} if request.content_length in (None, 0) else None
    return payload if isinstance(payload, dict) else None


def _database_connection() -> psycopg.Connection:
    """Create a PostgreSQL connection and ensure the isolated habit schema exists.

    Returns:
        psycopg.Connection: Connected database client ready for habit queries.

    Raises:
        HabitDatabaseConfigurationError: If ``DATABASE_URL`` is not configured.
        psycopg.Error: If connecting or creating the schema fails.
    """
    database_url = current_app.config.get("DATABASE_URL")
    if not database_url:
        raise HabitDatabaseConfigurationError(
            "DATABASE_URL is required for QuestLog accounts."
        )

    connection = psycopg.connect(database_url, connect_timeout=8)
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS habit_users (
                    id SERIAL PRIMARY KEY,
                    username VARCHAR(50) UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS habit_state (
                    user_id INTEGER PRIMARY KEY
                        REFERENCES habit_users(id) ON DELETE CASCADE,
                    state_json JSONB NOT NULL,
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                )
                """
            )
    except psycopg.Error:
        connection.close()
        raise
    return connection


def _database_error_response(error: Exception):
    """Log a database failure and return a safe service-unavailable response.

    Args:
        error: Exception raised while accessing PostgreSQL.

    Returns:
        tuple: Flask JSON response and HTTP status.
    """
    current_app.logger.exception("QuestLog database operation failed: %s", error)
    return jsonify(
        {
            "error": (
                "QuestLog database is temporarily unavailable. "
                "Please try again shortly."
            )
        }
    ), 503


def _authenticated_user_id() -> int | None:
    """Return the authenticated QuestLog user ID from the session.

    Returns:
        int | None: Stored user ID, or ``None`` when logged out.
    """
    user_id = session.get("habit_user_id")
    return user_id if isinstance(user_id, int) else None


@habit_bp.post("/api/habit/register")
def register():
    """Create a QuestLog account and establish its authenticated session.

    Returns:
        tuple: Flask JSON response and HTTP status.
    """
    payload = _json_object_body()
    if payload is None:
        return jsonify({"error": "JSON body must be an object."}), 400

    username = str(payload.get("username") or "").strip().lower()
    password = str(payload.get("password") or "")
    if not 3 <= len(username) <= 50 or len(password) < 6 or len(password) > 1024:
        return jsonify(
            {"error": "Use a 3-50 character username and a 6+ character password."}
        ), 400

    try:
        with (
            _database_connection() as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(
                """
                INSERT INTO habit_users (username, password_hash)
                VALUES (%s, %s)
                RETURNING id
                """,
                (username, generate_password_hash(password)),
            )
            row = cursor.fetchone()
    except psycopg.errors.UniqueViolation:
        return jsonify({"error": "Username already exists."}), 409
    except HabitDatabaseConfigurationError:
        return jsonify(
            {"error": "QuestLog database is not configured on this server."}
        ), 503
    except psycopg.Error as error:
        return _database_error_response(error)

    session.clear()
    session["habit_user_id"] = row[0]
    session["habit_username"] = username
    return jsonify({"ok": True, "username": username}), 201


@habit_bp.post("/api/habit/login")
def login():
    """Authenticate a QuestLog account and establish its session.

    Returns:
        tuple: Flask JSON response and HTTP status.
    """
    payload = _json_object_body()
    if payload is None:
        return jsonify({"error": "JSON body must be an object."}), 400

    username = str(payload.get("username") or "").strip().lower()
    password = str(payload.get("password") or "")
    if not username or not password:
        return jsonify({"error": "Username and password are required."}), 400

    try:
        with (
            _database_connection() as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(
                """
                SELECT id, password_hash
                FROM habit_users
                WHERE username = %s
                """,
                (username,),
            )
            row = cursor.fetchone()
    except HabitDatabaseConfigurationError:
        return jsonify(
            {"error": "QuestLog database is not configured on this server."}
        ), 503
    except psycopg.Error as error:
        return _database_error_response(error)

    if not row or not check_password_hash(row[1], password):
        return jsonify({"error": "Invalid username or password."}), 401

    session.clear()
    session["habit_user_id"] = row[0]
    session["habit_username"] = username
    return jsonify({"ok": True, "username": username})


@habit_bp.post("/api/habit/logout")
def logout():
    """Clear the authenticated QuestLog session.

    Returns:
        tuple: Flask JSON response and HTTP status.
    """
    session.pop("habit_user_id", None)
    session.pop("habit_username", None)
    return jsonify({"ok": True})


@habit_bp.get("/api/habit/state")
def get_state():
    """Return the authenticated user's saved QuestLog state.

    Returns:
        tuple: Flask JSON response and HTTP status.
    """
    user_id = _authenticated_user_id()
    if user_id is None:
        return jsonify({"error": "Not authenticated."}), 401

    try:
        with (
            _database_connection() as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(
                """
                SELECT users.username, saved.state_json
                FROM habit_users AS users
                LEFT JOIN habit_state AS saved ON saved.user_id = users.id
                WHERE users.id = %s
                """,
                (user_id,),
            )
            row = cursor.fetchone()
    except HabitDatabaseConfigurationError:
        return jsonify(
            {"error": "QuestLog database is not configured on this server."}
        ), 503
    except psycopg.Error as error:
        return _database_error_response(error)

    if row is None:
        session.pop("habit_user_id", None)
        session.pop("habit_username", None)
        return jsonify({"error": "Account session is no longer valid."}), 401

    return jsonify({"state": row[1], "username": row[0]})


@habit_bp.put("/api/habit/state")
def save_state():
    """Insert or update the authenticated user's QuestLog JSONB state.

    Returns:
        tuple: Flask JSON response and HTTP status.
    """
    user_id = _authenticated_user_id()
    if user_id is None:
        return jsonify({"error": "Not authenticated."}), 401

    payload = _json_object_body()
    if payload is None:
        return jsonify({"error": "JSON body must be an object."}), 400
    state = payload.get("state")
    if not isinstance(state, dict):
        return jsonify({"error": "State must be a JSON object."}), 400
    if len(json.dumps(state, separators=(",", ":"))) > 750_000:
        return jsonify({"error": "State payload is too large."}), 413

    try:
        with (
            _database_connection() as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(
                """
                INSERT INTO habit_state (user_id, state_json, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (user_id)
                DO UPDATE SET
                    state_json = EXCLUDED.state_json,
                    updated_at = NOW()
                """,
                (user_id, Jsonb(state)),
            )
    except HabitDatabaseConfigurationError:
        return jsonify(
            {"error": "QuestLog database is not configured on this server."}
        ), 503
    except psycopg.Error as error:
        return _database_error_response(error)

    return jsonify({"ok": True})
