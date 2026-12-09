"""The robot's own state machines -- who is logged in, who holds the body, whether it may move --
as plain Python, with no gRPC and no simulation, so every transition is testable on its own.

Each class is thread-safe: the server's handlers call it from gRPC worker threads, and the plugin
reads the e-stop level from the physics thread. Times are wall-clock seconds (``time.monotonic``):
lease staleness and e-stop timeouts are about whether a client is still talking, which is a wall
clock matter whatever the simulation's pacing.
"""

from __future__ import annotations

import secrets
import threading

# -- auth ---------------------------------------------------------------------------------------


class Auth:
    """Credentials and the tokens issued for them.

    ``credentials`` ``None`` accepts any username and password; a mapping with ``username`` and
    ``password`` accepts only those. A token is a random opaque string this server issued (the SDK
    does not decode it); it lives as long as the server.
    """

    def __init__(self, credentials: dict | None = None):
        self.credentials = dict(credentials) if credentials else None
        self._lock = threading.Lock()
        self._tokens: dict[str, str] = {}

    def login(self, username: str, password: str) -> str | None:
        """A new token, or ``None`` for a login this server refuses."""
        if self.credentials is not None and (
            username != self.credentials.get("username")
            or password != self.credentials.get("password")
        ):
            return None
        if self.credentials is None and not username:
            return None
        return self._issue(username)

    def refresh(self, token: str) -> str | None:
        """A fresh token for one this server issued, else ``None``."""
        with self._lock:
            user = self._tokens.get(token)
        return None if user is None else self._issue(user)

    def valid(self, token: str) -> bool:
        with self._lock:
            return token in self._tokens

    def user_of(self, token: str) -> str:
        with self._lock:
            return self._tokens.get(token, "")

    def _issue(self, user: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._tokens[token] = user
        return token
