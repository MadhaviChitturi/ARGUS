"""Neo4j Community Edition client and schema constraint management."""

from __future__ import annotations

import os
from typing import Any, Optional


def _create_driver(uri: str, user: str, password: str) -> Any:
    from neo4j import GraphDatabase

    return GraphDatabase.driver(uri, auth=(user, password))


CONSTRAINT_STATEMENTS: tuple[str, ...] = (
    "CREATE CONSTRAINT speaker_id_unique IF NOT EXISTS FOR (s:Speaker) REQUIRE s.speaker_id IS UNIQUE",
    "CREATE CONSTRAINT claim_id_unique IF NOT EXISTS FOR (c:Claim) REQUIRE c.claim_id IS UNIQUE",
    "CREATE CONSTRAINT topic_name_unique IF NOT EXISTS FOR (t:Topic) REQUIRE t.name IS UNIQUE",
    "CREATE CONSTRAINT session_id_unique IF NOT EXISTS FOR (s:Session) REQUIRE s.session_id IS UNIQUE",
    "CREATE CONSTRAINT evidence_id_unique IF NOT EXISTS FOR (e:Evidence) REQUIRE e.evidence_id IS UNIQUE",
    "CREATE CONSTRAINT visual_event_id_unique IF NOT EXISTS FOR (v:VisualEvent) REQUIRE v.event_id IS UNIQUE",
)


class Neo4jClient:
    """Thin wrapper around the Neo4j Python driver with lazy connection and constraints setup."""

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        driver: Any = None,
    ) -> None:
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "change_me")
        self._driver = driver

    def _get_driver(self) -> Any:
        if self._driver is None:
            self._driver = _create_driver(self.uri, self.user, self.password)
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __enter__(self) -> Neo4jClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def run_query(
        self, cypher: str, parameters: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Execute a Cypher query and return records as dictionaries."""
        driver = self._get_driver()
        with driver.session() as session:
            result = session.run(cypher, parameters or {})
            return [record.data() for record in result]

    def ensure_constraints(self) -> list[str]:
        """Create uniqueness constraints and indexes for all ARGUS graph node labels."""
        for stmt in CONSTRAINT_STATEMENTS:
            self.run_query(stmt)
        return list(CONSTRAINT_STATEMENTS)
