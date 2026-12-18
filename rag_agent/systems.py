"""Adapters to the customer's systems of record.

In a real deployment these call the policy admin system, claims platform and
ticketing tool over their APIs. Here they are backed by SQLite seeded from
systems.json, behind the same interface, so the agent code is identical.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path


class CustomerSystems:
    def __init__(self, seed_file: str | Path, db_path: str | Path = ":memory:"):
        self.con = sqlite3.connect(str(db_path), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        data = json.loads(Path(seed_file).read_text())
        self.con.executescript("""
            CREATE TABLE IF NOT EXISTS policies (policy_id TEXT PRIMARY KEY, doc TEXT);
            CREATE TABLE IF NOT EXISTS claims (claim_id TEXT PRIMARY KEY, policy_id TEXT, adjuster TEXT, status TEXT, doc TEXT);
            CREATE TABLE IF NOT EXISTS tickets (ticket_id TEXT PRIMARY KEY, created_by TEXT, queue TEXT, priority TEXT,
                                                subject TEXT, body TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS payments (payment_id TEXT PRIMARY KEY, claim_id TEXT, amount REAL,
                                                 requested_by TEXT, approved_by TEXT, idempotency_key TEXT UNIQUE,
                                                 created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        """)
        for p in data["policies"]:
            self.con.execute("INSERT OR REPLACE INTO policies VALUES (?,?)", (p["policy_id"], json.dumps(p)))
        for c in data["claims"]:
            self.con.execute("INSERT OR REPLACE INTO claims VALUES (?,?,?,?,?)",
                             (c["claim_id"], c["policy_id"], c["adjuster"], c["status"], json.dumps(c)))
        self.con.commit()

    def get_policy(self, policy_id: str) -> dict | None:
        row = self.con.execute("SELECT doc FROM policies WHERE policy_id=?", (policy_id.upper(),)).fetchone()
        return json.loads(row["doc"]) if row else None

    def get_claim(self, claim_id: str) -> dict | None:
        row = self.con.execute("SELECT doc FROM claims WHERE claim_id=?", (claim_id.upper(),)).fetchone()
        return json.loads(row["doc"]) if row else None

    def list_open_claims(self, adjuster: str | None = None) -> list[dict]:
        q, args = "SELECT doc FROM claims WHERE status='open'", []
        if adjuster:
            q += " AND adjuster=?"
            args.append(adjuster)
        return [json.loads(r["doc"]) for r in self.con.execute(q, args)]

    def create_ticket(self, created_by: str, queue: str, priority: str, subject: str, body: str) -> dict:
        tid = f"TCK-{uuid.uuid4().hex[:6].upper()}"
        with self._lock:
            self.con.execute("INSERT INTO tickets (ticket_id, created_by, queue, priority, subject, body) VALUES (?,?,?,?,?,?)",
                             (tid, created_by, queue, priority, subject, body))
            self.con.commit()
        return {"ticket_id": tid, "queue": queue, "priority": priority, "subject": subject}

    def record_payment(self, claim_id: str, amount: float, requested_by: str, approved_by: str, idempotency_key: str) -> dict:
        with self._lock:
            existing = self.con.execute("SELECT * FROM payments WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if existing:
                return dict(existing) | {"duplicate": True}
            pid = f"PAY-{uuid.uuid4().hex[:6].upper()}"
            self.con.execute("INSERT INTO payments (payment_id, claim_id, amount, requested_by, approved_by, idempotency_key) "
                             "VALUES (?,?,?,?,?,?)", (pid, claim_id, amount, requested_by, approved_by, idempotency_key))
            claim = self.get_claim(claim_id)
            claim["paid_to_date"] = claim.get("paid_to_date", 0) + amount
            self.con.execute("UPDATE claims SET doc=? WHERE claim_id=?", (json.dumps(claim), claim_id))
            self.con.commit()
        return {"payment_id": pid, "claim_id": claim_id, "amount": amount, "approved_by": approved_by}

    def count(self, table: str) -> int:
        assert table in {"tickets", "payments"}
        return self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
