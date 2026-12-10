"""
test_database_compatibility.py
-------------------------------
Unit tests for PostgreSQL/Supabase compatibility and database portability:
  1. PostgreSQL URL normalization (postgres:// -> postgresql://)
  2. SQLite offline startup when DATABASE_URL is unset
  3. Rule.value ORM model and Pydantic schema compatibility with both numeric and string values
  4. Numeric rule evaluation (amount > 0, amount <= 10000) with stringified DB values
  5. Categorical rule evaluation (status != FAILED, status == ACTIVE)
  6. rule_service.save_rules persistence of mixed numeric and string rules
"""

import unittest
from datetime import datetime, timezone
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import normalize_database_url
from app.db.base import Base
from app.models.rule import Rule
from app.models.policy import Policy
from app.schemas.rule import ExtractedRule, RuleResponse
from app.services.rule_service import save_rules, get_rules_by_file
from app.rule_engine.operator_engine import evaluate
from app.rule_engine.row_evaluator import evaluate_row


class TestDatabaseCompatibility(unittest.TestCase):

    def setUp(self):
        # In-memory SQLite for isolated database testing
        self.engine = create_engine("sqlite:///:memory:", echo=False)
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.db = self.SessionLocal()

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    # --------------------------------------------------------------------------
    # 1. PostgreSQL URL Normalization
    # --------------------------------------------------------------------------
    def test_postgres_url_normalization(self):
        """Verify postgres:// is rewritten to postgresql:// while preserving postgresql:// and other schemes."""
        legacy_url = "postgres://postgres.abc:mypassword@aws-0-us-east-1.pooler.supabase.com:5432/postgres"
        expected = "postgresql://postgres.abc:mypassword@aws-0-us-east-1.pooler.supabase.com:5432/postgres"
        self.assertEqual(normalize_database_url(legacy_url), expected)

        # Already postgresql:// remains unchanged
        modern_url = "postgresql://user:pass@host:5432/db"
        self.assertEqual(normalize_database_url(modern_url), modern_url)

        # SQLite remains unchanged
        sqlite_url = "sqlite:///./compliance_demo.db"
        self.assertEqual(normalize_database_url(sqlite_url), sqlite_url)

        # None / empty returns None
        self.assertIsNone(normalize_database_url(None))
        self.assertEqual(normalize_database_url(""), "")

        # URL-encoded characters (like %25) decode properly
        encoded_url = "postgres://user:p%25ssword@host:5432/db"
        decoded = normalize_database_url(encoded_url)
        self.assertEqual(decoded, "postgresql://user:p%ssword@host:5432/db")

    # --------------------------------------------------------------------------
    # 2. SQLite Startup & Table Creation
    # --------------------------------------------------------------------------
    def test_sqlite_table_creation_and_session(self):
        """Verify all tables are created cleanly in SQLite and CRUD operates without errors."""
        policy = Policy(
            file_id="pol-test-123",
            filename="test_policy.pdf",
            status="completed",
            num_clauses=2,
            clauses=["Clause 1", "Clause 2"]
        )
        self.db.add(policy)
        self.db.commit()
        self.db.refresh(policy)

        queried = self.db.query(Policy).filter(Policy.file_id == "pol-test-123").first()
        self.assertIsNotNone(queried)
        self.assertEqual(queried.filename, "test_policy.pdf")
        self.assertEqual(len(queried.clauses), 2)

    # --------------------------------------------------------------------------
    # 3. Rule.value Compatibility (Numeric & Categorical String)
    # --------------------------------------------------------------------------
    def test_rule_model_stores_numeric_and_string_values(self):
        """Verify Rule ORM model accepts both numeric and categorical string values."""
        rule_num = Rule(
            rule_id="RULE_NUM01",
            file_id="file-01",
            source_clause="Amount must not exceed 10000",
            clause_index=0,
            entity="transaction",
            field="amount",
            operator="<=",
            value="10000",
            action="report"
        )
        rule_cat = Rule(
            rule_id="RULE_CAT01",
            file_id="file-01",
            source_clause="Status must not be FAILED",
            clause_index=1,
            entity="transaction",
            field="status",
            operator="!=",
            value="FAILED",
            action="block"
        )
        self.db.add_all([rule_num, rule_cat])
        self.db.commit()

        q_num = self.db.query(Rule).filter(Rule.rule_id == "RULE_NUM01").first()
        q_cat = self.db.query(Rule).filter(Rule.rule_id == "RULE_CAT01").first()

        self.assertEqual(q_num.value, "10000")
        self.assertEqual(q_cat.value, "FAILED")

    def test_rule_pydantic_schema_accepts_float_and_string(self):
        """Verify ExtractedRule and RuleResponse accept float, int, str, and None."""
        r1 = ExtractedRule(
            field="amount",
            operator="<=",
            value=10000.0,
            source_clause="amount <= 10000"
        )
        self.assertEqual(r1.value, 10000.0)

        r2 = ExtractedRule(
            field="status",
            operator="!=",
            value="FAILED",
            source_clause="status != FAILED"
        )
        self.assertEqual(r2.value, "FAILED")

        r3 = ExtractedRule(
            field="amount",
            operator=">",
            value="0",
            source_clause="amount > 0"
        )
        self.assertEqual(r3.value, "0")

        # RuleResponse validation
        resp = RuleResponse(
            id=1,
            rule_id="RULE_001",
            file_id="file-1",
            created_at=datetime.now(timezone.utc),
            source_clause="status != FAILED",
            field="status",
            operator="!=",
            value="FAILED"
        )
        self.assertEqual(resp.value, "FAILED")

    # --------------------------------------------------------------------------
    # 4. Numeric Rule Evaluation with Stringified Rule Values
    # --------------------------------------------------------------------------
    def test_numeric_operator_evaluation(self):
        """Verify >, >=, <, <= evaluate correctly when right-hand side is numeric or numeric string."""
        # amount > 0
        self.assertTrue(evaluate(">", 500, 0))
        self.assertTrue(evaluate(">", 500, "0"))
        self.assertTrue(evaluate(">", 500.5, "0"))
        self.assertFalse(evaluate(">", -250, "0"))
        self.assertFalse(evaluate(">", 0, "0"))

        # amount <= 10000
        self.assertTrue(evaluate("<=", 5000, 10000))
        self.assertTrue(evaluate("<=", 5000, "10000"))
        self.assertTrue(evaluate("<=", 10000, "10000"))
        self.assertTrue(evaluate("<=", 10000.0, "10000"))
        self.assertFalse(evaluate("<=", 12500, "10000"))
        self.assertFalse(evaluate("<=", 16000, "10000"))

        # Floats
        self.assertTrue(evaluate("<=", 99.99, "100.0"))
        self.assertFalse(evaluate("<=", 100.01, "100.0"))

    # --------------------------------------------------------------------------
    # 5. Categorical Rule Evaluation
    # --------------------------------------------------------------------------
    def test_categorical_operator_evaluation(self):
        """Verify == and != evaluate correctly on categorical string values."""
        # status != FAILED
        self.assertTrue(evaluate("!=", "ACTIVE", "FAILED"))
        self.assertTrue(evaluate("!=", "PENDING", "FAILED"))
        self.assertFalse(evaluate("!=", "FAILED", "FAILED"))

        # status == ACTIVE
        self.assertTrue(evaluate("==", "ACTIVE", "ACTIVE"))
        self.assertFalse(evaluate("==", "FAILED", "ACTIVE"))
        self.assertFalse(evaluate("==", "INACTIVE", "ACTIVE"))

    # --------------------------------------------------------------------------
    # 6. Row Evaluator with Stringified Persisted Rules
    # --------------------------------------------------------------------------
    def test_row_evaluator_integration(self):
        """Verify evaluate_row produces exact pass/fail assessments against simulated rows."""
        rule_amount = {"field": "amount", "operator": "<=", "value": "10000"}
        rule_status = {"field": "status", "operator": "!=", "value": "FAILED"}
        rule_pos = {"field": "amount", "operator": ">", "value": "0"}

        # Passing row
        row_pass = {"amount": 5000, "status": "ACTIVE"}
        self.assertTrue(evaluate_row(rule_amount, "amount", row_pass)["passed"])
        self.assertTrue(evaluate_row(rule_status, "status", row_pass)["passed"])
        self.assertTrue(evaluate_row(rule_pos, "amount", row_pass)["passed"])

        # Violating rows
        row_high_amount = {"amount": 12500, "status": "ACTIVE"}
        self.assertFalse(evaluate_row(rule_amount, "amount", row_high_amount)["passed"])

        row_failed_status = {"amount": 500, "status": "FAILED"}
        self.assertFalse(evaluate_row(rule_status, "status", row_failed_status)["passed"])

        row_negative_amount = {"amount": -250, "status": "ACTIVE"}
        self.assertFalse(evaluate_row(rule_pos, "amount", row_negative_amount)["passed"])

    # --------------------------------------------------------------------------
    # 7. rule_service.save_rules Persistence
    # --------------------------------------------------------------------------
    def test_save_rules_service(self):
        """Verify save_rules persists a realistic heterogeneous batch of rules."""
        extracted_batch = [
            {
                "field": "amount",
                "operator": "<=",
                "value": 10000,
                "action": "report",
                "source_clause": "Transactions above $10,000 must be reported."
            },
            {
                "field": "status",
                "operator": "!=",
                "value": "FAILED",
                "action": "block",
                "source_clause": "Transactions marked as FAILED must not be processed."
            },
            {
                "field": "amount",
                "operator": ">",
                "value": 0,
                "action": "flag",
                "source_clause": "Negative amount must be flagged."
            }
        ]

        saved = save_rules(self.db, "file-test-batch", extracted_batch)
        self.assertEqual(len(saved), 3)

        retrieved = get_rules_by_file(self.db, "file-test-batch")
        self.assertEqual(len(retrieved), 3)

        values = {r.field: r.value for r in retrieved}
        self.assertEqual(values["amount"], "0")  # last amount rule was 0
        self.assertEqual(values["status"], "FAILED")


if __name__ == "__main__":
    unittest.main()
