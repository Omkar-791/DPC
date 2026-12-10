from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.config import settings

# ── Step 1: Connection ────────────────────────────────────────────────────────
# DATABASE_URL is read from backend/.env
# Format: postgresql://user:password@host:5432/postgres
# Supabase uses a connection pooler URL (aws-*.pooler.supabase.com:5432)
# sslmode=require is mandatory for Supabase connections
if settings.DATABASE_URL:
    engine = create_engine(
        settings.DATABASE_URL,
        connect_args={
            "sslmode": "require",
            "connect_timeout": 10
        },
        pool_pre_ping=True,  # tests connection health before each use
        echo=False           # Production: SQL parameter dumps silenced
    )
else:
    # Offline Demo Fallback: local SQLite database (no PostgreSQL required)
    engine = create_engine(
        "sqlite:///./compliance_demo.db",
        connect_args={"check_same_thread": False},
        pool_pre_ping=True,
        echo=False
    )

# SessionLocal is a factory — each request gets its own session via get_db()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
