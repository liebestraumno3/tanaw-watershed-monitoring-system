import json
import logging
import os
import socket
import sqlite3
from dotenv import load_dotenv
from sqlalchemy import create_engine, event, ARRAY
from sqlalchemy.engine.url import make_url
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

load_dotenv()

logger = logging.getLogger(__name__)


def _resolve_database_url(raw_url: str, *, environment: str) -> str:
    """Resolve the SQLAlchemy database URL, probing Postgres in non-production."""
    if not raw_url:
        return "sqlite:///./tanaw_dev.db"
    if raw_url.startswith("postgresql"):
        if (environment or "").strip().lower() == "production":
            return raw_url
        parsed = make_url(raw_url)
        host = parsed.host or "localhost"
        port = int(parsed.port or 5432)
        try:
            sock = socket.create_connection((host, port), timeout=1.0)
            sock.close()
            return raw_url
        except (OSError, socket.timeout):
            logger.warning(
                "PostgreSQL at %s:%s is unreachable in %s; falling back to sqlite:///./tanaw_dev.db",
                host,
                port,
                environment,
            )
            return "sqlite:///./tanaw_dev.db"
    return raw_url


DATABASE_URL = _resolve_database_url(
    settings.database_url or os.getenv("DATABASE_URL", "sqlite:///./tanaw_dev.db"),
    environment=settings.environment,
)

@compiles(ARRAY, "sqlite")
def compile_array_sqlite(type_, compiler, **kw):
    return "TEXT"

sqlite3.register_adapter(list, json.dumps)
sqlite3.register_converter("json_list", json.loads)

def _parse_sqlite_geometry(val):
    if val is None:
        return None
    from shapely import wkb, wkt

    if isinstance(val, memoryview):
        val = bytes(val)
    if isinstance(val, (bytes, bytearray)):
        raw = bytes(val)
        if not raw:
            return None
        # Standard WKB/EWKB starts with endianness marker 0x00 or 0x01;
        # EWKT/WKT starts with ASCII letters (e.g., "SRID=", "POLYGON").
        if raw[0] in (0, 1):
            return wkb.loads(raw)
        try:
            text_val = raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            return wkb.loads(raw)
        if text_val.startswith("SRID="):
            text_val = text_val.split(";", 1)[1]
        try:
            return wkt.loads(text_val)
        except Exception:
            return wkb.loads(raw)

    text_val = str(val).strip()
    if not text_val:
        return None
    if text_val.startswith("SRID="):
        text_val = text_val.split(";", 1)[1]
    try:
        return wkt.loads(text_val)
    except Exception:
        return wkb.loads(text_val, hex=True)


def _sqlite_intersects(a, b):
    if a is None or b is None:
        return None
    geom_a = _parse_sqlite_geometry(a)
    geom_b = _parse_sqlite_geometry(b)
    if geom_a is None or geom_b is None:
        return None
    if not geom_a.is_valid:
        geom_a = geom_a.buffer(0)
    if not geom_b.is_valid:
        geom_b = geom_b.buffer(0)
    return 1 if geom_a.intersects(geom_b) else 0


def _to_ewkb(val):
    if val is None:
        return None
    from shapely import wkb
    try:
        geom = _parse_sqlite_geometry(val)
        if geom is None:
            return None
        return wkb.dumps(geom, srid=4326)
    except Exception as e:
        print(f"ERROR IN _to_ewkb: val={val!r}, exc={e!r}")
        raise


def setup_sqlite_spatial(dbapi_connection, connection_record):
    if isinstance(dbapi_connection, sqlite3.Connection):
        dbapi_connection.create_function("RecoverGeometryColumn", 5, lambda *args: 1)
        dbapi_connection.create_function("DiscardGeometryColumn", 2, lambda *args: 1)
        dbapi_connection.create_function("CreateSpatialIndex", 2, lambda *args: 1)
        dbapi_connection.create_function("InitSpatialMetaData", 1, lambda *args: 1)
        dbapi_connection.create_function(
            "GeomFromEWKT",
            1,
            lambda wkt_str: wkt_str.encode("utf-8") if isinstance(wkt_str, str) else wkt_str,
        )
        dbapi_connection.create_function(
            "ST_GeomFromEWKT",
            1,
            lambda wkt_str: wkt_str.encode("utf-8") if isinstance(wkt_str, str) else wkt_str,
        )
        dbapi_connection.create_function(
            "GeomFromWKB",
            -1,
            lambda b, *_: bytes(b) if b is not None else None,
        )
        dbapi_connection.create_function(
            "ST_GeomFromWKB",
            -1,
            lambda b, *_: bytes(b) if b is not None else None,
        )
        dbapi_connection.create_function(
            "GeomFromText",
            -1,
            lambda wkt_str, *_: wkt_str.encode("utf-8") if isinstance(wkt_str, str) else wkt_str,
        )
        dbapi_connection.create_function(
            "ST_GeomFromText",
            -1,
            lambda wkt_str, *_: wkt_str.encode("utf-8") if isinstance(wkt_str, str) else wkt_str,
        )
        dbapi_connection.create_function("AsBinary", 1, lambda b: b)
        dbapi_connection.create_function("AsEWKB", 1, _to_ewkb)
        dbapi_connection.create_function("ST_Intersects", 2, _sqlite_intersects)


connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)

if DATABASE_URL.startswith("sqlite"):
    event.listen(engine, "connect", setup_sqlite_spatial)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
