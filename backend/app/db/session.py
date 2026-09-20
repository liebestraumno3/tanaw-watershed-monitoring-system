import json
import os
import sqlite3
from dotenv import load_dotenv
from sqlalchemy import create_engine, event, ARRAY
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

load_dotenv()

DATABASE_URL = settings.database_url or os.getenv("DATABASE_URL", "sqlite:///./tanaw_dev.db")

# If configured for PostgreSQL but local daemon is not reachable, fall back to SQLite dev DB
if DATABASE_URL.startswith("postgresql"):
    import socket
    try:
        sock = socket.create_connection(("localhost", 5432), timeout=0.5)
        sock.close()
    except (OSError, socket.timeout):
        DATABASE_URL = "sqlite:///./tanaw_dev.db"

@compiles(ARRAY, "sqlite")
def compile_array_sqlite(type_, compiler, **kw):
    return "TEXT"

sqlite3.register_adapter(list, json.dumps)
sqlite3.register_converter("json_list", json.loads)

def _to_ewkb(val):
    if val is None:
        return None
    from shapely import wkb, wkt
    try:
        s = val.decode("utf-8") if isinstance(val, bytes) else str(val)
        if s.startswith("SRID="):
            s = s.split(";", 1)[1]
        geom = wkt.loads(s)
        return wkb.dumps(geom, srid=4326)
    except Exception as e:
        print(f"ERROR IN _to_ewkb: val={val!r}, exc={e!r}")
        raise

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)

if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def setup_sqlite_spatial(dbapi_connection, connection_record):
        if isinstance(dbapi_connection, sqlite3.Connection):
            dbapi_connection.create_function("RecoverGeometryColumn", 5, lambda *args: 1)
            dbapi_connection.create_function("DiscardGeometryColumn", 2, lambda *args: 1)
            dbapi_connection.create_function("CreateSpatialIndex", 2, lambda *args: 1)
            dbapi_connection.create_function("InitSpatialMetaData", 1, lambda *args: 1)
            dbapi_connection.create_function("GeomFromEWKT", 1, lambda wkt_str: wkt_str.encode("utf-8") if isinstance(wkt_str, str) else wkt_str)
            dbapi_connection.create_function("AsBinary", 1, lambda b: b)
            dbapi_connection.create_function("AsEWKB", 1, _to_ewkb)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
