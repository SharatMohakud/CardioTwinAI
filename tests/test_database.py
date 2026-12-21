"""Phase 2 database tests, using synthetic rows.

They run on in-memory SQLite by default. To also run them on PostgreSQL, set
TEST_DATABASE_URL to an EMPTY throwaway database: its tables are created and dropped.
"""
from __future__ import annotations

import os

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, event, func, inspect, select
from sqlalchemy.exc import IntegrityError

from config.settings import PROJECT_ROOT, get_settings
from data_engineering import heart_disease, ptbxl
from database.loaders import DatasetAlreadyLoadedError, load_heart_disease, load_ptbxl
from database.models import Base, ClinicalRecord, Dataset, EcgRecord, Patient
from database.session import session_scope
from tests.synthetic import write_heart_disease, write_ptbxl

POSTGRES_URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(not POSTGRES_URL, reason="TEST_DATABASE_URL is not set")


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=needs_postgres)])
def engine(request):
    if request.param == "sqlite":
        engine = create_engine("sqlite://")
        # SQLite only enforces foreign keys and cascades when asked to.
        event.listen(engine, "connect", lambda c, _: c.execute("PRAGMA foreign_keys=ON"))
    else:
        engine = create_engine(POSTGRES_URL)
        assert not inspect(engine).get_table_names(), "TEST_DATABASE_URL must be an empty database"
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def heart(tmp_path):
    return heart_disease.build(write_heart_disease(tmp_path / "heart"))[0]


@pytest.fixture
def ecg(tmp_path):
    return ptbxl.build(write_ptbxl(tmp_path / "ecg"))[0]


def count(session, model) -> int:
    return session.scalar(select(func.count()).select_from(model))


def test_load_heart_disease(engine, heart) -> None:
    with session_scope(engine) as session:
        assert load_heart_disease(session, heart, is_synthetic=True) == 6
    with session_scope(engine) as session:
        assert session.scalar(select(Dataset)).is_synthetic is True
        record = session.scalar(
            select(ClinicalRecord).join(Patient).where(Patient.external_id == "va_long_beach-0001")
        )
        assert (record.age, record.resting_bp, record.exercise_angina) == (66, None, None)
        assert record.has_disease is True
        assert record.patient.sex == "male"


def test_load_ptbxl_groups_records_by_patient(engine, ecg) -> None:
    with session_scope(engine) as session:
        assert load_ptbxl(session, ecg, is_synthetic=True) == 3
    with session_scope(engine) as session:
        assert count(session, Patient) == 2
        patient = session.scalar(select(Patient).where(Patient.external_id == "100"))
        assert patient.sex == "female"
        first = min(patient.ecg_records, key=lambda record: record.recorded_at)
        assert first.superclasses == ["NORM"]
        assert first.scp_codes == {"NORM": 100.0, "SR": 0.0}
        assert first.height_cm is None


def test_datasets_do_not_share_patients(engine, heart, ecg) -> None:
    with session_scope(engine) as session:
        load_heart_disease(session, heart, is_synthetic=True)
        load_ptbxl(session, ecg, is_synthetic=True)
    with session_scope(engine) as session:
        assert count(session, Patient) == 6 + 2
        for patient in session.scalars(select(Patient)):
            assert not (patient.clinical_records and patient.ecg_records)


def test_reload_needs_replace_and_does_not_duplicate(engine, heart) -> None:
    with session_scope(engine) as session:
        load_heart_disease(session, heart, is_synthetic=True)
    with pytest.raises(DatasetAlreadyLoadedError), session_scope(engine) as session:
        load_heart_disease(session, heart, is_synthetic=True)
    with session_scope(engine) as session:
        load_heart_disease(session, heart, replace=True, is_synthetic=True)
    with session_scope(engine) as session:
        assert (count(session, Dataset), count(session, ClinicalRecord)) == (1, 6)


def test_failed_load_leaves_nothing_behind(engine, heart) -> None:
    heart.loc[5, "age"] = 400
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        load_heart_disease(session, heart, is_synthetic=True)
    with session_scope(engine) as session:
        assert count(session, Dataset) == count(session, Patient) == 0


@needs_postgres
def test_migrations_match_models_and_can_be_undone(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", POSTGRES_URL)
    get_settings.cache_clear()
    config = Config(PROJECT_ROOT / "alembic.ini")
    engine = create_engine(POSTGRES_URL)
    try:
        command.upgrade(config, "head")
        assert set(Base.metadata.tables) <= set(inspect(engine).get_table_names())
        command.check(config)  # fails if the models have changed without a migration
        command.downgrade(config, "base")
        assert inspect(engine).get_table_names() == ["alembic_version"]
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql("DROP TABLE IF EXISTS alembic_version")
        engine.dispose()
        get_settings.cache_clear()


def test_ecg_table_stores_paths_not_signals() -> None:
    columns = set(EcgRecord.__table__.columns.keys())
    assert {"path_100hz", "path_500hz"} <= columns
    assert "signal" not in columns
