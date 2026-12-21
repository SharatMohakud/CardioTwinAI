"""SQLAlchemy models for measured data.

Tables for predictions, simulations and agent logs are added by later migrations,
in the phases that define their contents. They must not be mixed into these tables,
which only hold measured data (or synthetic test data, flagged on the dataset).
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Explicit constraint names keep Alembic migrations predictable.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# JSONB on PostgreSQL, plain JSON on SQLite (used by the fast tests).
JsonType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Dataset(Base):
    """Where a group of records came from, with its licence."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(primary_key=True)
    key: Mapped[str] = mapped_column(String(50), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    version: Mapped[str] = mapped_column(String(50))
    licence: Mapped[str] = mapped_column(String(100))
    homepage: Mapped[str] = mapped_column(String(500))
    is_synthetic: Mapped[bool] = mapped_column(default=False)
    loaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    patients: Mapped[list[Patient]] = relationship(back_populates="dataset")


class Patient(Base):
    """A person within ONE dataset. The same external_id in two datasets is not one person."""

    __tablename__ = "patients"
    __table_args__ = (
        UniqueConstraint("dataset_id", "external_id"),
        CheckConstraint("sex IN ('male', 'female')", name="sex_valid"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    external_id: Mapped[str] = mapped_column(String(50))
    sex: Mapped[str] = mapped_column(String(10))

    dataset: Mapped[Dataset] = relationship(back_populates="patients")
    clinical_records: Mapped[list[ClinicalRecord]] = relationship(back_populates="patient")
    ecg_records: Mapped[list[EcgRecord]] = relationship(back_populates="patient")


class ClinicalRecord(Base):
    """Clinical measurements from UCI Heart Disease. Codes are listed in docs/DATABASE.md."""

    __tablename__ = "clinical_records"
    __table_args__ = (
        CheckConstraint("age BETWEEN 0 AND 120", name="age_valid"),
        CheckConstraint("diagnosis_num BETWEEN 0 AND 4", name="diagnosis_num_valid"),
        CheckConstraint("resting_bp > 0", name="resting_bp_positive"),
        CheckConstraint("cholesterol > 0", name="cholesterol_positive"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"), index=True
    )
    site: Mapped[str] = mapped_column(String(50))
    age: Mapped[int]
    chest_pain_type: Mapped[int | None]
    resting_bp: Mapped[int | None]
    cholesterol: Mapped[int | None]
    fasting_blood_sugar_high: Mapped[bool | None]
    resting_ecg: Mapped[int | None]
    max_heart_rate: Mapped[int | None]
    exercise_angina: Mapped[bool | None]
    st_depression: Mapped[float | None]
    st_slope: Mapped[int | None]
    major_vessels: Mapped[int | None]
    thal: Mapped[int | None]
    diagnosis_num: Mapped[int]
    has_disease: Mapped[bool]
    is_duplicate: Mapped[bool] = mapped_column(default=False)

    patient: Mapped[Patient] = relationship(back_populates="clinical_records")


class EcgRecord(Base):
    """ECG metadata from PTB-XL. The signal itself stays in files."""

    __tablename__ = "ecg_records"
    __table_args__ = (
        UniqueConstraint("patient_id", "external_id"),
        CheckConstraint("age BETWEEN 0 AND 120", name="age_valid"),
        CheckConstraint("strat_fold BETWEEN 1 AND 10", name="strat_fold_valid"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"), index=True
    )
    external_id: Mapped[str] = mapped_column(String(50))
    age: Mapped[int | None]
    age_over_89: Mapped[bool] = mapped_column(default=False)
    height_cm: Mapped[float | None]
    weight_kg: Mapped[float | None]
    recorded_at: Mapped[datetime]
    scp_codes: Mapped[dict[str, float]] = mapped_column(JsonType)
    superclasses: Mapped[list[str]] = mapped_column(JsonType)
    report: Mapped[str | None] = mapped_column(Text)
    validated_by_human: Mapped[bool]
    strat_fold: Mapped[int] = mapped_column(index=True)
    path_100hz: Mapped[str] = mapped_column(String(200))
    path_500hz: Mapped[str] = mapped_column(String(200))

    patient: Mapped[Patient] = relationship(back_populates="ecg_records")
