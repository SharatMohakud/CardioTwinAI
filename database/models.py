"""SQLAlchemy models.

Measured data (datasets, patients, clinical_records, ecg_records) is kept apart from what
models and simulations produce (digital_twin_states, simulation_runs, cardiac_risk_predictions).
Simulations only ever insert into the second group; they never change measured rows.
Agent runs and monitoring events (migration 0003) are also kept apart from measured data.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Double,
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
    app_measurements: Mapped[list[AppMeasurement]] = relationship(back_populates="patient")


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


class DigitalTwinState(Base):
    """A saved twin: a baseline built from measurements, or a what-if scenario derived from one."""

    __tablename__ = "digital_twin_states"
    __table_args__ = (CheckConstraint("kind IN ('baseline', 'scenario')", name="kind_valid"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(20))
    # Every parameter with value, unit, source, source_dataset, timestamp and note.
    state: Mapped[dict] = mapped_column(JsonType)
    built_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class SimulationRun(Base):
    """One what-if scenario: the changes, the assumptions and the two states compared."""

    __tablename__ = "simulation_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"), index=True
    )
    baseline_state_id: Mapped[int] = mapped_column(
        ForeignKey("digital_twin_states.id", ondelete="CASCADE")
    )
    scenario_state_id: Mapped[int] = mapped_column(
        ForeignKey("digital_twin_states.id", ondelete="CASCADE")
    )
    changes: Mapped[list] = mapped_column(JsonType)
    assumptions: Mapped[list] = mapped_column(JsonType)
    risk_difference: Mapped[float | None] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    baseline_state: Mapped[DigitalTwinState] = relationship(foreign_keys=[baseline_state_id])
    scenario_state: Mapped[DigitalTwinState] = relationship(foreign_keys=[scenario_state_id])
    predictions: Mapped[list[CardiacRiskPrediction]] = relationship(back_populates="simulation_run")


class CardiacRiskPrediction(Base):
    """A risk model output. 'simulated' means it was made from what-if values, so it needs a run."""

    __tablename__ = "cardiac_risk_predictions"
    __table_args__ = (
        CheckConstraint("source IN ('predicted', 'simulated')", name="source_valid"),
        CheckConstraint(
            "source = 'predicted' OR simulation_run_id IS NOT NULL", name="simulated_needs_run"
        ),
        CheckConstraint("probability BETWEEN 0 AND 1", name="probability_valid"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"), index=True
    )
    twin_state_id: Mapped[int | None] = mapped_column(
        ForeignKey("digital_twin_states.id", ondelete="CASCADE")
    )
    simulation_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("simulation_runs.id", ondelete="CASCADE"), index=True
    )
    source: Mapped[str] = mapped_column(String(20))
    probability: Mapped[float] = mapped_column(Double)
    predicted_label: Mapped[str] = mapped_column(String(30))
    model_name: Mapped[str] = mapped_column(String(100))
    model_version: Mapped[str] = mapped_column(String(50))
    input_features: Mapped[dict] = mapped_column(JsonType)
    imputed_features: Mapped[list] = mapped_column(JsonType)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    twin_state: Mapped[DigitalTwinState | None] = relationship()
    simulation_run: Mapped[SimulationRun | None] = relationship(back_populates="predictions")


class AgentExecutionLog(Base):
    """One question answered by the agent graph: route, trace, errors and timing."""

    __tablename__ = "agent_execution_logs"
    __table_args__ = (
        CheckConstraint("status IN ('running', 'ok', 'partial', 'failed', 'fallback')", name="status_valid"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(String(36), unique=True)
    query: Mapped[str] = mapped_column(Text)
    patient_id: Mapped[int | None] = mapped_column(
        ForeignKey("patients.id", ondelete="SET NULL"), index=True
    )
    intents: Mapped[list] = mapped_column(JsonType)
    agents: Mapped[list] = mapped_column(JsonType)
    trace: Mapped[list] = mapped_column(JsonType)
    errors: Mapped[list] = mapped_column(JsonType)
    status: Mapped[str] = mapped_column(String(20))
    classifier: Mapped[str] = mapped_column(String(20))  # "rules"; an LLM name if one is added later
    duration_ms: Mapped[float | None] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class HealthMonitoringEvent(Base):
    """A monitoring finding about measured data. Educational flags, not clinical alerts."""

    __tablename__ = "health_monitoring_events"
    __table_args__ = (
        CheckConstraint("severity IN ('info', 'warning', 'critical')", name="severity_valid"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"), index=True
    )
    agent_log_id: Mapped[int | None] = mapped_column(
        ForeignKey("agent_execution_logs.id", ondelete="CASCADE"), index=True
    )
    event_type: Mapped[str] = mapped_column(String(30))
    severity: Mapped[str] = mapped_column(String(10))
    parameter: Mapped[str | None] = mapped_column(String(50))
    value: Mapped[str | None] = mapped_column(String(200))  # stored as text: numbers, yes/no or words
    threshold: Mapped[str | None] = mapped_column(String(100))
    message: Mapped[str] = mapped_column(Text)
    value_source: Mapped[str] = mapped_column(String(20))
    rules_version: Mapped[int]
    measured_at: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class AppMeasurement(Base):
    """A measurement entered through the API for an app patient. Dataset rows are never written here.

    Column names match the digital twin parameters. Every value is optional; ranges are checked by the API.
    """

    __tablename__ = "app_measurements"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"), index=True
    )
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    age: Mapped[float | None] = mapped_column(Double)
    chest_pain_type: Mapped[int | None]
    systolic_bp: Mapped[float | None] = mapped_column(Double)
    diastolic_bp: Mapped[float | None] = mapped_column(Double)
    cholesterol: Mapped[float | None] = mapped_column(Double)
    fasting_blood_sugar_high: Mapped[bool | None]
    fasting_glucose: Mapped[float | None] = mapped_column(Double)
    resting_ecg: Mapped[int | None]
    max_heart_rate: Mapped[float | None] = mapped_column(Double)
    exercise_angina: Mapped[bool | None]
    st_depression: Mapped[float | None] = mapped_column(Double)
    heart_rate: Mapped[float | None] = mapped_column(Double)
    spo2: Mapped[float | None] = mapped_column(Double)
    height: Mapped[float | None] = mapped_column(Double)
    weight: Mapped[float | None] = mapped_column(Double)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    patient: Mapped[Patient] = relationship(back_populates="app_measurements")


class EcgUpload(Base):
    """An ECG file uploaded through the API: where it is stored and what it contains."""

    __tablename__ = "ecg_uploads"
    __table_args__ = (CheckConstraint("file_format IN ('wfdb', 'npy')", name="file_format_valid"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    upload_id: Mapped[str] = mapped_column(String(36), unique=True)
    patient_id: Mapped[int | None] = mapped_column(
        ForeignKey("patients.id", ondelete="SET NULL"), index=True
    )
    file_format: Mapped[str] = mapped_column(String(10))
    original_names: Mapped[list] = mapped_column(JsonType)
    stored_path: Mapped[str] = mapped_column(String(300))  # relative to DATA_DIR
    sampling_rate: Mapped[int]
    samples: Mapped[int]
    leads: Mapped[int]
    size_bytes: Mapped[int]
    sha256: Mapped[str] = mapped_column(String(64))
    analysis: Mapped[dict | None] = mapped_column(JsonType)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
