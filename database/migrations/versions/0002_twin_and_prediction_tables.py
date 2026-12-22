"""digital twin, simulation and risk prediction tables

Revision ID: 0002
Revises: 0001

Only adds tables. The measured-data tables of 0001 are not changed, and downgrading
removes only these three tables (with the saved twins, runs and predictions in them).
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql')


def upgrade() -> None:
    op.create_table('digital_twin_states',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('patient_id', sa.Integer(), nullable=False),
    sa.Column('kind', sa.String(length=20), nullable=False),
    sa.Column('state', JSON, nullable=False),
    sa.Column('built_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("kind IN ('baseline', 'scenario')", name=op.f('ck_digital_twin_states_kind_valid')),
    sa.ForeignKeyConstraint(['patient_id'], ['patients.id'], name=op.f('fk_digital_twin_states_patient_id_patients'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_digital_twin_states'))
    )
    op.create_index(op.f('ix_digital_twin_states_patient_id'), 'digital_twin_states', ['patient_id'], unique=False)
    op.create_table('simulation_runs',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('patient_id', sa.Integer(), nullable=False),
    sa.Column('baseline_state_id', sa.Integer(), nullable=False),
    sa.Column('scenario_state_id', sa.Integer(), nullable=False),
    sa.Column('changes', JSON, nullable=False),
    sa.Column('assumptions', JSON, nullable=False),
    sa.Column('risk_difference', sa.Double(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['baseline_state_id'], ['digital_twin_states.id'], name=op.f('fk_simulation_runs_baseline_state_id_digital_twin_states'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['patient_id'], ['patients.id'], name=op.f('fk_simulation_runs_patient_id_patients'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['scenario_state_id'], ['digital_twin_states.id'], name=op.f('fk_simulation_runs_scenario_state_id_digital_twin_states'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_simulation_runs'))
    )
    op.create_index(op.f('ix_simulation_runs_patient_id'), 'simulation_runs', ['patient_id'], unique=False)
    op.create_table('cardiac_risk_predictions',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('patient_id', sa.Integer(), nullable=False),
    sa.Column('twin_state_id', sa.Integer(), nullable=True),
    sa.Column('simulation_run_id', sa.Integer(), nullable=True),
    sa.Column('source', sa.String(length=20), nullable=False),
    sa.Column('probability', sa.Double(), nullable=False),
    sa.Column('predicted_label', sa.String(length=30), nullable=False),
    sa.Column('model_name', sa.String(length=100), nullable=False),
    sa.Column('model_version', sa.String(length=50), nullable=False),
    sa.Column('input_features', JSON, nullable=False),
    sa.Column('imputed_features', JSON, nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("source = 'predicted' OR simulation_run_id IS NOT NULL", name=op.f('ck_cardiac_risk_predictions_simulated_needs_run')),
    sa.CheckConstraint("source IN ('predicted', 'simulated')", name=op.f('ck_cardiac_risk_predictions_source_valid')),
    sa.CheckConstraint('probability BETWEEN 0 AND 1', name=op.f('ck_cardiac_risk_predictions_probability_valid')),
    sa.ForeignKeyConstraint(['patient_id'], ['patients.id'], name=op.f('fk_cardiac_risk_predictions_patient_id_patients'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['simulation_run_id'], ['simulation_runs.id'], name=op.f('fk_cardiac_risk_predictions_simulation_run_id_simulation_runs'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['twin_state_id'], ['digital_twin_states.id'], name=op.f('fk_cardiac_risk_predictions_twin_state_id_digital_twin_states'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_cardiac_risk_predictions'))
    )
    op.create_index(op.f('ix_cardiac_risk_predictions_patient_id'), 'cardiac_risk_predictions', ['patient_id'], unique=False)
    op.create_index(op.f('ix_cardiac_risk_predictions_simulation_run_id'), 'cardiac_risk_predictions', ['simulation_run_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_cardiac_risk_predictions_simulation_run_id'), table_name='cardiac_risk_predictions')
    op.drop_index(op.f('ix_cardiac_risk_predictions_patient_id'), table_name='cardiac_risk_predictions')
    op.drop_table('cardiac_risk_predictions')
    op.drop_index(op.f('ix_simulation_runs_patient_id'), table_name='simulation_runs')
    op.drop_table('simulation_runs')
    op.drop_index(op.f('ix_digital_twin_states_patient_id'), table_name='digital_twin_states')
    op.drop_table('digital_twin_states')
