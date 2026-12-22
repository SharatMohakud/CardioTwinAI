"""agent execution logs and health monitoring events

Revision ID: 0003
Revises: 0002

Only adds tables. Downgrading removes only these two tables and what is saved in them.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql')


def upgrade() -> None:
    op.create_table('agent_execution_logs',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('run_id', sa.String(length=36), nullable=False),
    sa.Column('query', sa.Text(), nullable=False),
    sa.Column('patient_id', sa.Integer(), nullable=True),
    sa.Column('intents', JSON, nullable=False),
    sa.Column('agents', JSON, nullable=False),
    sa.Column('trace', JSON, nullable=False),
    sa.Column('errors', JSON, nullable=False),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('classifier', sa.String(length=20), nullable=False),
    sa.Column('duration_ms', sa.Double(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("status IN ('running', 'ok', 'partial', 'failed', 'fallback')", name=op.f('ck_agent_execution_logs_status_valid')),
    sa.ForeignKeyConstraint(['patient_id'], ['patients.id'], name=op.f('fk_agent_execution_logs_patient_id_patients'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_agent_execution_logs')),
    sa.UniqueConstraint('run_id', name=op.f('uq_agent_execution_logs_run_id'))
    )
    op.create_index(op.f('ix_agent_execution_logs_patient_id'), 'agent_execution_logs', ['patient_id'], unique=False)
    op.create_table('health_monitoring_events',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('patient_id', sa.Integer(), nullable=False),
    sa.Column('agent_log_id', sa.Integer(), nullable=True),
    sa.Column('event_type', sa.String(length=30), nullable=False),
    sa.Column('severity', sa.String(length=10), nullable=False),
    sa.Column('parameter', sa.String(length=50), nullable=True),
    sa.Column('value', sa.String(length=200), nullable=True),
    sa.Column('threshold', sa.String(length=100), nullable=True),
    sa.Column('message', sa.Text(), nullable=False),
    sa.Column('value_source', sa.String(length=20), nullable=False),
    sa.Column('rules_version', sa.Integer(), nullable=False),
    sa.Column('measured_at', sa.DateTime(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("severity IN ('info', 'warning', 'critical')", name=op.f('ck_health_monitoring_events_severity_valid')),
    sa.ForeignKeyConstraint(['agent_log_id'], ['agent_execution_logs.id'], name=op.f('fk_health_monitoring_events_agent_log_id_agent_execution_logs'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['patient_id'], ['patients.id'], name=op.f('fk_health_monitoring_events_patient_id_patients'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_health_monitoring_events'))
    )
    op.create_index(op.f('ix_health_monitoring_events_agent_log_id'), 'health_monitoring_events', ['agent_log_id'], unique=False)
    op.create_index(op.f('ix_health_monitoring_events_patient_id'), 'health_monitoring_events', ['patient_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_health_monitoring_events_patient_id'), table_name='health_monitoring_events')
    op.drop_index(op.f('ix_health_monitoring_events_agent_log_id'), table_name='health_monitoring_events')
    op.drop_table('health_monitoring_events')
    op.drop_index(op.f('ix_agent_execution_logs_patient_id'), table_name='agent_execution_logs')
    op.drop_table('agent_execution_logs')
