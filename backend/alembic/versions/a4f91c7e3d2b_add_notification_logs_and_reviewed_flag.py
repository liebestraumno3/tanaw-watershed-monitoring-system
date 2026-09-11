"""add notification_logs table and degradation_events.reviewed flag

Revision ID: a4f91c7e3d2b
Revises: dc86dd150cfb
Create Date: 2026-09-05 14:12:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a4f91c7e3d2b'
down_revision: Union[str, None] = 'dc86dd150cfb'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        'degradation_events',
        sa.Column('reviewed', sa.Boolean(), nullable=False, server_default=sa.false()),
    )

    op.create_table(
        'notification_logs',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('event_id', sa.Integer(), nullable=False),
        sa.Column('channel', sa.String(), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('simulated', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('sent_at', sa.DateTime(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['event_id'], ['degradation_events.id'], ),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(
        'ix_notification_logs_event_id',
        'notification_logs',
        ['event_id'],
        unique=False,
    )
    op.create_index(
        'ix_notification_logs_channel',
        'notification_logs',
        ['channel'],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index('ix_notification_logs_channel', table_name='notification_logs')
    op.drop_index('ix_notification_logs_event_id', table_name='notification_logs')
    op.drop_table('notification_logs')
    op.drop_column('degradation_events', 'reviewed')
