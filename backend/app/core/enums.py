import enum


class Municipality(str, enum.Enum):
    NORZAGARAY = "norzagaray"
    DRT = "drt"
    SAN_JOSE_DEL_MONTE = "san_jose_del_monte"


class DetectorLayer(str, enum.Enum):
    RULE_BASED = "rule_based"
    RANDOM_FOREST = "random_forest"
    BOTH = "both"


class EventStatus(str, enum.Enum):
    NEW = "new"
    UNDER_REVIEW = "under_review"
    CONFIRMED = "confirmed"
    DISMISSED = "dismissed"
    FALSE_POSITIVE = "false_positive"


class AlertSeverity(str, enum.Enum):
    NORMAL = "normal"
    WATCH = "watch"
    ELEVATED = "elevated"


class AlertStatus(str, enum.Enum):
    PENDING = "pending"
    NOTIFIED = "notified"
    ACKNOWLEDGED = "acknowledged"


class ProcessingStatus(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETE = "complete"
    FAILED = "failed"


class Office(str, enum.Enum):
    PDRRMO = "pdrrmo"
    DRRMO = "drrmo"
    DENR = "denr"
