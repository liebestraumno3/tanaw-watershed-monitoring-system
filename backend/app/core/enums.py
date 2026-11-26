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


class ThreatTier(str, enum.Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    IMMINENT = "imminent"


class CorridorType(str, enum.Enum):
    HIGHWAY = "highway"
    PROVINCIAL_ROAD = "provincial_road"
    LOGGING_TRAIL = "logging_trail"
    RIVER_ACCESS = "river_access"


class RunoffRiskTier(str, enum.Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class EnvironmentalAlertType(str, enum.Enum):
    EROSION_LANDSLIDE = "erosion_landslide"
    MICROCLIMATE_DEGRADATION = "microclimate_degradation"
