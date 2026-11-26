function toTitleCaseFromSnake(value: string): string {
  return value
    .trim()
    .split(/[_\s-]+/)
    .filter((segment) => segment.length > 0)
    .map((segment) => segment.charAt(0).toUpperCase() + segment.slice(1).toLowerCase())
    .join(' ');
}

export function formatStatusLabel(status: string | null | undefined): string {
  if (!status) {
    return 'Unknown';
  }
  const key = status.trim().toLowerCase();
  const labels: Record<string, string> = {
    new: 'New',
    under_review: 'Under Review',
    confirmed: 'Confirmed',
    dismissed: 'Dismissed',
    false_positive: 'False Positive',
    pending: 'Pending',
    notified: 'Notified',
    acknowledged: 'Acknowledged',
    normal: 'Normal',
    watch: 'Watch',
    elevated: 'Elevated',
    low: 'Low',
    moderate: 'Moderate',
    high: 'High',
    critical: 'Critical',
    imminent: 'Imminent',
    mild: 'Mild',
    severe: 'Severe',
  };
  return labels[key] ?? toTitleCaseFromSnake(status);
}

export function formatDetectorLabel(layer: string | null | undefined): string {
  if (!layer) {
    return 'Unspecified Detector';
  }
  const key = layer.trim().toLowerCase();
  const labels: Record<string, string> = {
    both: 'Dual-Layer Confirmed (Rule + Random Forest)',
    random_forest: 'Random Forest Classifier',
    rule_based: 'Rule-Based Threshold',
  };
  return labels[key] ?? toTitleCaseFromSnake(layer);
}

export function formatDetectorShortBadge(
  layer: string | null | undefined
): 'BOTH' | 'RF' | 'RULE' {
  const key = (layer ?? '').trim().toLowerCase();
  if (key === 'both') {
    return 'BOTH';
  }
  if (key === 'random_forest') {
    return 'RF';
  }
  return 'RULE';
}

export function formatMunicipalityLabel(
  municipality: string | null | undefined
): string {
  if (!municipality) {
    return 'Angat Watershed Reserve';
  }
  const key = municipality.trim().toLowerCase();
  const labels: Record<string, string> = {
    all: 'All Reserve Sectors',
    norzagaray: 'Norzagaray, Bulacan',
    drt: 'Doña Remedios Trinidad',
    san_jose_del_monte: 'San Jose del Monte',
  };
  return labels[key] ?? toTitleCaseFromSnake(municipality);
}

export function formatMunicipalityShort(
  municipality: string | null | undefined
): string {
  if (!municipality) {
    return 'Angat Basin';
  }
  const key = municipality.trim().toLowerCase();
  const labels: Record<string, string> = {
    all: 'All Sectors',
    norzagaray: 'Norzagaray',
    drt: 'DRT',
    san_jose_del_monte: 'SJDM',
  };
  return labels[key] ?? toTitleCaseFromSnake(municipality);
}

export function formatThreatDriver(driver: string | null | undefined): string {
  if (!driver) {
    return 'Composite Factor';
  }
  const key = driver.trim().toLowerCase();
  const labels: Record<string, string> = {
    road_proximity: 'Road Access Proximity',
    clearing_proximity: 'Active Clearing Front',
    slope_accessibility: 'Accessible Terrain Slope',
    edge_thinning: 'Canopy Edge Thinning',
  };
  return labels[key] ?? toTitleCaseFromSnake(driver);
}

export function formatScenarioLabel(scenario: string | null | undefined): string {
  if (!scenario) {
    return 'Standard Monsoon Scenario';
  }
  const key = scenario.trim().toLowerCase();
  const labels: Record<string, string> = {
    moderate_monsoon: 'Moderate Monsoon (100 mm / 6 hr)',
    habagat_heavy: 'Habagat Heavy / PAGASA Red (200 mm / 6 hr)',
    extreme_typhoon: 'Extreme Typhoon Class (350 mm / 6 hr)',
    custom: 'Custom Rainfall Scenario',
  };
  return labels[key] ?? toTitleCaseFromSnake(scenario);
}
