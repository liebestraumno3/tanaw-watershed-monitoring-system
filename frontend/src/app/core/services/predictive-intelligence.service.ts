import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { GeoJsonGeometry } from '../utils/geo.utils';

export type ThreatTier = 'low' | 'moderate' | 'high' | 'imminent';
export type RunoffRiskTier = 'low' | 'moderate' | 'high' | 'critical';
export type AlertSeverity = 'normal' | 'watch' | 'elevated';
export type AlertStatus = 'pending' | 'notified' | 'acknowledged';
export type ErosionRiskLevel = 'watch' | 'high' | 'critical';
export type DegradationTier = 'mild' | 'moderate' | 'severe';

export interface ThreatCentroid {
  lat: number;
  lng: number;
}

export interface ThreatFactors {
  road_proximity: number;
  clearing_proximity: number;
  slope_accessibility: number;
  edge_thinning: number;
}

export interface ThreatMetrics {
  distance_to_road_m: number | null;
  distance_to_clearing_m: number | null;
  slope_deg: number | null;
}

export interface ThreatCellProperties {
  cell_id: string;
  municipality: string | null;
  threat_score: number;
  threat_score_100: number;
  threat_tier: ThreatTier;
  is_imminent: boolean;
  dominant_driver: string;
  factors: ThreatFactors;
  metrics: ThreatMetrics;
  centroid: ThreatCentroid;
}

export interface ThreatFeature {
  type: 'Feature';
  id: string;
  geometry: GeoJsonGeometry;
  properties: ThreatCellProperties;
}

export interface ThreatHeatmapMetadata {
  generated_at: string;
  model_version: string;
  cell_size_m: number;
  lookback_days: number;
  total_cells_evaluated: number;
  returned_cells: number;
  imminent_zone_count: number;
  high_zone_count: number;
  road_layer_source: string;
  slope_source: string;
  bbox: number[];
  disclaimer: string;
}

export interface ThreatHeatmapFeatureCollection {
  type: 'FeatureCollection';
  features: ThreatFeature[];
  metadata: ThreatHeatmapMetadata;
}

export interface ThreatMunicipalitySummary {
  municipality: string;
  total_cells: number;
  imminent_count: number;
  high_count: number;
  moderate_count: number;
  low_count: number;
  max_threat_score: number;
  mean_threat_score: number;
}

export interface ThreatSummaryOut {
  generated_at: string;
  model_version: string;
  cell_size_m: number;
  lookback_days: number;
  total_cells: number;
  imminent_count: number;
  high_count: number;
  moderate_count: number;
  low_count: number;
  max_threat_score: number;
  mean_threat_score: number;
  road_layer_source: string;
  slope_source: string;
  by_municipality: ThreatMunicipalitySummary[];
  top_hotspots: ThreatCellProperties[];
  disclaimer: string;
}

export interface CorridorProperties {
  id: number;
  name: string;
  corridor_type: string;
  municipality: string | null;
  access_weight: number;
  source: string;
}

export interface CorridorFeature {
  type: 'Feature';
  id: number;
  geometry: GeoJsonGeometry;
  properties: CorridorProperties;
}

export interface CorridorFeatureCollection {
  type: 'FeatureCollection';
  features: CorridorFeature[];
  count: number;
}

export interface HydrologyCentroid {
  lat: number;
  lng: number;
}

export interface HydrographPoint {
  time_hr: number;
  time_min: number;
  discharge_pre_m3s: number;
  discharge_post_m3s: number;
  discharge_delta_m3s: number;
}

export interface HydrologyHydraulicsOut {
  scenario_name: string;
  scenario_label: string;
  rainfall_mm: number;
  duration_hours: number;
  antecedent_rain_7d_mm: number | null;
  amc_condition: string;
  slope_deg: number;
  slope_estimated: boolean;
  hectares_affected: number;
  ndvi_pre: number;
  ndvi_post: number;
  canopy_cover_pre: number;
  canopy_cover_post: number;
  mannings_n_pre: number;
  mannings_n_post: number;
  mannings_n_reduction_pct: number;
  curve_number_pre: number;
  curve_number_post: number;
  runoff_depth_pre_mm: number;
  runoff_depth_post_mm: number;
  velocity_pre_ms: number;
  velocity_post_ms: number;
  time_of_concentration_pre_min: number;
  time_of_concentration_post_min: number;
  time_to_peak_pre_hr: number;
  time_to_peak_post_hr: number;
  runoff_volume_pre_m3: number;
  runoff_volume_post_m3: number;
  flood_volume_delta_m3: number;
  peak_discharge_pre_m3s: number;
  peak_discharge_post_m3s: number;
  peak_discharge_delta_m3s: number;
  risk_tier: string;
  downstream_dam: string;
  distance_to_dam_km: number;
  downstream_barangays: string[];
  downstream_flow_line: GeoJsonGeometry | null;
  centroid: HydrologyCentroid;
}

export interface HydrologySimulationProperties {
  simulation_id: number | null;
  event_id: number | null;
  municipality: string;
  scenario_name: string;
  scenario_label: string | null;
  rainfall_mm: number;
  duration_hours: number;
  antecedent_rain_7d_mm: number | null;
  amc_condition: string;
  slope_deg: number;
  slope_estimated: boolean;
  hectares_affected: number;
  canopy_cover_pre: number;
  canopy_cover_post: number;
  mannings_n_pre: number;
  mannings_n_post: number;
  mannings_n_reduction_pct: number;
  curve_number_pre: number;
  curve_number_post: number;
  velocity_pre_ms: number;
  velocity_post_ms: number;
  time_of_concentration_pre_min: number;
  time_of_concentration_post_min: number;
  runoff_volume_pre_m3: number;
  runoff_volume_post_m3: number;
  flood_volume_delta_m3: number;
  peak_discharge_pre_m3s: number;
  peak_discharge_post_m3s: number;
  peak_discharge_delta_m3s: number;
  risk_tier: string;
  downstream_dam: string;
  distance_to_dam_km: number;
  downstream_barangays: string[];
  downstream_flow_line: GeoJsonGeometry | null;
  centroid: HydrologyCentroid;
  triggered_by: string;
  computed_at: string | null;
}

export interface HydrologyFeature {
  type: 'Feature';
  id: number | string | null;
  geometry: GeoJsonGeometry;
  properties: HydrologySimulationProperties;
}

export interface HydrologyFeatureCollectionMetadata {
  generated_at: string;
  total_simulations: number;
  returned_simulations: number;
  municipality_filter: string | null;
  scenario_filter: string | null;
  risk_tier_filter: string | null;
  disclaimer: string;
}

export interface HydrologyFeatureCollection {
  type: 'FeatureCollection';
  features: HydrologyFeature[];
  metadata: HydrologyFeatureCollectionMetadata;
}

export interface HydrologyEventDossierOut {
  event_id: number;
  municipality: string;
  persisted: boolean;
  simulation: HydrologyFeature;
  hydraulics: HydrologyHydraulicsOut;
  presets: Record<string, HydrologyHydraulicsOut>;
  hydrograph: HydrographPoint[];
  preset_hydrographs: Record<string, HydrographPoint[]>;
  disclaimer: string;
}

export interface RunoffSimulateRequest {
  event_id?: number | null;
  hectares_lost?: number | null;
  slope_deg?: number | null;
  ndvi_delta?: number | null;
  ndvi_pre?: number | null;
  geometry?: GeoJsonGeometry | null;
  municipality?: string | null;
  scenario_name?: string;
  rainfall_mm?: number;
  duration_hours?: number;
  antecedent_rain_7d_mm?: number | null;
  persist?: boolean;
}

export interface HydrologySimulationResultOut {
  persisted: boolean;
  simulation_id: number | null;
  feature: HydrologyFeature;
  hydraulics: HydrologyHydraulicsOut;
  hydrograph: HydrographPoint[];
  disclaimer: string;
}

export interface HydrologyMunicipalityBreakdown {
  municipality: string;
  simulation_count: number;
  total_flood_volume_delta_m3: number;
  mean_mannings_n_reduction_pct: number;
  critical_count: number;
  high_count: number;
}

export interface HydrologySummaryOut {
  total_simulations: number;
  total_events_simulated: number;
  total_flood_volume_delta_m3: number;
  mean_flood_volume_delta_m3: number;
  mean_mannings_n_reduction_pct: number;
  max_peak_discharge_delta_m3s: number;
  by_risk_tier: Record<string, number>;
  by_municipality: HydrologyMunicipalityBreakdown[];
  highest_risk_event: HydrologyFeature | null;
  disclaimer: string;
}

export interface CentroidOut {
  lat: number;
  lng: number;
}

export interface ErosionAlertProperties {
  id: number;
  event_id: number;
  alert_id: number | null;
  alert_type: string;
  municipality: string;
  severity: string;
  risk_level: string;
  status: string;
  slope_deg: number;
  hectares_lost: number;
  ndvi_delta: number;
  rainfall_7d_mm: number | null;
  landslide_susceptibility_index: number;
  soil_loss_t_ha_yr: number;
  title: string;
  summary: string;
  recommended_actions: string[];
  generated_at: string;
  acknowledged_at: string | null;
  centroid: CentroidOut;
}

export interface ErosionAlertFeature {
  type: 'Feature';
  id: number;
  geometry: GeoJsonGeometry;
  properties: ErosionAlertProperties;
}

export interface ErosionAlertCollectionMetadata {
  generated_at: string;
  total_count: number;
  returned_count: number;
  critical_count: number;
  high_count: number;
  watch_count: number;
  municipality_scope: string | null;
  model_note: string;
  disclaimer: string;
}

export interface ErosionAlertFeatureCollection {
  type: 'FeatureCollection';
  features: ErosionAlertFeature[];
  metadata: ErosionAlertCollectionMetadata;
}

export interface ErosionAlertItemOut extends ErosionAlertProperties {
  geometry: GeoJsonGeometry;
  model_note: string;
  disclaimer: string;
}

export interface MicroclimateReportProperties {
  id: number | null;
  cluster_hash: string;
  municipality: string;
  event_ids: number[];
  event_count: number;
  total_hectares_lost: number;
  persistence_days: number;
  qualification_basis: string;
  first_detected_at: string;
  last_detected_at: string;
  mean_ndvi_before: number;
  mean_ndvi_after: number;
  mean_ndvi_delta: number;
  emissivity_before: number;
  emissivity_after: number;
  baseline_lst_c: number;
  observed_lst_c: number;
  lst_increase_c: number;
  thermal_source: string;
  fire_thermal_co_occurrence: boolean;
  severity: string;
  degradation_tier: string;
  title: string;
  summary: string;
  metrics: Record<string, unknown> | null;
  generated_at: string;
  centroid: CentroidOut;
}

export interface MicroclimateReportFeature {
  type: 'Feature';
  id: number | string;
  geometry: GeoJsonGeometry;
  properties: MicroclimateReportProperties;
}

export interface MicroclimateCollectionMetadata {
  generated_at: string;
  total_count: number;
  returned_count: number;
  severe_count: number;
  moderate_count: number;
  mild_count: number;
  persisted: boolean | null;
  municipality_scope: string | null;
  model_note: string;
  disclaimer: string;
}

export interface MicroclimateReportFeatureCollection {
  type: 'FeatureCollection';
  features: MicroclimateReportFeature[];
  metadata: MicroclimateCollectionMetadata;
}

export interface MicroclimateAnalyzeRequest {
  municipality?: string | null;
  min_patch_hectares?: number;
  min_persistence_days?: number;
  cluster_eps_m?: number;
  landsat_st_b10_dn?: number | null;
  reference_st_b10_dn?: number | null;
  landsat_b10_dn?: number | null;
  reference_b10_dn?: number | null;
  sensor?: string;
  persist?: boolean;
}

export interface MunicipalityEnvironmentalSummary {
  municipality: string;
  active_erosion_count: number;
  critical_erosion_count: number;
  high_erosion_count: number;
  watch_erosion_count: number;
  microclimate_report_count: number;
  severe_microclimate_count: number;
  peak_lst_increase_c: number | null;
  total_degraded_hectares: number;
}

export interface EnvironmentalAlertsSummaryOut {
  active_erosion_count: number;
  total_erosion_count: number;
  critical_erosion_count: number;
  high_erosion_count: number;
  watch_erosion_count: number;
  max_slope_deg: number | null;
  max_landslide_susceptibility_index: number | null;
  max_soil_loss_t_ha_yr: number | null;
  microclimate_report_count: number;
  severe_microclimate_count: number;
  moderate_microclimate_count: number;
  mild_microclimate_count: number;
  peak_lst_increase_c: number | null;
  total_degraded_hectares: number;
  by_municipality: MunicipalityEnvironmentalSummary[];
  model_note: string;
  disclaimer: string;
}

export interface ThreatHeatmapParams {
  municipality?: string;
  min_tier?: ThreatTier;
  min_score?: number;
  cell_size_m?: number;
  lookback_days?: number;
  limit?: number;
  recompute?: boolean;
}

export interface ThreatZonesParams {
  municipality?: string;
  cell_size_m?: number;
  lookback_days?: number;
  limit?: number;
}

export interface ThreatSummaryParams {
  municipality?: string;
  cell_size_m?: number;
  lookback_days?: number;
}

export interface HydrologySimulationsParams {
  municipality?: string;
  scenario_name?: string;
  risk_tier?: RunoffRiskTier;
  event_id?: number;
  limit?: number;
}

export interface ErosionAlertsParams {
  municipality?: string;
  severity?: AlertSeverity;
  status?: AlertStatus;
  risk_level?: ErosionRiskLevel;
  min_slope_deg?: number;
  limit?: number;
}

export interface MicroclimateReportsParams {
  municipality?: string;
  severity?: AlertSeverity;
  degradation_tier?: DegradationTier;
  min_lst_increase_c?: number;
  limit?: number;
}

@Injectable({ providedIn: 'root' })
export class PredictiveIntelligenceService {
  private readonly baseUrl = 'http://127.0.0.1:8000';

  constructor(private readonly http: HttpClient) {}

  getThreatHeatmap(
    params?: ThreatHeatmapParams
  ): Observable<ThreatHeatmapFeatureCollection> {
    return this.http.get<ThreatHeatmapFeatureCollection>(
      `${this.baseUrl}/threat-matrix/heatmap`,
      { params: this.buildParams(params) }
    );
  }

  getImminentThreatZones(
    params?: ThreatZonesParams
  ): Observable<ThreatHeatmapFeatureCollection> {
    return this.http.get<ThreatHeatmapFeatureCollection>(
      `${this.baseUrl}/threat-matrix/imminent`,
      { params: this.buildParams(params) }
    );
  }

  getAccessCorridors(municipality?: string): Observable<CorridorFeatureCollection> {
    return this.http.get<CorridorFeatureCollection>(
      `${this.baseUrl}/threat-matrix/corridors`,
      { params: this.buildParams({ municipality }) }
    );
  }

  getThreatSummary(params?: ThreatSummaryParams): Observable<ThreatSummaryOut> {
    return this.http.get<ThreatSummaryOut>(
      `${this.baseUrl}/threat-matrix/summary`,
      { params: this.buildParams(params) }
    );
  }

  getHydrologySimulations(
    params?: HydrologySimulationsParams
  ): Observable<HydrologyFeatureCollection> {
    return this.http.get<HydrologyFeatureCollection>(
      `${this.baseUrl}/hydrology/simulations`,
      { params: this.buildParams(params) }
    );
  }

  getEventHydrology(
    eventId: number,
    scenarioName = 'habagat_heavy'
  ): Observable<HydrologyEventDossierOut> {
    return this.http.get<HydrologyEventDossierOut>(
      `${this.baseUrl}/hydrology/simulations/${eventId}`,
      { params: this.buildParams({ scenario_name: scenarioName }) }
    );
  }

  simulateRunoff(
    payload: RunoffSimulateRequest
  ): Observable<HydrologySimulationResultOut> {
    return this.http.post<HydrologySimulationResultOut>(
      `${this.baseUrl}/hydrology/simulate`,
      payload
    );
  }

  getHydrologySummary(municipality?: string): Observable<HydrologySummaryOut> {
    return this.http.get<HydrologySummaryOut>(
      `${this.baseUrl}/hydrology/summary`,
      { params: this.buildParams({ municipality }) }
    );
  }

  getErosionAlerts(
    params?: ErosionAlertsParams
  ): Observable<ErosionAlertFeatureCollection> {
    return this.http.get<ErosionAlertFeatureCollection>(
      `${this.baseUrl}/environmental-alerts/erosion`,
      { params: this.buildParams(params) }
    );
  }

  updateErosionAlertStatus(
    alertId: number,
    status: AlertStatus
  ): Observable<ErosionAlertItemOut> {
    return this.http.patch<ErosionAlertItemOut>(
      `${this.baseUrl}/environmental-alerts/erosion/${alertId}`,
      { status }
    );
  }

  getMicroclimateReports(
    params?: MicroclimateReportsParams
  ): Observable<MicroclimateReportFeatureCollection> {
    return this.http.get<MicroclimateReportFeatureCollection>(
      `${this.baseUrl}/environmental-alerts/microclimate-reports`,
      { params: this.buildParams(params) }
    );
  }

  analyzeMicroclimateReports(
    payload: MicroclimateAnalyzeRequest
  ): Observable<MicroclimateReportFeatureCollection> {
    return this.http.post<MicroclimateReportFeatureCollection>(
      `${this.baseUrl}/environmental-alerts/microclimate-reports/analyze`,
      payload
    );
  }

  getEnvironmentalSummary(
    municipality?: string
  ): Observable<EnvironmentalAlertsSummaryOut> {
    return this.http.get<EnvironmentalAlertsSummaryOut>(
      `${this.baseUrl}/environmental-alerts/summary`,
      { params: this.buildParams({ municipality }) }
    );
  }

  private buildParams<T extends object>(source?: T): HttpParams {
    let params = new HttpParams();
    if (!source) {
      return params;
    }
    for (const [key, value] of Object.entries(source)) {
      if (value !== undefined && value !== null && value !== '') {
        params = params.set(key, String(value));
      }
    }
    return params;
  }
}
