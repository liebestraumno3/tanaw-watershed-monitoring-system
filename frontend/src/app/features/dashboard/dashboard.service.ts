import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable, catchError, of } from 'rxjs';
import {
  GeoJsonGeometry,
  LatLngPoint,
  UtmCoordinate,
  extractGeometryCentroid,
  latLngToUtm,
} from '../../core/utils/geo.utils';

export interface DamLevelSummary {
  dam_name: string;
  level_m: number;
  reading_date: string;
}

export interface SeverityBreakdown {
  normal: number;
  watch: number;
  elevated: number;
}

export interface AlertsSummary {
  active_alerts_count: number;
  severity_breakdown: SeverityBreakdown;
  hectares_lost_this_month: number;
  dam_levels: DamLevelSummary[];
  overall_severity?: 'normal' | 'watch' | 'elevated';
}

export interface WatershedBoundaryResponse {
  id: number;
  geometry: GeoJsonGeometry;
  proclamation_ref: string;
  municipality: string[];
}

export interface RawEventItem {
  id: number;
  scene_id: number;
  geometry: GeoJsonGeometry | null;
  hectares_lost: number;
  ndvi_delta: number;
  detector_layer: string;
  confidence_score: number;
  status: string;
  reviewed: boolean;
}

export interface DashboardMapPinItem {
  id: number;
  event_id: number;
  latitude: number;
  longitude: number;
  severity: 'normal' | 'watch' | 'elevated';
  hectares: number;
  ndvi_delta: number;
  confidence_score: number;
  reviewed: boolean;
  municipality: string | null;
}

export interface SceneItem {
  id: number;
  capture_date: string;
  source: string;
  cloud_cover_pct: number;
  processing_status: string;
}

export interface CorrelatedAlertItem {
  id: number;
  municipality: string;
  severity: string;
  generated_at: string;
  correlated_dam_ids: number[];
  correlated_flood_ids: number[];
  status: string;
}

export interface DamCorrelationItem {
  label: 'co-occurrence';
  dam_reading_id: number;
  dam_name: string;
  level_m: number;
  reading_date: string;
  source_url: string;
}

export interface FloodCorrelationItem {
  label: 'co-occurrence';
  flood_report_id: number;
  municipality: string;
  barangay: string;
  report_date: string;
  flood_depth_ft: number | null;
  source_url: string;
}

export interface EventDossier {
  id: number;
  scene_id: number;
  geometry: GeoJsonGeometry | null;
  hectares_lost: number;
  ndvi_delta: number;
  detector_layer: string;
  confidence_score: number;
  status: string;
  reviewed: boolean;
  alerts: CorrelatedAlertItem[];
  dam_correlations: DamCorrelationItem[];
  flood_correlations: FloodCorrelationItem[];
}

export interface ProcessingJobResponse {
  job_id: string;
  status: string;
  scene_id: number | null;
  error_message: string | null;
}

export type DisturbanceSeverityTier = 'critical' | 'watch' | 'minor';

export interface DetectionCluster {
  id: number;
  scene_id: number;
  geometry: GeoJsonGeometry | null;
  hectares_lost: number;
  ndvi_delta: number;
  detector_layer: string;
  confidence_score: number;
  status: string;
  reviewed: boolean;
  municipality: string | null;
  capture_date: string | null;
  scene_source: string | null;
  centroid: LatLngPoint;
  utm: UtmCoordinate;
  severityTier: DisturbanceSeverityTier;
}

// Official Proclamation No. 391 / 712 fallback coordinates (EPSG:4326 [lng, lat])
// Used only if the database has not run seed_watershed_boundary yet.
export const FALLBACK_ANGAT_WATERSHED_RING_LNGLAT: [number, number][] = [
  [121.020, 14.880],
  [121.050, 14.850],
  [121.120, 14.820],
  [121.180, 14.840],
  [121.220, 14.890],
  [121.240, 14.950],
  [121.245, 15.020],
  [121.210, 15.080],
  [121.150, 15.100],
  [121.070, 15.070],
  [121.010, 15.010],
  [120.980, 14.950],
  [120.990, 14.910],
  [121.020, 14.880],
];

@Injectable({ providedIn: 'root' })
export class DashboardService {
  private apiUrl = 'http://127.0.0.1:8000';

  constructor(private http: HttpClient) {}

  getSummary(municipality?: string): Observable<AlertsSummary> {
    let params = new HttpParams();
    if (municipality) {
      params = params.set('municipality', municipality);
    }
    return this.http.get<AlertsSummary>(`${this.apiUrl}/dashboard/summary`, { params }).pipe(
      catchError(() =>
        this.http.get<AlertsSummary>(`${this.apiUrl}/alerts/summary`, { params })
      )
    );
  }

  getWatershedBoundary(): Observable<WatershedBoundaryResponse | null> {
    return this.http
      .get<WatershedBoundaryResponse>(`${this.apiUrl}/watershed/boundary`)
      .pipe(catchError(() => of(null)));
  }

  getEvents(filters?: {
    municipality?: string;
    status?: string;
    detector_layer?: string;
  }): Observable<RawEventItem[]> {
    let params = new HttpParams();
    if (filters?.municipality) {
      params = params.set('municipality', filters.municipality);
    }
    if (filters?.status) {
      params = params.set('status', filters.status);
    }
    if (filters?.detector_layer) {
      params = params.set('detector_layer', filters.detector_layer);
    }
    return this.http.get<RawEventItem[]>(`${this.apiUrl}/events`, { params });
  }

  getDashboardMapPins(municipality?: string): Observable<DashboardMapPinItem[]> {
    let params = new HttpParams();
    if (municipality) {
      params = params.set('municipality', municipality);
    }
    return this.http
      .get<DashboardMapPinItem[]>(`${this.apiUrl}/dashboard/map`, { params })
      .pipe(catchError(() => of([])));
  }

  getScenes(fromDate?: string, toDate?: string): Observable<SceneItem[]> {
    let params = new HttpParams();
    if (fromDate) {
      params = params.set('from', fromDate);
    }
    if (toDate) {
      params = params.set('to', toDate);
    }
    return this.http
      .get<SceneItem[]>(`${this.apiUrl}/scenes`, { params })
      .pipe(catchError(() => of([])));
  }

  getEventDetail(eventId: number): Observable<EventDossier> {
    return this.http.get<EventDossier>(`${this.apiUrl}/events/${eventId}`);
  }

  updateEventStatus(
    eventId: number,
    payload: { status?: string; reviewed?: boolean }
  ): Observable<EventDossier> {
    return this.http.patch<EventDossier>(`${this.apiUrl}/events/${eventId}`, payload);
  }

  triggerRealScan(params: {
    date_start: string;
    date_end: string;
    historical_date_start?: string;
    historical_date_end?: string;
    cloud_pct?: number;
    min_pixel_area?: number;
  }): Observable<ProcessingJobResponse> {
    let httpParams = new HttpParams()
      .set('date_start', params.date_start)
      .set('date_end', params.date_end)
      .set('cloud_pct', String(params.cloud_pct ?? 20))
      .set('min_pixel_area', String(params.min_pixel_area ?? 20));

    if (params.historical_date_start) {
      httpParams = httpParams.set('historical_date_start', params.historical_date_start);
    }
    if (params.historical_date_end) {
      httpParams = httpParams.set('historical_date_end', params.historical_date_end);
    }

    return this.http.post<ProcessingJobResponse>(
      `${this.apiUrl}/scenes/real-process`,
      null,
      { params: httpParams }
    );
  }

  getProcessingJob(jobId: string): Observable<ProcessingJobResponse> {
    return this.http.get<ProcessingJobResponse>(
      `${this.apiUrl}/scenes/processing-jobs/${jobId}`
    );
  }

  /**
   * Enriches raw backend event records with centroid coordinates, UTM Zone 51N projection,
   * scene timestamps, municipality assignments, and severity tier classification.
   */
  enrichClusters(
    events: RawEventItem[],
    pins: DashboardMapPinItem[],
    scenes: SceneItem[]
  ): DetectionCluster[] {
    const pinByEventId = new Map<number, DashboardMapPinItem>();
    for (const pin of pins) {
      pinByEventId.set(pin.event_id, pin);
    }

    const sceneById = new Map<number, SceneItem>();
    for (const scene of scenes) {
      sceneById.set(scene.id, scene);
    }

    return events.map((ev, index) => {
      const centroid = extractGeometryCentroid(ev.geometry, index);
      const utm = latLngToUtm(centroid.lat, centroid.lng, 51);
      const pin = pinByEventId.get(ev.id);
      const scene = sceneById.get(ev.scene_id);

      let severityTier: DisturbanceSeverityTier = 'minor';
      if (ev.ndvi_delta <= -0.30) {
        severityTier = 'critical';
      } else if (ev.ndvi_delta <= -0.20) {
        severityTier = 'watch';
      }

      const inferredMun = pin?.municipality ?? inferAngatSectorFromLat(centroid.lat, centroid.lng);

      return {
        id: ev.id,
        scene_id: ev.scene_id,
        geometry: ev.geometry,
        hectares_lost: ev.hectares_lost,
        ndvi_delta: ev.ndvi_delta,
        detector_layer: ev.detector_layer,
        confidence_score: ev.confidence_score,
        status: ev.status,
        reviewed: ev.reviewed,
        municipality: inferredMun,
        capture_date: scene?.capture_date ?? null,
        scene_source: scene?.source ?? null,
        centroid,
        utm,
        severityTier,
      };
    });
  }
}

function inferAngatSectorFromLat(lat: number, lng: number): string {
  if (lat >= 14.99) {
    return 'drt';
  }
  if (lat < 14.89 && lng < 121.06) {
    return 'san_jose_del_monte';
  }
  return 'norzagaray';
}
