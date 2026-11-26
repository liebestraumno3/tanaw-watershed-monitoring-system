import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { GeoJsonGeometry } from '../../core/utils/geo.utils';

export interface CorrelatedAlert {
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

export interface EventDetail {
  id: number;
  scene_id: number;
  geometry: GeoJsonGeometry | null;
  hectares_lost: number;
  ndvi_delta: number;
  detector_layer: string;
  confidence_score: number;
  status: string;
  reviewed: boolean;
  slope_deg?: number | null;
  elevation_m?: number | null;
  rainfall_7d_mm?: number | null;
  rainfall_30d_mm?: number | null;
  compound_hazard_score?: number | null;
  thermal_hotspot_detected?: boolean | null;
  embedding_drift_score?: number | null;
  evidence_image_path?: string | null;
  alerts: CorrelatedAlert[];
  dam_correlations: DamCorrelationItem[];
  flood_correlations: FloodCorrelationItem[];
}

export interface EventStatusUpdatePayload {
  status: string;
  reviewed: boolean;
}

@Injectable({ providedIn: 'root' })
export class EventDetailService {
  private readonly apiUrl = 'http://127.0.0.1:8000';

  constructor(private readonly http: HttpClient) {}

  get(id: number): Observable<EventDetail> {
    return this.http.get<EventDetail>(`${this.apiUrl}/events/${id}`);
  }

  updateStatus(id: number, status: string): Observable<EventDetail> {
    const payload: EventStatusUpdatePayload = {
      status,
      reviewed: status !== 'new',
    };
    return this.http.patch<EventDetail>(`${this.apiUrl}/events/${id}`, payload);
  }
}
