import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { GeoJsonGeometry } from '../../core/utils/geo.utils';

export interface EventListItem {
  id: number;
  scene_id: number;
  geometry?: GeoJsonGeometry | null;
  hectares_lost: number;
  ndvi_delta: number;
  detector_layer: string;
  confidence_score: number;
  status: string;
  reviewed: boolean;
  compound_hazard_score?: number | null;
  thermal_hotspot_detected?: boolean | null;
  evidence_image_path?: string | null;
  municipality?: string | null;
}

@Injectable({ providedIn: 'root' })
export class EventsService {
  private readonly apiUrl = 'http://127.0.0.1:8000';

  constructor(private readonly http: HttpClient) {}

  list(status?: string): Observable<EventListItem[]> {
    let params = new HttpParams();
    if (status) {
      params = params.set('status', status);
    }
    return this.http.get<EventListItem[]>(`${this.apiUrl}/events`, { params });
  }
}
