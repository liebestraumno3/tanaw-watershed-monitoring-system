import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface CorrelatedAlert {
  id: number;
  municipality: string;
  severity: string;
  generated_at: string;
  correlated_dam_ids: number[];
  correlated_flood_ids: number[];
  status: string;
}

export interface EventDetail {
  id: number;
  scene_id: number;
  hectares_lost: number;
  ndvi_delta: number;
  detector_layer: string;
  confidence_score: number;
  status: string;
  alerts: CorrelatedAlert[];
}

@Injectable({ providedIn: 'root' })
export class EventDetailService {
  private apiUrl = 'http://127.0.0.1:8000';

  constructor(private http: HttpClient) {}

  get(id: number): Observable<EventDetail> {
    return this.http.get<EventDetail>(`${this.apiUrl}/events/${id}`);
  }

  updateStatus(id: number, status: string): Observable<EventDetail> {
    return this.http.patch<EventDetail>(`${this.apiUrl}/events/${id}`, { status });
  }
}
