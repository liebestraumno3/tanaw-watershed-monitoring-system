import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface EventListItem {
  id: number;
  scene_id: number;
  hectares_lost: number;
  ndvi_delta: number;
  detector_layer: string;
  confidence_score: number;
  status: string;
}

@Injectable({ providedIn: 'root' })
export class EventsService {
  private apiUrl = 'http://127.0.0.1:8000';

  constructor(private http: HttpClient) {}

  list(status?: string): Observable<EventListItem[]> {
    const url = status
      ? `${this.apiUrl}/events?status=${status}`
      : `${this.apiUrl}/events`;
    return this.http.get<EventListItem[]>(url);
  }
}
