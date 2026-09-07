import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface NotifyTestResponse {
  alert_id: number;
  channel: string;
  notified_at: string;
  simulated: boolean;
  message: string;
}

@Injectable({ providedIn: 'root' })
export class NotificationService {
  private apiUrl = 'http://127.0.0.1:8000';

  constructor(private http: HttpClient) {}

  sendTest(alertId: number, channel: string): Observable<NotifyTestResponse> {
    return this.http.post<NotifyTestResponse>(
      `${this.apiUrl}/alerts/${alertId}/notify-test`,
      { channel }
    );
  }
}
