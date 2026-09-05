import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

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
}

@Injectable({ providedIn: 'root' })
export class DashboardService {
  private apiUrl = 'http://127.0.0.1:8000';

  constructor(private http: HttpClient) {}

  getSummary(): Observable<AlertsSummary> {
    return this.http.get<AlertsSummary>(`${this.apiUrl}/alerts/summary`);
  }
}
