import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, tap } from 'rxjs';

export interface LoginResponse {
  access_token: string;
  token_type?: string;
  office?: string | null;
  role: string;
  municipality: string | null;
}

@Injectable({ providedIn: 'root' })
export class AuthService {
  private apiUrl = 'http://127.0.0.1:8000';

  constructor(private http: HttpClient) {}

  login(email: string, password: string): Observable<LoginResponse> {
    return this.http
      .post<LoginResponse>(`${this.apiUrl}/auth/login`, { email, password })
      .pipe(
        tap((res) => {
          localStorage.setItem('access_token', res.access_token);

          const resolvedOffice =
            this.sanitizeStorageValue(res.office) ??
            this.sanitizeStorageValue(res.role);
          if (resolvedOffice) {
            localStorage.setItem('office', resolvedOffice);
          } else {
            localStorage.removeItem('office');
          }

          const resolvedRole = this.sanitizeStorageValue(res.role);
          if (resolvedRole) {
            localStorage.setItem('role', resolvedRole);
          } else {
            localStorage.removeItem('role');
          }

          const resolvedMunicipality = this.sanitizeStorageValue(
            res.municipality
          );
          if (resolvedMunicipality) {
            localStorage.setItem('municipality', resolvedMunicipality);
          } else {
            localStorage.removeItem('municipality');
          }
        })
      );
  }

  logout(): void {
    localStorage.removeItem('access_token');
    localStorage.removeItem('office');
    localStorage.removeItem('role');
    localStorage.removeItem('municipality');
  }

  getToken(): string | null {
    return localStorage.getItem('access_token');
  }

  isLoggedIn(): boolean {
    return !!this.getToken();
  }

  getOfficeLabel(): string {
    const office = (
      this.sanitizeStorageValue(localStorage.getItem('office')) ??
      this.sanitizeStorageValue(localStorage.getItem('role'))
    )?.toLowerCase();
    const municipality = this.sanitizeStorageValue(
      localStorage.getItem('municipality')
    );

    const officeNames: Record<string, string> = {
      pdrrmo: 'PDRRMO',
      drrmo: 'DRRMO',
      municipal_drrmo: 'DRRMO',
      denr: 'DENR',
    };

    const officeLabel = office
      ? officeNames[office] || office.toUpperCase()
      : 'OPERATIONS';

    if (municipality) {
      const muniNames: Record<string, string> = {
        norzagaray: 'Norzagaray',
        drt: 'Doña Remedios Trinidad',
        san_jose_del_monte: 'San Jose del Monte',
      };
      const muniKey = municipality.toLowerCase();
      return `${officeLabel}: ${muniNames[muniKey] || municipality}`;
    }

    return `${officeLabel}: Province-wide`;
  }

  private sanitizeStorageValue(value: string | null | undefined): string | null {
    if (typeof value !== 'string') {
      return null;
    }
    const trimmed = value.trim();
    if (!trimmed) {
      return null;
    }
    const lowered = trimmed.toLowerCase();
    if (lowered === 'undefined' || lowered === 'null') {
      return null;
    }
    return trimmed;
  }
}
