import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, tap } from 'rxjs';

export interface LoginResponse {
  access_token: string;
  token_type: string;
  office: string;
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
          localStorage.setItem('office', res.office);
          localStorage.setItem('role', res.role);
          if (res.municipality) {
            localStorage.setItem('municipality', res.municipality);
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
    const office = localStorage.getItem('office');
    const municipality = localStorage.getItem('municipality');

    const officeNames: Record<string, string> = {
      pdrrmo: 'PDRRMO',
      drrmo: 'DRRMO',
      denr: 'DENR',
    };

    const officeLabel = office ? (officeNames[office] || office.toUpperCase()) : 'OPERATIONS';

    if (municipality) {
      const muniNames: Record<string, string> = {
        norzagaray: 'Norzagaray',
        drt: 'Doña Remedios Trinidad',
        san_jose_del_monte: 'San Jose del Monte',
      };
      return `${officeLabel}: ${muniNames[municipality] || municipality}`;
    }

    return `${officeLabel}: Province-wide`;
  }
}
