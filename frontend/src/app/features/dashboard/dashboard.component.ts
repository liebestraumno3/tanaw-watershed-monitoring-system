import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router, RouterLink } from '@angular/router';
import { DashboardService, AlertsSummary } from './dashboard.service';
import { AuthService } from '../../core/services/auth.service';
import { RiskBadgeComponent, RiskLevel } from '../../shared/risk-badge/risk-badge.component';

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [CommonModule, RouterLink, RiskBadgeComponent],
  templateUrl: './dashboard.component.html',
  styleUrl: './dashboard.component.scss',
})
export class DashboardComponent implements OnInit {
  summary: AlertsSummary | null = null;
  isLoading = true;
  errorMessage = '';
  officeLabel = '';

  constructor(
    private dashboardService: DashboardService,
    private authService: AuthService,
    private router: Router
  ) {}

  get riskLevel(): RiskLevel {
    if (!this.summary) return 'normal';
    if (this.summary.active_alerts_count >= 5) return 'elevated';
    if (this.summary.active_alerts_count >= 1) return 'watch';
    return 'normal';
  }

  ngOnInit(): void {
    this.officeLabel = this.authService.getOfficeLabel();
    this.dashboardService.getSummary().subscribe({
      next: (data) => {
        this.summary = data;
        this.isLoading = false;
      },
      error: () => {
        this.errorMessage = 'Could not load dashboard data.';
        this.isLoading = false;
      },
    });
  }

  logout(): void {
    this.authService.logout();
    this.router.navigate(['/login']);
  }
}
