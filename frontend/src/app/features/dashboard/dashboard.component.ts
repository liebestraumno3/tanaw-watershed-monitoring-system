import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router, RouterLink } from '@angular/router';
import { DashboardService, AlertsSummary } from './dashboard.service';
import { AuthService } from '../../core/services/auth.service';
import { RiskBadgeComponent, RiskLevel } from '../../shared/risk-badge/risk-badge.component';
import { SidebarComponent } from '../../shared/sidebar/sidebar.component';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';
import { SparklineComponent } from '../../shared/sparkline/sparkline.component';

const PLACEHOLDER_MAX_LEVEL_M: Record<string, number> = {
  'Angat Dam': 220,
};

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [CommonModule, RouterLink, RiskBadgeComponent, SidebarComponent, AppHeaderComponent, SparklineComponent],
  templateUrl: './dashboard.component.html',
  styleUrl: './dashboard.component.scss',
})
export class DashboardComponent implements OnInit {
  summary: AlertsSummary | null = null;
  isLoading = true;
  errorMessage = '';
  officeLabel = '';
  userInitials = '';

  floodRiskTrend = [42, 45, 40, 48, 55, 52, 58, 61, 59, 63, 67, 60];
  floodRiskLabels = ['', '', '', 'JUN', '', '', 'JUL', '', '', 'AUG', '', ''];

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

  damPercent(damName: string, levelM: number): number {
    const max = PLACEHOLDER_MAX_LEVEL_M[damName] || 220;
    return Math.min(100, Math.round((levelM / max) * 100));
  }

  damBarClass(pct: number): string {
    if (pct >= 90) return 'bar-alert';
    if (pct >= 70) return 'bar-caution';
    return 'bar-normal';
  }

  ngOnInit(): void {
    this.officeLabel = this.authService.getOfficeLabel();
    this.userInitials = this.officeLabel.slice(0, 2).toUpperCase();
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
    if (confirm('Are you sure you want to log out?')) {
      this.authService.logout();
      this.router.navigate(['/login']);
    }
  }
}
