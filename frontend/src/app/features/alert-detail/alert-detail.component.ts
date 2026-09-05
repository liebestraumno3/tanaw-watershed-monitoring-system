import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { EventDetailService, EventDetail } from './event-detail.service';
import { SidebarComponent } from '../../shared/sidebar/sidebar.component';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';
import { AuthService } from '../../core/services/auth.service';

@Component({
  selector: 'app-alert-detail',
  standalone: true,
  imports: [CommonModule, RouterLink, SidebarComponent, AppHeaderComponent],
  templateUrl: './alert-detail.component.html',
  styleUrl: './alert-detail.component.scss',
})
export class AlertDetailComponent implements OnInit {
  event: EventDetail | null = null;
  isLoading = true;
  errorMessage = '';
  isUpdating = false;
  userInitials = '';
  officeLabel = '';

  constructor(
    private route: ActivatedRoute,
    private eventDetailService: EventDetailService,
    private authService: AuthService
  ) {}

  ngOnInit(): void {
    this.officeLabel = this.authService.getOfficeLabel();
    this.userInitials = this.officeLabel.slice(0, 2).toUpperCase();
    const id = Number(this.route.snapshot.paramMap.get('id'));
    this.load(id);
  }

  load(id: number): void {
    this.isLoading = true;
    this.eventDetailService.get(id).subscribe({
      next: (data) => {
        this.event = data;
        this.isLoading = false;
      },
      error: () => {
        this.errorMessage = 'Could not load event details.';
        this.isLoading = false;
      },
    });
  }

  updateStatus(status: string): void {
    if (!this.event) return;
    this.isUpdating = true;
    this.eventDetailService.updateStatus(this.event.id, status).subscribe({
      next: (data) => {
        this.event = data;
        this.isUpdating = false;
      },
      error: (err) => {
        this.isUpdating = false;
        alert(err.error?.detail || 'Could not update status.');
      },
    });
  }

  hasCorrelations(): boolean {
    if (!this.event || this.event.alerts.length === 0) return false;
    const alert = this.event.alerts[0];
    return alert.correlated_dam_ids.length > 0 || alert.correlated_flood_ids.length > 0;
  }
}
