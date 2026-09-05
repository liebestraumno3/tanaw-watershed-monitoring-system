import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';
import { EventsService, EventListItem } from './events.service';
import { SidebarComponent } from '../../shared/sidebar/sidebar.component';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';
import { AuthService } from '../../core/services/auth.service';

@Component({
  selector: 'app-alerts-list',
  standalone: true,
  imports: [CommonModule, RouterLink, SidebarComponent, AppHeaderComponent],
  templateUrl: './alerts-list.component.html',
  styleUrl: './alerts-list.component.scss',
})
export class AlertsListComponent implements OnInit {
  events: EventListItem[] = [];
  isLoading = true;
  errorMessage = '';
  statusFilter = '';
  userInitials = '';
  officeLabel = '';

  constructor(private eventsService: EventsService, private authService: AuthService) {}

  ngOnInit(): void {
    this.officeLabel = this.authService.getOfficeLabel();
    this.userInitials = this.officeLabel.slice(0, 2).toUpperCase();
    this.load();
  }

  load(): void {
    this.isLoading = true;
    this.eventsService.list(this.statusFilter || undefined).subscribe({
      next: (data) => {
        this.events = data;
        this.isLoading = false;
      },
      error: () => {
        this.errorMessage = 'Could not load alerts.';
        this.isLoading = false;
      },
    });
  }

  onFilterChange(status: string): void {
    this.statusFilter = status;
    this.load();
  }

  severityClass(status: string): string {
    if (status === 'confirmed') return 'severity-elevated';
    if (status === 'under_review') return 'severity-watch';
    return 'severity-normal';
  }
}
