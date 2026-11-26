import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';
import { EventsService, EventListItem } from './events.service';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';
import {
  formatDetectorLabel,
  formatMunicipalityShort,
  formatStatusLabel,
} from '../../core/utils/format.utils';

interface StatusFilterOption {
  value: string;
  label: string;
}

@Component({
  selector: 'app-alerts-list',
  standalone: true,
  imports: [CommonModule, RouterLink, AppHeaderComponent],
  templateUrl: './alerts-list.component.html',
  styleUrl: './alerts-list.component.scss',
})
export class AlertsListComponent implements OnInit {
  events: EventListItem[] = [];
  isLoading = true;
  errorMessage = '';
  statusFilter = '';

  readonly skeletonRows: readonly number[] = [1, 2, 3, 4, 5];

  readonly statusFilters: readonly StatusFilterOption[] = [
    { value: '', label: 'All' },
    { value: 'new', label: 'New' },
    { value: 'under_review', label: 'Under Review' },
    { value: 'confirmed', label: 'Confirmed' },
    { value: 'false_positive', label: 'False Positive' },
    { value: 'dismissed', label: 'Dismissed' },
  ];

  constructor(private readonly eventsService: EventsService) {}

  ngOnInit(): void {
    this.load();
  }

  load(): void {
    this.isLoading = true;
    this.errorMessage = '';
    this.eventsService.list(this.statusFilter || undefined).subscribe({
      next: (data) => {
        this.events = data;
        this.isLoading = false;
      },
      error: () => {
        this.errorMessage =
          'Could not load disturbance alerts from the monitoring service. Check your connection and retry.';
        this.isLoading = false;
      },
    });
  }

  onFilterChange(status: string): void {
    if (this.statusFilter === status && !this.errorMessage) {
      return;
    }
    this.statusFilter = status;
    this.load();
  }

  get activeFilterLabel(): string {
    return this.statusFilter ? formatStatusLabel(this.statusFilter) : 'All';
  }

  formatDetector(layer: string): string {
    return formatDetectorLabel(layer);
  }

  formatStatus(status: string): string {
    return formatStatusLabel(status);
  }

  formatMunicipality(municipality: string | null | undefined): string {
    return formatMunicipalityShort(municipality);
  }

  statusBadgeClass(status: string): string {
    const normalized = status.trim().toLowerCase();
    if (normalized === 'confirmed') {
      return 'badge-critical';
    }
    if (normalized === 'under_review') {
      return 'badge-watch';
    }
    if (normalized === 'new') {
      return 'badge-normal';
    }
    return 'badge-neutral';
  }
}
