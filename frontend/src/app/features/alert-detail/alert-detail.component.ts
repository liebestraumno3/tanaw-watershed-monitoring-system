import { Component, OnDestroy, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { HttpErrorResponse } from '@angular/common/http';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { Subscription } from 'rxjs';
import { EventDetailService, EventDetail } from './event-detail.service';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';
import {
  formatDetectorLabel,
  formatMunicipalityLabel,
  formatStatusLabel,
} from '../../core/utils/format.utils';
import {
  extractGeometryCentroid,
  formatLatLng,
  latLngToUtm,
} from '../../core/utils/geo.utils';

interface WorkflowAction {
  status: string;
  label: string;
  tone: 'primary' | 'danger' | 'neutral';
}

@Component({
  selector: 'app-alert-detail',
  standalone: true,
  imports: [CommonModule, RouterLink, AppHeaderComponent],
  templateUrl: './alert-detail.component.html',
  styleUrl: './alert-detail.component.scss',
})
export class AlertDetailComponent implements OnInit, OnDestroy {
  event: EventDetail | null = null;
  eventId = 0;
  isLoading = true;
  errorMessage = '';
  statusError = '';
  isUpdating = false;

  private routeSub: Subscription | null = null;

  constructor(
    private readonly route: ActivatedRoute,
    private readonly eventDetailService: EventDetailService
  ) {}

  ngOnInit(): void {
    this.routeSub = this.route.paramMap.subscribe((params) => {
      const parsedId = Number(params.get('id'));
      if (!Number.isInteger(parsedId) || parsedId <= 0) {
        this.event = null;
        this.isLoading = false;
        this.errorMessage = 'Invalid event identifier in URL.';
        return;
      }
      this.eventId = parsedId;
      this.load(parsedId);
    });
  }

  ngOnDestroy(): void {
    this.routeSub?.unsubscribe();
  }

  load(id: number = this.eventId): void {
    if (!Number.isInteger(id) || id <= 0) {
      return;
    }
    this.isLoading = true;
    this.errorMessage = '';
    this.statusError = '';
    this.eventDetailService.get(id).subscribe({
      next: (data) => {
        this.event = data;
        this.isLoading = false;
      },
      error: (err: HttpErrorResponse) => {
        this.errorMessage =
          this.extractErrorDetail(err) ||
          'Could not load event details. Check your connection and retry.';
        this.isLoading = false;
      },
    });
  }

  updateStatus(status: string): void {
    if (!this.event || this.isUpdating) {
      return;
    }
    this.isUpdating = true;
    this.statusError = '';
    this.eventDetailService.updateStatus(this.event.id, status).subscribe({
      next: (data) => {
        this.event = data;
        this.isUpdating = false;
      },
      error: (err: HttpErrorResponse) => {
        this.isUpdating = false;
        this.statusError =
          this.extractErrorDetail(err) ||
          'Could not update event status. Verify reviewer permissions or backend connection.';
      },
    });
  }

  dismissStatusError(): void {
    this.statusError = '';
  }

  hasCorrelations(): boolean {
    if (!this.event) {
      return false;
    }
    return (
      this.event.dam_correlations.length > 0 ||
      this.event.flood_correlations.length > 0
    );
  }

  get availableTransitions(): WorkflowAction[] {
    const current = (this.event?.status ?? '').trim().toLowerCase();
    if (current === 'new') {
      return [
        { status: 'under_review', label: 'Mark Under Review', tone: 'primary' },
        { status: 'false_positive', label: 'Flag False Positive', tone: 'neutral' },
        { status: 'dismissed', label: 'Dismiss', tone: 'neutral' },
      ];
    }
    if (current === 'under_review') {
      return [
        { status: 'confirmed', label: 'Confirm Tree Loss', tone: 'danger' },
        { status: 'false_positive', label: 'Flag False Positive', tone: 'neutral' },
        { status: 'dismissed', label: 'Dismiss', tone: 'neutral' },
      ];
    }
    return [];
  }

  get formattedWgs84(): string {
    if (!this.event?.geometry) {
      return 'Geometry unavailable';
    }
    const centroid = extractGeometryCentroid(this.event.geometry, this.event.id);
    return formatLatLng(centroid.lat, centroid.lng);
  }

  get formattedUtm(): string {
    if (!this.event?.geometry) {
      return 'Grid coordinates unavailable';
    }
    const centroid = extractGeometryCentroid(this.event.geometry, this.event.id);
    return latLngToUtm(centroid.lat, centroid.lng).formatted;
  }

  get primaryMunicipality(): string {
    const raw = this.event?.alerts?.[0]?.municipality;
    return formatMunicipalityLabel(raw);
  }

  formatStatus(status: string): string {
    return formatStatusLabel(status);
  }

  formatDetector(layer: string): string {
    return formatDetectorLabel(layer);
  }

  formatMunicipality(municipality: string | null | undefined): string {
    return formatMunicipalityLabel(municipality);
  }

  statusBadgeClass(status: string): string {
    const normalized = status.trim().toLowerCase();
    if (normalized === 'confirmed' || normalized === 'elevated' || normalized === 'critical' || normalized === 'high') {
      return 'badge-critical';
    }
    if (normalized === 'under_review' || normalized === 'watch' || normalized === 'moderate') {
      return 'badge-watch';
    }
    if (normalized === 'new' || normalized === 'normal' || normalized === 'minor' || normalized === 'low') {
      return 'badge-normal';
    }
    return 'badge-neutral';
  }

  private extractErrorDetail(err: HttpErrorResponse): string | null {
    const body: unknown = err.error;
    if (body && typeof body === 'object' && 'detail' in body) {
      const detail = (body as { detail?: unknown }).detail;
      if (typeof detail === 'string' && detail.trim().length > 0) {
        return detail;
      }
    }
    return null;
  }
}
