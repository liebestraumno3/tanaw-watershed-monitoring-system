import {
  Component,
  EventEmitter,
  HostListener,
  Input,
  OnChanges,
  Output,
  SimpleChanges,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import {
  DashboardService,
  DetectionCluster,
  EventDossier,
} from '../dashboard.service';
import {
  formatLatLng,
  GeoJsonGeometry,
} from '../../../core/utils/geo.utils';
import { ErosionAlertProperties } from '../../../core/services/predictive-intelligence.service';

@Component({
  selector: 'app-detection-inspector',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './detection-inspector.component.html',
  styleUrl: './detection-inspector.component.scss',
})
export class DetectionInspectorComponent implements OnChanges {
  @Input() cluster: DetectionCluster | null = null;
  @Input() erosionAlert: ErosionAlertProperties | null = null;
  @Output() closeInspector = new EventEmitter<void>();
  @Output() centerOnCluster = new EventEmitter<DetectionCluster>();
  @Output() statusUpdated = new EventEmitter<{
    eventId: number;
    status: string;
    reviewed: boolean;
  }>();
  @Output() flowPathSelected = new EventEmitter<{
    line: GeoJsonGeometry | null;
    damName: string;
    riskTier: string;
  } | null>();
  @Output() erosionAlertUpdated = new EventEmitter<ErosionAlertProperties>();

  dossier: EventDossier | null = null;
  isLoadingDossier = false;
  dossierError = '';
  isUpdatingStatus = false;
  statusError = '';
  copiedCoords = false;

  constructor(private dashboardService: DashboardService) {}

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['cluster']) {
      this.copiedCoords = false;
      this.statusError = '';
      if (this.cluster) {
        this.fetchDossier(this.cluster.id);
      } else {
        this.dossier = null;
        this.dossierError = '';
      }
    }
  }

  @HostListener('document:keydown.escape')
  onEscapeKey(): void {
    if (this.cluster) {
      this.closeInspector.emit();
    }
  }

  fetchDossier(eventId: number): void {
    this.isLoadingDossier = true;
    this.dossierError = '';
    this.dashboardService.getEventDetail(eventId).subscribe({
      next: (detail) => {
        this.dossier = detail;
        this.isLoadingDossier = false;
      },
      error: () => {
        this.dossierError =
          'Could not retrieve extended correlation dossier from /events/' +
          eventId +
          '. Showing cached cluster telemetry.';
        this.isLoadingDossier = false;
      },
    });
  }

  get formattedWgs84(): string {
    if (!this.cluster) return '';
    return formatLatLng(this.cluster.centroid.lat, this.cluster.centroid.lng);
  }

  get municipalityLabel(): string {
    const raw =
      this.dossier?.alerts?.[0]?.municipality || this.cluster?.municipality || '';
    const labels: Record<string, string> = {
      norzagaray: 'Norzagaray, Bulacan (Upper Basin)',
      drt: 'Doña Remedios Trinidad (DRT Sector)',
      san_jose_del_monte: 'San Jose del Monte (Southern Buffer)',
    };
    return labels[raw] || (raw ? raw.toUpperCase() : 'Angat Watershed Reserve');
  }

  get detectorLabel(): string {
    const layer = (this.cluster?.detector_layer || '').toLowerCase();
    if (layer === 'both') {
      return 'DUAL-LAYER CONFIRMED (Rule Threshold + Bi-Temporal RF)';
    }
    if (layer === 'random_forest') {
      return 'RANDOM FOREST (sentinel2-change-v1)';
    }
    return 'RULE-BASED (Layer 1 NDVI Threshold)';
  }

  get availableTransitions(): { status: string; label: string; tone: string }[] {
    const current = (this.dossier?.status || this.cluster?.status || 'new').toLowerCase();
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

  copyCoordinates(): void {
    if (!this.cluster) return;
    const text = `${this.cluster.centroid.lat.toFixed(5)}, ${this.cluster.centroid.lng.toFixed(5)} (${this.cluster.utm.formatted})`;
    if (navigator?.clipboard?.writeText) {
      navigator.clipboard.writeText(text).then(() => {
        this.copiedCoords = true;
        setTimeout(() => (this.copiedCoords = false), 2000);
      });
    }
  }

  transitionStatus(newStatus: string): void {
    if (!this.cluster || this.isUpdatingStatus) return;
    this.isUpdatingStatus = true;
    this.statusError = '';
    const reviewed = newStatus !== 'new';
    this.dashboardService
      .updateEventStatus(this.cluster.id, { status: newStatus, reviewed })
      .subscribe({
        next: (updated) => {
          this.dossier = updated;
          this.isUpdatingStatus = false;
          this.statusUpdated.emit({
            eventId: updated.id,
            status: updated.status,
            reviewed: updated.reviewed,
          });
        },
        error: (err) => {
          this.isUpdatingStatus = false;
          this.statusError =
            err?.error?.detail ||
            'Status update failed. Verify reviewer permissions or backend connection.';
        },
      });
  }
}
