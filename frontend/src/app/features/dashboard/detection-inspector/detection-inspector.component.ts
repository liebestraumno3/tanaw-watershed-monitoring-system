import {
  Component,
  DestroyRef,
  ElementRef,
  EventEmitter,
  HostListener,
  Input,
  OnChanges,
  OnDestroy,
  Output,
  SimpleChanges,
  ViewChild,
  inject,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Subject, catchError, of, switchMap } from 'rxjs';
import {
  DashboardService,
  DetectionCluster,
  EventDossier,
} from '../dashboard.service';
import {
  formatLatLng,
  GeoJsonGeometry,
} from '../../../core/utils/geo.utils';
import {
  formatDetectorLabel,
  formatMunicipalityLabel,
  formatScenarioLabel,
  formatStatusLabel,
} from '../../../core/utils/format.utils';
import {
  ErosionAlertProperties,
  HydrologyEventDossierOut,
  HydrologyHydraulicsOut,
  PredictiveIntelligenceService,
} from '../../../core/services/predictive-intelligence.service';

export type MonsoonScenarioKey =
  | 'moderate_monsoon'
  | 'habagat_heavy'
  | 'extreme_typhoon';

interface MonsoonScenarioOption {
  key: MonsoonScenarioKey;
  shortLabel: string;
  rainfallHint: string;
}

@Component({
  selector: 'app-detection-inspector',
  standalone: true,
  imports: [CommonModule, RouterLink],
  templateUrl: './detection-inspector.component.html',
  styleUrl: './detection-inspector.component.scss',
})
export class DetectionInspectorComponent implements OnChanges, OnDestroy {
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

  @ViewChild('inspectorHeading') inspectorHeading?: ElementRef<HTMLElement>;

  readonly monsoonScenarios: readonly MonsoonScenarioOption[] = [
    { key: 'moderate_monsoon', shortLabel: 'Moderate Monsoon', rainfallHint: '100 mm / 6h' },
    { key: 'habagat_heavy', shortLabel: 'Habagat Heavy', rainfallHint: '200 mm / 6h' },
    { key: 'extreme_typhoon', shortLabel: 'Extreme Typhoon', rainfallHint: '350 mm / 6h' },
  ];

  dossier: EventDossier | null = null;
  isLoadingDossier = false;
  dossierError = '';

  hydrologyDossier: HydrologyEventDossierOut | null = null;
  selectedScenario: MonsoonScenarioKey = 'habagat_heavy';
  isLoadingHydrology = false;
  hydrologyError = '';

  isUpdatingStatus = false;
  statusError = '';

  isAcknowledgingErosion = false;
  erosionError = '';

  copiedCoords = false;
  copyStatusMessage = '';

  private readonly destroyRef = inject(DestroyRef);
  private readonly dossierTrigger$ = new Subject<number | null>();
  private readonly hydrologyTrigger$ = new Subject<{
    eventId: number;
    scenario: MonsoonScenarioKey;
  } | null>();

  private previouslyFocusedElement: HTMLElement | null = null;
  private copyResetTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private readonly dashboardService: DashboardService,
    private readonly predictiveService: PredictiveIntelligenceService
  ) {
    this.dossierTrigger$
      .pipe(
        switchMap((eventId) => {
          if (eventId === null) {
            this.isLoadingDossier = false;
            this.dossierError = '';
            return of(null);
          }
          this.isLoadingDossier = true;
          this.dossierError = '';
          return this.dashboardService.getEventDetail(eventId).pipe(
            catchError(() => {
              this.dossierError =
                'Unable to retrieve extended correlation dossier. Showing cached cluster telemetry.';
              this.isLoadingDossier = false;
              return of(null);
            })
          );
        }),
        takeUntilDestroyed(this.destroyRef)
      )
      .subscribe((detail) => {
        if (detail !== null) {
          this.dossier = detail;
          this.isLoadingDossier = false;
        }
      });

    this.hydrologyTrigger$
      .pipe(
        switchMap((req) => {
          if (req === null) {
            this.isLoadingHydrology = false;
            this.hydrologyError = '';
            return of(null);
          }
          this.isLoadingHydrology = true;
          this.hydrologyError = '';
          return this.predictiveService
            .getEventHydrology(req.eventId, req.scenario)
            .pipe(
              catchError(() => {
                this.hydrologyError =
                  'Unable to load hydrological runoff simulation for this cluster.';
                this.isLoadingHydrology = false;
                this.flowPathSelected.emit(null);
                return of(null);
              })
            );
        }),
        takeUntilDestroyed(this.destroyRef)
      )
      .subscribe((result) => {
        if (result !== null) {
          this.hydrologyDossier = result;
          this.isLoadingHydrology = false;
          this.emitActiveFlowPath();
        }
      });
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['cluster']) {
      const prevCluster = changes['cluster'].previousValue as DetectionCluster | null;
      const nextCluster = changes['cluster'].currentValue as DetectionCluster | null;

      this.copiedCoords = false;
      this.copyStatusMessage = '';
      this.statusError = '';
      this.erosionError = '';
      this.isAcknowledgingErosion = false;

      if (nextCluster) {
        if (!prevCluster && typeof document !== 'undefined') {
          const active = document.activeElement;
          this.previouslyFocusedElement =
            active instanceof HTMLElement ? active : null;
        }
        this.dossier = null;
        this.hydrologyDossier = null;
        this.fetchDossier(nextCluster.id);
        this.fetchHydrology(nextCluster.id, this.selectedScenario);
        this.focusHeading();
      } else {
        this.dossier = null;
        this.dossierError = '';
        this.hydrologyDossier = null;
        this.hydrologyError = '';
        this.dossierTrigger$.next(null);
        this.hydrologyTrigger$.next(null);
        this.flowPathSelected.emit(null);
        if (prevCluster) {
          this.restorePreviousFocus();
        }
      }
    }

    if (changes['erosionAlert']) {
      this.erosionError = '';
      this.isAcknowledgingErosion = false;
    }
  }

  ngOnDestroy(): void {
    if (this.copyResetTimer !== null) {
      clearTimeout(this.copyResetTimer);
      this.copyResetTimer = null;
    }
    this.flowPathSelected.emit(null);
    this.restorePreviousFocus();
  }

  @HostListener('document:keydown.escape')
  onEscapeKey(): void {
    if (this.cluster) {
      this.handleClose();
    }
  }

  handleClose(): void {
    this.flowPathSelected.emit(null);
    this.restorePreviousFocus();
    this.closeInspector.emit();
  }

  fetchDossier(eventId: number): void {
    this.dossierTrigger$.next(eventId);
  }

  fetchHydrology(eventId: number, scenario: MonsoonScenarioKey): void {
    this.hydrologyTrigger$.next({ eventId, scenario });
  }

  selectScenario(scenario: MonsoonScenarioKey): void {
    if (this.selectedScenario === scenario || !this.cluster) {
      return;
    }
    this.selectedScenario = scenario;
    if (this.hydrologyDossier?.presets[scenario]) {
      this.emitActiveFlowPath();
    }
    this.fetchHydrology(this.cluster.id, scenario);
  }

  get activeHydraulics(): HydrologyHydraulicsOut | null {
    if (!this.hydrologyDossier) {
      return null;
    }
    return (
      this.hydrologyDossier.presets[this.selectedScenario] ??
      this.hydrologyDossier.hydraulics
    );
  }

  get activeScenarioTitle(): string {
    return formatScenarioLabel(
      this.activeHydraulics?.scenario_name ?? this.selectedScenario
    );
  }

  get peakBarPrePct(): number {
    const active = this.activeHydraulics;
    if (!active) {
      return 0;
    }
    const maxPeak = Math.max(
      active.peak_discharge_pre_m3s,
      active.peak_discharge_post_m3s,
      0.001
    );
    return Math.min(
      100,
      Math.max(4, (active.peak_discharge_pre_m3s / maxPeak) * 100)
    );
  }

  get peakBarPostPct(): number {
    const active = this.activeHydraulics;
    if (!active) {
      return 0;
    }
    const maxPeak = Math.max(
      active.peak_discharge_pre_m3s,
      active.peak_discharge_post_m3s,
      0.001
    );
    return Math.min(
      100,
      Math.max(4, (active.peak_discharge_post_m3s / maxPeak) * 100)
    );
  }

  get formattedWgs84(): string {
    if (!this.cluster) return '';
    return formatLatLng(this.cluster.centroid.lat, this.cluster.centroid.lng);
  }

  get municipalityLabel(): string {
    const raw =
      this.dossier?.alerts?.[0]?.municipality || this.cluster?.municipality || '';
    return formatMunicipalityLabel(raw);
  }

  get detectorLabel(): string {
    return formatDetectorLabel(this.cluster?.detector_layer);
  }

  get currentWorkflowStatus(): string {
    return formatStatusLabel(this.dossier?.status || this.cluster?.status);
  }

  get availableTransitions(): { status: string; label: string; tone: string }[] {
    const current = (
      this.dossier?.status ||
      this.cluster?.status ||
      'new'
    ).toLowerCase();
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

  formatLabel(value: string | null | undefined): string {
    return formatStatusLabel(value);
  }

  runoffTierClass(tier: string | null | undefined): string {
    const key = (tier ?? '').trim().toLowerCase();
    if (key === 'critical') return 'tier-critical';
    if (key === 'high') return 'tier-high';
    if (key === 'moderate') return 'tier-watch';
    return 'tier-low';
  }

  erosionRiskClass(level: string | null | undefined): string {
    const key = (level ?? '').trim().toLowerCase();
    if (key === 'critical') return 'tier-critical';
    if (key === 'high') return 'tier-high';
    return 'tier-watch';
  }

  copyCoordinates(): void {
    if (!this.cluster) return;
    const text = `${this.cluster.centroid.lat.toFixed(5)}, ${this.cluster.centroid.lng.toFixed(5)} (${this.cluster.utm.formatted})`;

    if (!navigator?.clipboard?.writeText) {
      this.copiedCoords = false;
      this.copyStatusMessage =
        'Clipboard access is unavailable in this browser context. Copy coordinates manually above.';
      return;
    }

    navigator.clipboard
      .writeText(text)
      .then(() => {
        this.copiedCoords = true;
        this.copyStatusMessage = 'Coordinates copied to clipboard.';
        if (this.copyResetTimer !== null) {
          clearTimeout(this.copyResetTimer);
        }
        this.copyResetTimer = setTimeout(() => {
          this.copiedCoords = false;
          this.copyStatusMessage = '';
          this.copyResetTimer = null;
        }, 2400);
      })
      .catch(() => {
        this.copiedCoords = false;
        this.copyStatusMessage =
          'Unable to write to clipboard. Copy coordinates manually from the fields above.';
      });
  }

  transitionStatus(newStatus: string): void {
    if (!this.cluster || this.isUpdatingStatus) return;
    this.isUpdatingStatus = true;
    this.statusError = '';
    const reviewed = newStatus !== 'new';
    this.dashboardService
      .updateEventStatus(this.cluster.id, { status: newStatus, reviewed })
      .pipe(takeUntilDestroyed(this.destroyRef))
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
        error: (err: { error?: { detail?: string } }) => {
          this.isUpdatingStatus = false;
          this.statusError =
            err?.error?.detail ||
            'Status update failed. Verify reviewer permissions or backend connectivity.';
        },
      });
  }

  acknowledgeErosionAlert(): void {
    if (
      !this.erosionAlert ||
      this.isAcknowledgingErosion ||
      this.erosionAlert.status === 'acknowledged'
    ) {
      return;
    }
    this.isAcknowledgingErosion = true;
    this.erosionError = '';

    this.predictiveService
      .updateErosionAlertStatus(this.erosionAlert.id, 'acknowledged')
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (updated) => {
          this.isAcknowledgingErosion = false;
          this.erosionAlert = updated;
          this.erosionAlertUpdated.emit(updated);
        },
        error: (err: { error?: { detail?: string } }) => {
          this.isAcknowledgingErosion = false;
          this.erosionError =
            err?.error?.detail ||
            'Unable to acknowledge erosion alert. Verify reviewer permissions and retry.';
        },
      });
  }

  private emitActiveFlowPath(): void {
    const active = this.activeHydraulics;
    if (active?.downstream_flow_line) {
      this.flowPathSelected.emit({
        line: active.downstream_flow_line,
        damName: active.downstream_dam,
        riskTier: active.risk_tier,
      });
    } else {
      this.flowPathSelected.emit(null);
    }
  }

  private focusHeading(): void {
    setTimeout(() => {
      const headingEl = this.inspectorHeading?.nativeElement;
      if (headingEl && headingEl.isConnected) {
        headingEl.focus();
      }
    }, 0);
  }

  private restorePreviousFocus(): void {
    const el = this.previouslyFocusedElement;
    this.previouslyFocusedElement = null;
    if (el && el.isConnected) {
      el.focus();
    }
  }
}
