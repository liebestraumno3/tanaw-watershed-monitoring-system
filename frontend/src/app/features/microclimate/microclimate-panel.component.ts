import { Component, DestroyRef, OnInit, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { catchError, forkJoin, of, throwError } from 'rxjs';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';
import {
  EnvironmentalAlertsSummaryOut,
  MicroclimateReportFeature,
  PredictiveIntelligenceService,
} from '../../core/services/predictive-intelligence.service';
import {
  formatMunicipalityLabel,
  formatStatusLabel,
} from '../../core/utils/format.utils';

export type TierFilterKey = 'all' | 'severe' | 'moderate' | 'mild';

interface TierFilterOption {
  key: TierFilterKey;
  label: string;
}

interface MunicipalityOption {
  value: string;
  label: string;
}

@Component({
  selector: 'app-microclimate-panel',
  standalone: true,
  imports: [CommonModule, FormsModule, RouterLink, AppHeaderComponent],
  templateUrl: './microclimate-panel.component.html',
  styleUrl: './microclimate-panel.component.scss',
})
export class MicroclimatePanelComponent implements OnInit {
  readonly tierFilters: readonly TierFilterOption[] = [
    { key: 'all', label: 'All' },
    { key: 'severe', label: 'Severe' },
    { key: 'moderate', label: 'Moderate' },
    { key: 'mild', label: 'Mild' },
  ];

  readonly municipalityOptions: readonly MunicipalityOption[] = [
    { value: '', label: 'All Reserve Sectors' },
    { value: 'norzagaray', label: 'Norzagaray, Bulacan' },
    { value: 'drt', label: 'Doña Remedios Trinidad' },
    { value: 'san_jose_del_monte', label: 'San Jose del Monte' },
  ];

  selectedMunicipality = '';
  isMunicipalityScoped = false;
  selectedTier: TierFilterKey = 'all';

  summary: EnvironmentalAlertsSummaryOut | null = null;
  reports: MicroclimateReportFeature[] = [];
  modelNote = '';
  disclaimer = '';

  isLoading = true;
  isAnalyzing = false;
  isPreviewMode = false;
  errorMessage = '';
  analysisError = '';

  private readonly destroyRef = inject(DestroyRef);

  constructor(private readonly predictiveService: PredictiveIntelligenceService) {}

  ngOnInit(): void {
    const scoped =
      typeof localStorage !== 'undefined'
        ? localStorage.getItem('municipality')
        : null;
    if (scoped && scoped.trim().length > 0) {
      this.selectedMunicipality = scoped.trim().toLowerCase();
      this.isMunicipalityScoped = true;
    }
    this.loadData();
  }

  loadData(): void {
    this.isLoading = true;
    this.errorMessage = '';
    this.analysisError = '';
    this.isPreviewMode = false;

    const munParam = this.selectedMunicipality || undefined;

    forkJoin({
      summary: this.predictiveService.getEnvironmentalSummary(munParam),
      reportsCollection: this.predictiveService.getMicroclimateReports({
        municipality: munParam,
      }),
    })
      .pipe(
        catchError((err: { error?: { detail?: string } }) => throwError(() => err)),
        takeUntilDestroyed(this.destroyRef)
      )
      .subscribe({
        next: ({ summary, reportsCollection }) => {
          this.summary = summary;
          this.reports = reportsCollection.features ?? [];
          this.modelNote =
            reportsCollection.metadata?.model_note || summary.model_note || '';
          this.disclaimer =
            reportsCollection.metadata?.disclaimer || summary.disclaimer || '';
          this.isLoading = false;
        },
        error: (err: { error?: { detail?: string } }) => {
          this.errorMessage =
            err?.error?.detail ||
            'Unable to load micro-climate and steep-slope hazard telemetry. Verify connectivity and retry.';
          this.isLoading = false;
        },
      });
  }

  runThermalClusterAnalysis(): void {
    if (this.isAnalyzing || this.isLoading) {
      return;
    }
    this.isAnalyzing = true;
    this.analysisError = '';

    this.predictiveService
      .analyzeMicroclimateReports({
        municipality: this.selectedMunicipality || undefined,
        persist: false,
      })
      .pipe(
        catchError((err: { error?: { detail?: string } }) => {
          this.analysisError =
            err?.error?.detail ||
            'Thermal cluster analysis failed. Retry or verify backend availability.';
          this.isAnalyzing = false;
          return of(null);
        }),
        takeUntilDestroyed(this.destroyRef)
      )
      .subscribe((collection) => {
        if (collection !== null) {
          this.reports = collection.features ?? [];
          this.modelNote = collection.metadata?.model_note || this.modelNote;
          this.disclaimer = collection.metadata?.disclaimer || this.disclaimer;
          this.selectedTier = 'all';
          this.isPreviewMode = true;
          this.isAnalyzing = false;
        }
      });
  }

  onMunicipalityChange(municipality: string): void {
    if (this.isMunicipalityScoped) {
      return;
    }
    this.selectedMunicipality = municipality;
    this.loadData();
  }

  selectTier(tier: TierFilterKey): void {
    this.selectedTier = tier;
  }

  resetFilter(): void {
    this.selectedTier = 'all';
  }

  get footnoteLines(): string[] {
    const lines: string[] = [];
    const note = this.modelNote.trim();
    const disc = this.disclaimer.trim();
    if (note) {
      lines.push(note);
    }
    if (disc && disc !== note) {
      lines.push(disc);
    }
    return lines;
  }

  get filteredReports(): MicroclimateReportFeature[] {
    if (this.selectedTier === 'all') {
      return this.reports;
    }
    return this.reports.filter(
      (item) => item.properties.degradation_tier.toLowerCase() === this.selectedTier
    );
  }

  tierCount(tier: TierFilterKey): number {
    if (tier === 'all') {
      return this.reports.length;
    }
    return this.reports.filter(
      (item) => item.properties.degradation_tier.toLowerCase() === tier
    ).length;
  }

  formatMunicipality(value: string | null | undefined): string {
    return formatMunicipalityLabel(value);
  }

  formatTierLabel(value: string | null | undefined): string {
    return formatStatusLabel(value);
  }

  tierBadgeClass(tier: string | null | undefined): string {
    const key = (tier ?? '').trim().toLowerCase();
    if (key === 'severe') return 'tier-severe';
    if (key === 'moderate') return 'tier-moderate';
    return 'tier-mild';
  }
}
