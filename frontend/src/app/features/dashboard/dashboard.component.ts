import {
  AfterViewInit,
  Component,
  ElementRef,
  OnDestroy,
  OnInit,
  ViewChild,
  computed,
  signal,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { forkJoin, of } from 'rxjs';
import { catchError } from 'rxjs/operators';
import * as L from 'leaflet';

import {
  AlertsSummary,
  DashboardService,
  DetectionCluster,
  FALLBACK_ANGAT_WATERSHED_RING_LNGLAT,
  SceneItem,
  WatershedBoundaryResponse,
} from './dashboard.service';
import { AuthService } from '../../core/services/auth.service';
import {
  RiskBadgeComponent,
  RiskLevel,
} from '../../shared/risk-badge/risk-badge.component';
import { DetectionInspectorComponent } from './detection-inspector/detection-inspector.component';
import {
  extractOuterRingLatLngs,
  formatLatLng,
} from '../../core/utils/geo.utils';

// Reference maximum reservoir operating level (m) for proportional bar rendering.
const PLACEHOLDER_MAX_LEVEL_M: Record<string, number> = {
  'Angat Dam': 220,
  Angat: 212,
  Ipo: 101,
  Bustos: 18,
};

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [
    CommonModule,
    FormsModule,
    RouterLink,
    RiskBadgeComponent,
    DetectionInspectorComponent,
  ],
  templateUrl: './dashboard.component.html',
  styleUrl: './dashboard.component.scss',
})
export class DashboardComponent implements OnInit, AfterViewInit, OnDestroy {
  @ViewChild('mapViewport', { static: false })
  mapViewport?: ElementRef<HTMLDivElement>;

  summary: AlertsSummary | null = null;
  boundary: WatershedBoundaryResponse | null = null;
  scenes: SceneItem[] = [];
  isLoading = true;
  errorMessage = '';
  officeLabel = '';

  // Reactive state signals
  readonly allClusters = signal<DetectionCluster[]>([]);
  readonly confidenceThreshold = signal<number>(0.84);
  readonly selectedSector = signal<string>('all');
  readonly selectedStatus = signal<string>('all');
  readonly sortBy = signal<'severity' | 'confidence' | 'recency'>('severity');
  readonly baselineDateStart = signal<string>('2024-01-01');
  readonly baselineDateEnd = signal<string>('2024-12-31');
  readonly monitorDateStart = signal<string>('2025-01-01');
  readonly monitorDateEnd = signal<string>('2025-12-31');

  readonly baseLayerMode = signal<'topo' | 'satellite'>('topo');
  readonly sidebarCollapsed = signal<boolean>(false);
  readonly mobileSheetExpanded = signal<boolean>(false);
  readonly selectedCluster = signal<DetectionCluster | null>(null);

  // Re-scan job state
  isScanning = false;
  scanStatusMessage = '';
  scanStatusTone: 'info' | 'error' | 'success' = 'info';

  // Filtered and sorted detection clusters
  readonly filteredClusters = computed<DetectionCluster[]>(() => {
    const threshold = this.confidenceThreshold();
    const sector = this.selectedSector();
    const status = this.selectedStatus();
    const sortMode = this.sortBy();
    const t2Start = this.monitorDateStart();
    const t2End = this.monitorDateEnd();

    const filtered = this.allClusters().filter((c) => {
      if (c.confidence_score < threshold) {
        return false;
      }
      if (sector !== 'all' && c.municipality !== sector) {
        return false;
      }
      if (status !== 'all' && c.status.toLowerCase() !== status) {
        return false;
      }
      if (c.capture_date) {
        const dateOnly = c.capture_date.slice(0, 10);
        if (t2Start && dateOnly < t2Start) {
          return false;
        }
        if (t2End && dateOnly > t2End) {
          return false;
        }
      }
      return true;
    });

    return [...filtered].sort((a, b) => {
      if (sortMode === 'severity') {
        return a.ndvi_delta - b.ndvi_delta; // Most negative ΔNDVI first
      }
      if (sortMode === 'confidence') {
        return b.confidence_score - a.confidence_score;
      }
      return b.id - a.id;
    });
  });

  readonly criticalClusterCount = computed<number>(
    () =>
      this.filteredClusters().filter((c) => c.severityTier === 'critical')
        .length
  );

  readonly totalFilteredHectares = computed<number>(() =>
    this.filteredClusters().reduce((acc, c) => acc + c.hectares_lost, 0)
  );

  readonly thresholdPresetMode = computed<'calibrated' | 'surveillance' | 'custom'>(() => {
    const val = Math.round(this.confidenceThreshold() * 1000) / 1000;
    if (val === 0.84) return 'calibrated';
    if (val === 0.5) return 'surveillance';
    return 'custom';
  });

  private map: L.Map | null = null;
  private topoTileLayer: L.TileLayer | null = null;
  private satelliteTileLayer: L.TileLayer | null = null;
  private boundaryLayerGroup: L.LayerGroup | null = null;
  private markersLayerGroup: L.LayerGroup | null = null;

  constructor(
    private dashboardService: DashboardService,
    private authService: AuthService,
    private router: Router
  ) {}

  get riskLevel(): RiskLevel {
    if (!this.summary) return 'normal';
    if (this.summary.overall_severity) {
      return this.summary.overall_severity;
    }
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
    const scopedMun = localStorage.getItem('municipality');
    if (scopedMun) {
      this.selectedSector.set(scopedMun);
    }
    this.loadTelemetry();
  }

  ngAfterViewInit(): void {
    this.initMap();
  }

  ngOnDestroy(): void {
    if (this.map) {
      this.map.remove();
      this.map = null;
    }
  }

  loadTelemetry(): void {
    this.isLoading = true;
    this.errorMessage = '';

    const sector =
      this.selectedSector() !== 'all' ? this.selectedSector() : undefined;

    this.dashboardService.getSummary(sector).subscribe({
      next: (summaryData) => {
        this.summary = summaryData;
        this.isLoading = false;
        this.loadGeospatialLayers(sector);
      },
      error: () => {
        this.errorMessage =
          'Could not load watershed telemetry from the TANAW API. Check that FastAPI is running on port 8000.';
        this.isLoading = false;
      },
    });
  }

  private loadGeospatialLayers(sector?: string): void {
    forkJoin({
      boundary: this.dashboardService.getWatershedBoundary(),
      events: this.dashboardService
        .getEvents(sector ? { municipality: sector } : undefined)
        .pipe(catchError(() => of([]))),
      pins: this.dashboardService.getDashboardMapPins(sector),
      scenes: this.dashboardService.getScenes(),
    }).subscribe(({ boundary, events, pins, scenes }) => {
      this.boundary = boundary;
      this.scenes = scenes;

      const enriched = this.dashboardService.enrichClusters(
        events,
        pins,
        scenes
      );
      this.allClusters.set(enriched);

      this.renderWatershedBoundary();
      this.renderClusterMarkers();
    });
  }

  private initMap(): void {
    const el = this.mapViewport?.nativeElement;
    if (!el || this.map) {
      return;
    }

    this.map = L.map(el, {
      center: [14.965, 121.115],
      zoom: 11,
      minZoom: 9,
      maxZoom: 18,
      zoomControl: false,
    });

    L.control.zoom({ position: 'bottomright' }).addTo(this.map);
    L.control.scale({ position: 'bottomright', imperial: false }).addTo(this.map);

    this.topoTileLayer = L.tileLayer(
      'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
      {
        attribution: '&copy; OpenStreetMap contributors | TANAW Watershed Console',
        maxZoom: 18,
      }
    );

    this.satelliteTileLayer = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      {
        attribution: 'Tiles &copy; Esri, Maxar, Earthstar Geographics',
        maxZoom: 18,
      }
    );

    this.topoTileLayer.addTo(this.map);

    this.boundaryLayerGroup = L.layerGroup().addTo(this.map);
    this.markersLayerGroup = L.layerGroup().addTo(this.map);

    this.renderWatershedBoundary();
    this.renderClusterMarkers();
  }

  setBaseLayer(mode: 'topo' | 'satellite'): void {
    this.baseLayerMode.set(mode);
    if (!this.map || !this.topoTileLayer || !this.satelliteTileLayer) {
      return;
    }
    if (mode === 'satellite') {
      if (this.map.hasLayer(this.topoTileLayer)) {
        this.map.removeLayer(this.topoTileLayer);
      }
      if (!this.map.hasLayer(this.satelliteTileLayer)) {
        this.satelliteTileLayer.addTo(this.map);
      }
    } else {
      if (this.map.hasLayer(this.satelliteTileLayer)) {
        this.map.removeLayer(this.satelliteTileLayer);
      }
      if (!this.map.hasLayer(this.topoTileLayer)) {
        this.topoTileLayer.addTo(this.map);
      }
    }
  }

  private renderWatershedBoundary(): void {
    if (!this.map || !this.boundaryLayerGroup) {
      return;
    }
    this.boundaryLayerGroup.clearLayers();

    let ringLatLngs = extractOuterRingLatLngs(this.boundary?.geometry);
    if (ringLatLngs.length === 0) {
      ringLatLngs = FALLBACK_ANGAT_WATERSHED_RING_LNGLAT.map((pt) => [
        pt[1],
        pt[0],
      ]);
    }

    // 1. Exterior semi-transparent mask outside the Angat Watershed reserve
    const worldOuterRing: [number, number][] = [
      [-85, -180],
      [85, -180],
      [85, 180],
      [-85, 180],
    ];
    L.polygon([worldOuterRing, ringLatLngs], {
      stroke: false,
      fillColor: '#1B263B',
      fillOpacity: 0.32,
      interactive: false,
    }).addTo(this.boundaryLayerGroup);

    // 2. Crisp Proclamation boundary perimeter
    const perimeter = L.polygon(ringLatLngs, {
      color: '#1B4332',
      weight: 2.5,
      dashArray: '6, 4',
      fillColor: '#1B4332',
      fillOpacity: 0.04,
      interactive: false,
    }).addTo(this.boundaryLayerGroup);

    const bounds = perimeter.getBounds();
    if (bounds.isValid()) {
      this.map.fitBounds(bounds, { padding: [32, 32] });
    }
  }

  renderClusterMarkers(): void {
    if (!this.map || !this.markersLayerGroup) {
      return;
    }
    this.markersLayerGroup.clearLayers();

    const clusters = this.filteredClusters();
    const activeId = this.selectedCluster()?.id ?? null;

    for (const cluster of clusters) {
      const isSelected = cluster.id === activeId;
      const isCritical = cluster.ndvi_delta <= -0.30;
      const isWatch = cluster.ndvi_delta > -0.30 && cluster.ndvi_delta <= -0.20;

      // Render polygon footprint when geometry is a Polygon
      const polyRing = extractOuterRingLatLngs(cluster.geometry);
      if (polyRing.length >= 3) {
        L.polygon(polyRing, {
          color: isCritical ? '#8F3212' : isWatch ? '#7A540E' : '#1B4332',
          weight: isSelected ? 2.5 : 1.5,
          fillColor: isCritical ? '#B3451E' : isWatch ? '#D9A441' : '#52796F',
          fillOpacity: isSelected ? 0.45 : 0.25,
        })
          .on('click', () => this.selectCluster(cluster))
          .addTo(this.markersLayerGroup);
      }

      // Severity-scaled centroid circle marker
      const baseRadius = isCritical ? 9 : isWatch ? 7 : 6;
      const areaBoost = Math.min(5, Math.sqrt(Math.max(0.2, cluster.hectares_lost)) * 1.6);
      const radius = Math.round(baseRadius + areaBoost + (isSelected ? 3 : 0));

      const fillColor = isCritical
        ? '#B3451E'
        : isWatch
        ? '#D9A441'
        : '#52796F';
      const strokeColor = isSelected
        ? '#1B263B'
        : isCritical
        ? '#8F3212'
        : isWatch
        ? '#7A540E'
        : '#1B4332';

      const marker = L.circleMarker([cluster.centroid.lat, cluster.centroid.lng], {
        radius,
        fillColor,
        color: strokeColor,
        weight: isSelected ? 3 : 2,
        opacity: 1,
        fillOpacity: 0.88,
      });

      marker.bindTooltip(
        `#${cluster.id} | ΔNDVI ${cluster.ndvi_delta.toFixed(3)} | ${(
          cluster.confidence_score * 100
        ).toFixed(1)}%`,
        {
          direction: 'top',
          offset: [0, -8],
          className: 'tanaw-map-tooltip',
        }
      );

      marker.on('click', () => this.selectCluster(cluster));
      marker.addTo(this.markersLayerGroup);
    }
  }

  setThresholdPreset(value: number): void {
    this.confidenceThreshold.set(value);
    this.renderClusterMarkers();
  }

  onThresholdSliderChange(rawValue: string | number): void {
    const parsed = Number(rawValue);
    if (!Number.isNaN(parsed)) {
      this.confidenceThreshold.set(parsed);
      this.renderClusterMarkers();
    }
  }

  onSectorChange(sector: string): void {
    this.selectedSector.set(sector);
    this.renderClusterMarkers();
  }

  onStatusFilterChange(status: string): void {
    this.selectedStatus.set(status);
    this.renderClusterMarkers();
  }

  onSortChange(sortMode: 'severity' | 'confidence' | 'recency'): void {
    this.sortBy.set(sortMode);
    this.renderClusterMarkers();
  }

  onDateRangeChange(): void {
    this.renderClusterMarkers();
  }

  selectCluster(cluster: DetectionCluster): void {
    this.selectedCluster.set(cluster);
    this.mobileSheetExpanded.set(false);
    this.centerMapOnCluster(cluster);
    this.renderClusterMarkers();
  }

  closeInspector(): void {
    this.selectedCluster.set(null);
    this.renderClusterMarkers();
  }

  centerMapOnCluster(cluster: DetectionCluster): void {
    if (!this.map) return;
    this.map.setView([cluster.centroid.lat, cluster.centroid.lng], 14, {
      animate: true,
    });
  }

  resetMapView(): void {
    this.renderWatershedBoundary();
  }

  toggleSidebar(): void {
    this.sidebarCollapsed.update((v) => !v);
    setTimeout(() => this.map?.invalidateSize(), 160);
  }

  toggleMobileSheet(): void {
    this.mobileSheetExpanded.update((v) => !v);
  }

  onClusterStatusUpdated(event: {
    eventId: number;
    status: string;
    reviewed: boolean;
  }): void {
    this.allClusters.update((list) =>
      list.map((item) =>
        item.id === event.eventId
          ? { ...item, status: event.status, reviewed: event.reviewed }
          : item
      )
    );
    const current = this.selectedCluster();
    if (current && current.id === event.eventId) {
      this.selectedCluster.set({
        ...current,
        status: event.status,
        reviewed: event.reviewed,
      });
    }
    this.renderClusterMarkers();
  }

  triggerBackendRescan(): void {
    if (this.isScanning) return;
    this.isScanning = true;
    this.scanStatusTone = 'info';
    this.scanStatusMessage = `Submitting Sentinel-2 pass job (${this.monitorDateStart()} to ${this.monitorDateEnd()})...`;

    this.dashboardService
      .triggerRealScan({
        date_start: this.monitorDateStart(),
        date_end: this.monitorDateEnd(),
        historical_date_start: this.baselineDateStart(),
        historical_date_end: this.baselineDateEnd(),
        cloud_pct: 20,
        min_pixel_area: 20,
      })
      .subscribe({
        next: (job) => {
          this.isScanning = false;
          this.scanStatusTone = 'success';
          this.scanStatusMessage = `Job #${job.job_id.slice(
            0,
            8
          )} queued (status: ${job.status.toUpperCase()}). Refreshing feed...`;
          this.loadTelemetry();
        },
        error: (err) => {
          this.isScanning = false;
          this.scanStatusTone = 'error';
          this.scanStatusMessage =
            err?.error?.detail ||
            'Re-scan request rejected. Verify reviewer role and GEE service account credentials.';
        },
      });
  }

  exportGeoJson(): void {
    const clusters = this.filteredClusters();
    const featureCollection = {
      type: 'FeatureCollection',
      metadata: {
        system: 'TANAW Angat Watershed Monitoring Console',
        confidence_threshold: this.confidenceThreshold(),
        exported_at: new Date().toISOString(),
        count: clusters.length,
      },
      features: clusters.map((c) => ({
        type: 'Feature',
        id: c.id,
        geometry: c.geometry || {
          type: 'Point',
          coordinates: [c.centroid.lng, c.centroid.lat],
        },
        properties: {
          event_id: c.id,
          scene_id: c.scene_id,
          municipality: c.municipality,
          ndvi_delta: c.ndvi_delta,
          hectares_lost: c.hectares_lost,
          confidence_score: c.confidence_score,
          detector_layer: c.detector_layer,
          status: c.status,
          reviewed: c.reviewed,
          utm_51n: c.utm.formatted,
        },
      })),
    };

    this.downloadBlob(
      JSON.stringify(featureCollection, null, 2),
      `tanaw-angat-detections-${this.confidenceThreshold().toFixed(3)}.geojson`,
      'application/geo+json'
    );
  }

  exportCsv(): void {
    const clusters = this.filteredClusters();
    const headers = [
      'event_id',
      'scene_id',
      'municipality',
      'latitude',
      'longitude',
      'utm_51n',
      'ndvi_delta',
      'hectares_lost',
      'confidence_score',
      'detector_layer',
      'status',
      'reviewed',
    ];
    const rows = clusters.map((c) =>
      [
        c.id,
        c.scene_id,
        c.municipality || 'angat_reserve',
        c.centroid.lat.toFixed(5),
        c.centroid.lng.toFixed(5),
        `"${c.utm.formatted}"`,
        c.ndvi_delta.toFixed(4),
        c.hectares_lost.toFixed(2),
        c.confidence_score.toFixed(4),
        c.detector_layer,
        c.status,
        c.reviewed,
      ].join(',')
    );

    const csvContent = [headers.join(','), ...rows].join('\n');
    this.downloadBlob(
      csvContent,
      `tanaw-angat-detections-${this.confidenceThreshold().toFixed(3)}.csv`,
      'text/csv;charset=utf-8;'
    );
  }

  private downloadBlob(content: string, filename: string, mimeType: string): void {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    URL.revokeObjectURL(url);
  }

  formatSectorShort(mun: string | null): string {
    if (!mun) return 'Angat Reserve';
    const map: Record<string, string> = {
      norzagaray: 'Norzagaray',
      drt: 'DRT',
      san_jose_del_monte: 'SJDM',
    };
    return map[mun] || mun;
  }

  formatCoordsShort(cluster: DetectionCluster): string {
    return formatLatLng(cluster.centroid.lat, cluster.centroid.lng);
  }

  logout(): void {
    this.authService.logout();
    this.router.navigate(['/login']);
  }
}
