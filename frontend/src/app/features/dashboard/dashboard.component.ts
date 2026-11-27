import {
  AfterViewInit,
  Component,
  ElementRef,
  HostListener,
  OnDestroy,
  OnInit,
  ViewChild,
  computed,
  signal,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute } from '@angular/router';
import { Subscription, forkJoin, of } from 'rxjs';
import { catchError } from 'rxjs/operators';
import * as L from 'leaflet';

import {
  AlertsSummary,
  DamLevelSummary,
  DashboardService,
  DetectionCluster,
  FALLBACK_ANGAT_WATERSHED_RING_LNGLAT,
  SceneItem,
  WatershedBoundaryResponse,
} from './dashboard.service';
import {
  CorridorFeature,
  CorridorFeatureCollection,
  ErosionAlertFeatureCollection,
  ErosionAlertProperties,
  PredictiveIntelligenceService,
  ThreatCellProperties,
  ThreatFeature,
  ThreatHeatmapFeatureCollection,
  ThreatTier,
} from '../../core/services/predictive-intelligence.service';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';
import { ReservoirGaugeComponent } from '../../shared/reservoir-gauge/reservoir-gauge.component';
import {
  RiskBadgeComponent,
  RiskLevel,
} from '../../shared/risk-badge/risk-badge.component';
import { DetectionInspectorComponent } from './detection-inspector/detection-inspector.component';
import {
  formatDetectorShortBadge,
  formatMunicipalityShort,
  formatStatusLabel,
  formatThreatDriver,
} from '../../core/utils/format.utils';
import {
  GeoJsonGeometry,
  extractOuterRingLatLngs,
  formatLatLng,
} from '../../core/utils/geo.utils';

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [
    CommonModule,
    FormsModule,
    AppHeaderComponent,
    ReservoirGaugeComponent,
    RiskBadgeComponent,
    DetectionInspectorComponent,
  ],
  templateUrl: './dashboard.component.html',
  styleUrl: './dashboard.component.scss',
})
export class DashboardComponent implements OnInit, AfterViewInit, OnDestroy {
  @ViewChild('mapViewport', { static: false })
  mapViewport?: ElementRef<HTMLDivElement>;

  @ViewChild('scanModalCloseBtn', { static: false })
  scanModalCloseBtn?: ElementRef<HTMLButtonElement>;

  summary: AlertsSummary | null = null;
  boundary: WatershedBoundaryResponse | null = null;
  scenes: SceneItem[] = [];
  isLoading = true;
  errorMessage = '';

  isMunicipalityScoped = false;
  scopedMunicipality: string | null = null;

  // Reactive viewport & telemetry state signals
  readonly isCompactViewport = signal<boolean>(
    typeof window !== 'undefined' ? window.innerWidth < 1280 : false
  );
  readonly allClusters = signal<DetectionCluster[]>([]);
  readonly erosionAlertsByEventId = signal<Map<number, ErosionAlertProperties>>(
    new Map()
  );

  // Live filter signals (empty capture dates by default so 2025 + 2026 events render)
  readonly confidenceThreshold = signal<number>(0.84);
  readonly selectedSector = signal<string>('all');
  readonly selectedStatus = signal<string>('all');
  readonly sortBy = signal<'severity' | 'confidence' | 'recency'>('severity');
  readonly filterDateStart = signal<string>('');
  readonly filterDateEnd = signal<string>('');

  // Satellite scan modal state (separated from live view filters)
  readonly scanModalOpen = signal<boolean>(false);
  readonly scanBaselineStart = signal<string>('2024-01-01');
  readonly scanBaselineEnd = signal<string>('2024-12-31');
  readonly scanMonitorStart = signal<string>('2025-01-01');
  readonly scanMonitorEnd = signal<string>(
    new Date().toISOString().slice(0, 10)
  );
  isScanning = false;
  scanStatusMessage = '';
  scanStatusTone: 'info' | 'error' | 'success' = 'info';

  // Layout & panel signals
  readonly baseLayerMode = signal<'topo' | 'satellite'>('topo');
  readonly sidebarCollapsed = signal<boolean>(false);
  readonly mobileSheetExpanded = signal<boolean>(false);
  readonly mobileFiltersOpen = signal<boolean>(false);
  readonly reservoirExpanded = signal<boolean>(true);
  readonly legendExpanded = signal<boolean>(
    typeof window !== 'undefined' ? window.innerWidth > 900 : true
  );
  readonly selectedCluster = signal<DetectionCluster | null>(null);

  // Predictive overlay signals
  readonly showDetectionsOverlay = signal<boolean>(true);
  readonly showThreatOverlay = signal<boolean>(false);
  readonly showCorridorsOverlay = signal<boolean>(false);
  readonly isLoadingThreatOverlay = signal<boolean>(false);
  readonly isLoadingCorridorsOverlay = signal<boolean>(false);
  readonly overlayNotice = signal<string>('');
  readonly activeFlowPath = signal<{
    damName: string;
    riskTier: string;
  } | null>(null);

  // Filtered and sorted detection clusters
  readonly filteredClusters = computed<DetectionCluster[]>(() => {
    const threshold = this.confidenceThreshold();
    const sector = this.selectedSector();
    const status = this.selectedStatus();
    const sortMode = this.sortBy();
    const start = this.filterDateStart();
    const end = this.filterDateEnd();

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
      if (start || end) {
        if (!c.capture_date) {
          return false;
        }
        const dateOnly = c.capture_date.slice(0, 10);
        if (start && dateOnly < start) {
          return false;
        }
        if (end && dateOnly > end) {
          return false;
        }
      }
      return true;
    });

    return [...filtered].sort((a, b) => {
      if (sortMode === 'severity') {
        return a.ndvi_delta - b.ndvi_delta;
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

  readonly steepSlopeAlertCount = computed<number>(() => {
    const erosionMap = this.erosionAlertsByEventId();
    return this.filteredClusters().filter((c) => erosionMap.has(c.id)).length;
  });

  readonly selectedErosionAlert = computed<ErosionAlertProperties | null>(() => {
    const cluster = this.selectedCluster();
    if (!cluster) {
      return null;
    }
    return this.erosionAlertsByEventId().get(cluster.id) ?? null;
  });

  readonly thresholdPresetMode = computed<
    'calibrated' | 'surveillance' | 'custom'
  >(() => {
    const val = Math.round(this.confidenceThreshold() * 1000) / 1000;
    if (val === 0.84) return 'calibrated';
    if (val === 0.5) return 'surveillance';
    return 'custom';
  });

  readonly activeFilterCount = computed<number>(() => {
    let count = 0;
    if (Math.round(this.confidenceThreshold() * 1000) / 1000 !== 0.84) {
      count += 1;
    }
    if (this.filterDateStart() !== '' || this.filterDateEnd() !== '') {
      count += 1;
    }
    if (!this.isMunicipalityScoped && this.selectedSector() !== 'all') {
      count += 1;
    }
    if (this.selectedStatus() !== 'all') {
      count += 1;
    }
    return count;
  });

  readonly hasActiveFilters = computed<boolean>(
    () => this.activeFilterCount() > 0 || this.sortBy() !== 'severity'
  );

  private map: L.Map | null = null;
  private topoTileLayer: L.TileLayer | null = null;
  private satelliteTileLayer: L.TileLayer | null = null;
  private boundaryLayerGroup: L.LayerGroup | null = null;
  private threatLayerGroup: L.LayerGroup | null = null;
  private corridorsLayerGroup: L.LayerGroup | null = null;
  private flowPathLayerGroup: L.LayerGroup | null = null;
  private markersLayerGroup: L.LayerGroup | null = null;

  private cachedThreatData: ThreatHeatmapFeatureCollection | null = null;
  private cachedThreatSector: string | null = null;
  private cachedCorridorsData: CorridorFeatureCollection | null = null;
  private cachedCorridorsSector: string | null = null;

  private queryParamSub: Subscription | null = null;
  private threatSub: Subscription | null = null;
  private corridorsSub: Subscription | null = null;
  private pendingDeepLinkEventId: number | null = null;
  private previousModalFocusEl: HTMLElement | null = null;
  private wasMobileViewport =
    typeof window !== 'undefined' ? window.innerWidth <= 900 : false;

  constructor(
    private readonly dashboardService: DashboardService,
    private readonly predictiveService: PredictiveIntelligenceService,
    private readonly route: ActivatedRoute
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

  get reservoirStatusSummary(): {
    label: string;
    tone: 'normal' | 'caution' | 'critical';
  } {
    const levels = this.summary?.dam_levels ?? [];
    let hasCaution = false;
    for (const dam of levels) {
      const tone = evaluateDamTone(dam);
      if (tone === 'critical') {
        return { label: 'Critical Band', tone: 'critical' };
      }
      if (tone === 'caution') {
        hasCaution = true;
      }
    }
    if (hasCaution) {
      return { label: 'Watch / Caution', tone: 'caution' };
    }
    return { label: 'Normal Operating', tone: 'normal' };
  }

  @HostListener('window:resize')
  onWindowResize(): void {
    if (typeof window !== 'undefined') {
      this.isCompactViewport.set(window.innerWidth < 1280);
      const isMobile = window.innerWidth <= 900;
      if (isMobile && !this.wasMobileViewport) {
        this.legendExpanded.set(false);
      }
      this.wasMobileViewport = isMobile;
    }
    this.map?.invalidateSize();
  }

  @HostListener('document:keydown.escape')
  onEscapeKey(): void {
    if (this.scanModalOpen() && !this.isScanning) {
      this.closeScanModal();
    }
  }

  ngOnInit(): void {
    if (typeof window !== 'undefined') {
      this.isCompactViewport.set(window.innerWidth < 1280);
      const isMobile = window.innerWidth <= 900;
      this.wasMobileViewport = isMobile;
      if (isMobile) {
        this.legendExpanded.set(false);
      }
    }

    const rawScope = localStorage.getItem('municipality')?.trim() || '';
    if (rawScope) {
      this.scopedMunicipality = rawScope;
      this.isMunicipalityScoped = true;
      this.selectedSector.set(rawScope);
    }

    this.queryParamSub = this.route.queryParamMap.subscribe((params) => {
      const rawEventId = params.get('eventId');
      if (!rawEventId) {
        return;
      }
      const parsedId = Number.parseInt(rawEventId, 10);
      if (!Number.isFinite(parsedId) || parsedId <= 0) {
        return;
      }
      this.pendingDeepLinkEventId = parsedId;
      if (this.allClusters().length > 0) {
        this.resolvePendingDeepLink();
      }
    });

    this.loadTelemetry();
  }

  ngAfterViewInit(): void {
    this.initMap();
  }

  ngOnDestroy(): void {
    this.queryParamSub?.unsubscribe();
    this.threatSub?.unsubscribe();
    this.corridorsSub?.unsubscribe();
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
          'Unable to reach watershed telemetry service. Verify network connectivity and retry.';
        this.isLoading = false;
      },
    });
  }

  private loadGeospatialLayers(sector?: string): void {
    const emptyErosion: ErosionAlertFeatureCollection = {
      type: 'FeatureCollection',
      features: [],
      metadata: {
        generated_at: '',
        total_count: 0,
        returned_count: 0,
        critical_count: 0,
        high_count: 0,
        watch_count: 0,
        municipality_scope: sector ?? null,
        model_note: '',
        disclaimer: '',
      },
    };

    forkJoin({
      boundary: this.dashboardService.getWatershedBoundary(),
      events: this.dashboardService
        .getEvents(sector ? { municipality: sector } : undefined)
        .pipe(catchError(() => of([]))),
      pins: this.dashboardService.getDashboardMapPins(sector),
      scenes: this.dashboardService.getScenes(),
      erosionAlerts: this.predictiveService
        .getErosionAlerts(sector ? { municipality: sector } : undefined)
        .pipe(catchError(() => of(emptyErosion))),
    }).subscribe(({ boundary, events, pins, scenes, erosionAlerts }) => {
      this.boundary = boundary;
      this.scenes = scenes;

      const erosionMap = new Map<number, ErosionAlertProperties>();
      for (const feature of erosionAlerts.features) {
        erosionMap.set(feature.properties.event_id, feature.properties);
      }
      this.erosionAlertsByEventId.set(erosionMap);

      const enriched = this.dashboardService.enrichClusters(
        events,
        pins,
        scenes
      );
      this.allClusters.set(enriched);

      this.renderWatershedBoundary();
      this.renderClusterMarkers();
      this.resolvePendingDeepLink();

      // Refresh active predictive overlays if toggled ON
      this.cachedThreatData = null;
      this.cachedThreatSector = null;
      this.cachedCorridorsData = null;
      this.cachedCorridorsSector = null;
      if (this.showThreatOverlay()) {
        this.fetchAndRenderThreatOverlay(true);
      }
      if (this.showCorridorsOverlay()) {
        this.fetchAndRenderCorridorsOverlay(true);
      }
    });
  }

  private resolvePendingDeepLink(): void {
    if (this.pendingDeepLinkEventId === null) {
      return;
    }
    const target = this.allClusters().find(
      (c) => c.id === this.pendingDeepLinkEventId
    );
    if (!target) {
      return;
    }
    this.pendingDeepLinkEventId = null;

    // Ensure current filters do not hide the linked event
    if (target.confidence_score < this.confidenceThreshold()) {
      this.confidenceThreshold.set(
        Math.max(0.5, Math.floor(target.confidence_score * 100) / 100)
      );
    }
    if (
      this.selectedStatus() !== 'all' &&
      target.status.toLowerCase() !== this.selectedStatus()
    ) {
      this.selectedStatus.set('all');
    }
    if (this.filterDateStart() || this.filterDateEnd()) {
      this.filterDateStart.set('');
      this.filterDateEnd.set('');
    }
    if (
      !this.isMunicipalityScoped &&
      this.selectedSector() !== 'all' &&
      target.municipality !== this.selectedSector()
    ) {
      this.selectedSector.set('all');
    }

    this.selectCluster(target);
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
    L.control
      .scale({ position: 'bottomright', imperial: false })
      .addTo(this.map);

    this.topoTileLayer = L.tileLayer(
      'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
      {
        attribution:
          '&copy; OpenStreetMap contributors | TANAW Watershed Console',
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
    this.threatLayerGroup = L.layerGroup().addTo(this.map);
    this.corridorsLayerGroup = L.layerGroup().addTo(this.map);
    this.flowPathLayerGroup = L.layerGroup().addTo(this.map);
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

  toggleDetectionsOverlay(): void {
    this.showDetectionsOverlay.update((v) => !v);
    this.renderClusterMarkers();
  }

  toggleThreatOverlay(): void {
    const next = !this.showThreatOverlay();
    this.showThreatOverlay.set(next);
    this.overlayNotice.set('');
    if (!next) {
      this.threatLayerGroup?.clearLayers();
      return;
    }
    this.fetchAndRenderThreatOverlay(false);
  }

  toggleCorridorsOverlay(): void {
    const next = !this.showCorridorsOverlay();
    this.showCorridorsOverlay.set(next);
    this.overlayNotice.set('');
    if (!next) {
      this.corridorsLayerGroup?.clearLayers();
      return;
    }
    this.fetchAndRenderCorridorsOverlay(false);
  }

  private fetchAndRenderThreatOverlay(forceRefresh: boolean): void {
    const sector =
      this.selectedSector() !== 'all' ? this.selectedSector() : undefined;
    const sectorKey = sector ?? 'all';

    if (
      !forceRefresh &&
      this.cachedThreatData &&
      this.cachedThreatSector === sectorKey
    ) {
      this.renderThreatOverlay(this.cachedThreatData);
      return;
    }

    this.threatSub?.unsubscribe();
    this.isLoadingThreatOverlay.set(true);

    this.threatSub = this.predictiveService
      .getThreatHeatmap(sector ? { municipality: sector } : undefined)
      .pipe(
        catchError(() => {
          this.overlayNotice.set(
            'Unable to load Imminent Threat Zones overlay. Retry shortly.'
          );
          return of<ThreatHeatmapFeatureCollection | null>(null);
        })
      )
      .subscribe((collection) => {
        this.isLoadingThreatOverlay.set(false);
        if (!collection) {
          return;
        }
        this.cachedThreatData = collection;
        this.cachedThreatSector = sectorKey;
        if (this.showThreatOverlay()) {
          this.renderThreatOverlay(collection);
        }
      });
  }

  private renderThreatOverlay(collection: ThreatHeatmapFeatureCollection): void {
    if (!this.map || !this.threatLayerGroup) {
      return;
    }
    this.threatLayerGroup.clearLayers();

    for (const feature of collection.features) {
      this.renderThreatFeature(feature);
    }
  }

  private renderThreatFeature(feature: ThreatFeature): void {
    if (!this.threatLayerGroup) {
      return;
    }
    const polygons = extractPolygonLatLngPolygons(feature.geometry);
    if (polygons.length === 0) {
      return;
    }

    const props = feature.properties;
    const style = getThreatTierStyle(props.threat_tier);
    const popupHtml = buildThreatPopupHtml(props);
    const tooltipHtml = buildThreatTooltipHtml(props);

    for (const rings of polygons) {
      const polygon = L.polygon(rings, {
        color: style.stroke,
        weight: style.weight,
        fillColor: style.fill,
        fillOpacity: style.fillOpacity,
      });
      polygon.bindTooltip(tooltipHtml, {
        sticky: true,
        className: 'tanaw-map-tooltip',
      });
      polygon.bindPopup(popupHtml, {
        maxWidth: 320,
      });
      polygon.addTo(this.threatLayerGroup);
    }
  }

  private fetchAndRenderCorridorsOverlay(forceRefresh: boolean): void {
    const sector =
      this.selectedSector() !== 'all' ? this.selectedSector() : undefined;
    const sectorKey = sector ?? 'all';

    if (
      !forceRefresh &&
      this.cachedCorridorsData &&
      this.cachedCorridorsSector === sectorKey
    ) {
      this.renderCorridorsOverlay(this.cachedCorridorsData);
      return;
    }

    this.corridorsSub?.unsubscribe();
    this.isLoadingCorridorsOverlay.set(true);

    this.corridorsSub = this.predictiveService
      .getAccessCorridors(sector)
      .pipe(
        catchError(() => {
          this.overlayNotice.set(
            'Unable to load Access Corridors overlay. Retry shortly.'
          );
          return of<CorridorFeatureCollection | null>(null);
        })
      )
      .subscribe((collection) => {
        this.isLoadingCorridorsOverlay.set(false);
        if (!collection) {
          return;
        }
        this.cachedCorridorsData = collection;
        this.cachedCorridorsSector = sectorKey;
        if (this.showCorridorsOverlay()) {
          this.renderCorridorsOverlay(collection);
        }
      });
  }

  private renderCorridorsOverlay(collection: CorridorFeatureCollection): void {
    if (!this.map || !this.corridorsLayerGroup) {
      return;
    }
    this.corridorsLayerGroup.clearLayers();

    for (const feature of collection.features) {
      this.renderCorridorFeature(feature);
    }
  }

  private renderCorridorFeature(feature: CorridorFeature): void {
    if (!this.corridorsLayerGroup) {
      return;
    }
    const paths = extractLineStringLatLngPaths(feature.geometry);
    if (paths.length === 0) {
      return;
    }

    const props = feature.properties;
    const typeLower = props.corridor_type.trim().toLowerCase();
    const isPrimary =
      typeLower.includes('highway') ||
      typeLower.includes('road') ||
      typeLower.includes('primary');
    const color = isPrimary ? '#1B263B' : '#475569';
    const typeLabel = formatStatusLabel(props.corridor_type);
    const tooltipText = `${props.name} (${typeLabel}) | Source: ${props.source}`;

    for (const latLngs of paths) {
      const polyline = L.polyline(latLngs, {
        color,
        weight: isPrimary ? 2.5 : 2,
        opacity: 0.85,
        dashArray: '6, 5',
      });
      polyline.bindTooltip(tooltipText, {
        sticky: true,
        className: 'tanaw-map-tooltip',
      });
      polyline.addTo(this.corridorsLayerGroup);
    }
  }

  onFlowPathSelected(
    payload: {
      line: GeoJsonGeometry | null;
      damName: string;
      riskTier: string;
    } | null
  ): void {
    this.clearFlowPathOverlay();
    if (!this.map || !this.flowPathLayerGroup || !payload || !payload.line) {
      return;
    }

    const paths = extractLineStringLatLngPaths(payload.line);
    if (paths.length === 0) {
      return;
    }

    this.activeFlowPath.set({
      damName: payload.damName,
      riskTier: payload.riskTier,
    });

    const riskLabel = formatStatusLabel(payload.riskTier);
    const tooltipText = `Downstream Runoff Path: ${payload.damName} | Risk: ${riskLabel}`;

    for (const latLngs of paths) {
      const polyline = L.polyline(latLngs, {
        color: '#1B263B',
        weight: 3.5,
        opacity: 0.94,
        dashArray: '8, 6',
        className: 'tanaw-flow-path-line',
      });
      polyline.bindTooltip(tooltipText, {
        sticky: true,
        className: 'tanaw-map-tooltip',
      });
      polyline.addTo(this.flowPathLayerGroup);

      const endpoint = latLngs[latLngs.length - 1];
      if (endpoint) {
        const tierKey = payload.riskTier.trim().toLowerCase();
        const endpointFill =
          tierKey === 'critical' || tierKey === 'high'
            ? '#B3451E'
            : tierKey === 'moderate'
            ? '#D9A441'
            : '#1B4332';

        const endMarker = L.circleMarker(endpoint, {
          radius: 7,
          color: '#1B263B',
          weight: 2.5,
          fillColor: endpointFill,
          fillOpacity: 0.95,
        });
        endMarker.bindTooltip(tooltipText, {
          direction: 'top',
          offset: [0, -8],
          className: 'tanaw-map-tooltip',
        });
        endMarker.addTo(this.flowPathLayerGroup);
      }
    }
  }

  private clearFlowPathOverlay(): void {
    this.flowPathLayerGroup?.clearLayers();
    this.activeFlowPath.set(null);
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

    if (!this.showDetectionsOverlay()) {
      return;
    }

    const clusters = this.filteredClusters();
    const activeId = this.selectedCluster()?.id ?? null;

    for (const cluster of clusters) {
      const isSelected = cluster.id === activeId;
      const isCritical = cluster.ndvi_delta <= -0.3;
      const isWatch =
        cluster.ndvi_delta > -0.3 && cluster.ndvi_delta <= -0.2;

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

      const baseRadius = isCritical ? 9 : isWatch ? 7 : 6;
      const areaBoost = Math.min(
        5,
        Math.sqrt(Math.max(0.2, cluster.hectares_lost)) * 1.6
      );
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

      const marker = L.circleMarker(
        [cluster.centroid.lat, cluster.centroid.lng],
        {
          radius,
          fillColor,
          color: strokeColor,
          weight: isSelected ? 3 : 2,
          opacity: 1,
          fillOpacity: 0.88,
        }
      );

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
    if (this.isMunicipalityScoped) {
      return;
    }
    this.selectedSector.set(sector);
    this.renderClusterMarkers();
    if (this.showThreatOverlay()) {
      this.fetchAndRenderThreatOverlay(false);
    }
    if (this.showCorridorsOverlay()) {
      this.fetchAndRenderCorridorsOverlay(false);
    }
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

  resetFilters(): void {
    this.confidenceThreshold.set(0.84);
    this.filterDateStart.set('');
    this.filterDateEnd.set('');
    this.selectedStatus.set('all');
    this.sortBy.set('severity');
    if (!this.isMunicipalityScoped) {
      this.selectedSector.set('all');
    }
    this.renderClusterMarkers();
    if (this.showThreatOverlay()) {
      this.fetchAndRenderThreatOverlay(false);
    }
    if (this.showCorridorsOverlay()) {
      this.fetchAndRenderCorridorsOverlay(false);
    }
  }

  selectCluster(cluster: DetectionCluster): void {
    this.selectedCluster.set(cluster);
    this.mobileSheetExpanded.set(false);
    if (typeof window !== 'undefined' && window.innerWidth < 1280) {
      this.sidebarCollapsed.set(true);
      setTimeout(() => this.map?.invalidateSize(), 160);
    }
    this.centerMapOnCluster(cluster);
    this.renderClusterMarkers();
  }

  closeInspector(): void {
    this.selectedCluster.set(null);
    this.clearFlowPathOverlay();
    this.renderClusterMarkers();
    setTimeout(() => this.map?.invalidateSize(), 160);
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

  toggleMobileFilters(): void {
    this.mobileFiltersOpen.update((v) => !v);
  }

  toggleReservoirCard(): void {
    this.reservoirExpanded.update((v) => !v);
  }

  toggleLegend(): void {
    this.legendExpanded.update((v) => !v);
  }

  openScanModal(): void {
    if (typeof document !== 'undefined') {
      this.previousModalFocusEl =
        document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null;
    }
    this.scanModalOpen.set(true);
    setTimeout(() => {
      this.scanModalCloseBtn?.nativeElement?.focus();
    }, 0);
  }

  closeScanModal(): void {
    if (this.isScanning) {
      return;
    }
    this.scanModalOpen.set(false);
    const prev = this.previousModalFocusEl;
    this.previousModalFocusEl = null;
    if (prev) {
      setTimeout(() => prev.focus(), 0);
    }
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

  onErosionAlertUpdated(updated: ErosionAlertProperties): void {
    this.erosionAlertsByEventId.update((prev) => {
      const next = new Map(prev);
      next.set(updated.event_id, updated);
      return next;
    });
  }

  triggerBackendRescan(): void {
    if (this.isScanning) return;
    this.isScanning = true;
    this.scanStatusTone = 'info';
    this.scanStatusMessage = `Submitting Sentinel-2 pass job (${this.scanMonitorStart()} to ${this.scanMonitorEnd()})...`;

    this.dashboardService
      .triggerRealScan({
        date_start: this.scanMonitorStart(),
        date_end: this.scanMonitorEnd(),
        historical_date_start: this.scanBaselineStart(),
        historical_date_end: this.scanBaselineEnd(),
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
          )} queued (status: ${formatStatusLabel(job.status)}). Refreshing feed...`;
          this.scanModalOpen.set(false);
          const prev = this.previousModalFocusEl;
          this.previousModalFocusEl = null;
          if (prev) {
            setTimeout(() => prev.focus(), 0);
          }
          this.loadTelemetry();
        },
        error: (err) => {
          this.isScanning = false;
          this.scanStatusTone = 'error';
          this.scanStatusMessage =
            err?.error?.detail ||
            'Satellite scan request could not be queued. Verify reviewer permissions and service connectivity.';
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

  private downloadBlob(
    content: string,
    filename: string,
    mimeType: string
  ): void {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    URL.revokeObjectURL(url);
  }

  formatSectorShort(mun: string | null): string {
    return formatMunicipalityShort(mun);
  }

  formatDetectorBadge(layer: string | null | undefined): 'BOTH' | 'RF' | 'RULE' {
    return formatDetectorShortBadge(layer);
  }

  formatWorkflowStatus(status: string | null | undefined): string {
    return formatStatusLabel(status);
  }

  formatCoordsShort(cluster: DetectionCluster): string {
    return formatLatLng(cluster.centroid.lat, cluster.centroid.lng);
  }
}

function evaluateDamTone(
  dam: DamLevelSummary
): 'normal' | 'caution' | 'critical' {
  const key = dam.dam_name.trim().toLowerCase().replace(/\s+dam$/i, '');
  if (key === 'angat') {
    if (dam.level_m < 180) return 'critical';
    if (dam.level_m < 210 || dam.level_m >= 212) return 'caution';
    return 'normal';
  }
  if (key === 'ipo') {
    if (dam.level_m >= 100.5) return 'critical';
    if (dam.level_m < 98) return 'caution';
    return 'normal';
  }
  if (key === 'bustos') {
    if (dam.level_m >= 17.3) return 'critical';
    if (dam.level_m < 15) return 'caution';
    return 'normal';
  }
  return 'normal';
}

function getThreatTierStyle(tier: ThreatTier): {
  stroke: string;
  weight: number;
  fill: string;
  fillOpacity: number;
} {
  switch (tier) {
    case 'imminent':
      return {
        stroke: '#8F3212',
        weight: 1.5,
        fill: '#B3451E',
        fillOpacity: 0.38,
      };
    case 'high':
      return {
        stroke: '#7A540E',
        weight: 1,
        fill: '#D9A441',
        fillOpacity: 0.28,
      };
    case 'moderate':
      return {
        stroke: '#1B4332',
        weight: 1,
        fill: '#52796F',
        fillOpacity: 0.18,
      };
    default:
      return {
        stroke: '#5F746C',
        weight: 0.75,
        fill: '#C8D3CD',
        fillOpacity: 0.1,
      };
  }
}

function toLatLngTupleArray(rawPoints: unknown): [number, number][] {
  if (!Array.isArray(rawPoints)) {
    return [];
  }
  const result: [number, number][] = [];
  for (const pt of rawPoints) {
    if (Array.isArray(pt) && pt.length >= 2) {
      const lng = Number(pt[0]);
      const lat = Number(pt[1]);
      if (Number.isFinite(lat) && Number.isFinite(lng)) {
        result.push([lat, lng]);
      }
    }
  }
  return result;
}

function extractPolygonLatLngPolygons(
  geometry: GeoJsonGeometry | null | undefined
): [number, number][][][] {
  if (!geometry || !Array.isArray(geometry.coordinates)) {
    return [];
  }

  if (geometry.type === 'Polygon') {
    const rings: [number, number][][] = [];
    for (const rawRing of geometry.coordinates) {
      const converted = toLatLngTupleArray(rawRing);
      if (converted.length >= 3) {
        rings.push(converted);
      }
    }
    return rings.length > 0 ? [rings] : [];
  }

  if (geometry.type === 'MultiPolygon') {
    const polygons: [number, number][][][] = [];
    for (const rawPoly of geometry.coordinates) {
      if (!Array.isArray(rawPoly)) {
        continue;
      }
      const rings: [number, number][][] = [];
      for (const rawRing of rawPoly) {
        const converted = toLatLngTupleArray(rawRing);
        if (converted.length >= 3) {
          rings.push(converted);
        }
      }
      if (rings.length > 0) {
        polygons.push(rings);
      }
    }
    return polygons;
  }

  return [];
}

function extractLineStringLatLngPaths(
  geometry: GeoJsonGeometry | null | undefined
): [number, number][][] {
  if (!geometry || !Array.isArray(geometry.coordinates)) {
    return [];
  }

  if (geometry.type === 'LineString') {
    const line = toLatLngTupleArray(geometry.coordinates);
    return line.length >= 2 ? [line] : [];
  }

  if (geometry.type === 'MultiLineString') {
    const lines: [number, number][][] = [];
    for (const rawLine of geometry.coordinates) {
      const converted = toLatLngTupleArray(rawLine);
      if (converted.length >= 2) {
        lines.push(converted);
      }
    }
    return lines;
  }

  return [];
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function buildThreatTooltipHtml(props: ThreatCellProperties): string {
  const cellId = escapeHtml(props.cell_id);
  const tier = escapeHtml(formatStatusLabel(props.threat_tier));
  const driver = escapeHtml(formatThreatDriver(props.dominant_driver));
  const distRoad =
    props.metrics.distance_to_road_m !== null
      ? `${Math.round(props.metrics.distance_to_road_m)} m`
      : 'N/A';
  const distClear =
    props.metrics.distance_to_clearing_m !== null
      ? `${Math.round(props.metrics.distance_to_clearing_m)} m`
      : 'N/A';
  const slope =
    props.metrics.slope_deg !== null
      ? `${props.metrics.slope_deg.toFixed(1)}°`
      : 'N/A';

  return (
    `<div>` +
    `<strong>${cellId}</strong> | ${props.threat_score_100.toFixed(1)}/100 (${tier})<br>` +
    `Driver: ${driver}<br>` +
    `Road: ${distRoad} | Clearing: ${distClear} | Slope: ${slope}<br>` +
    `F_road ${(props.factors.road_proximity * 100).toFixed(0)}% | ` +
    `F_clear ${(props.factors.clearing_proximity * 100).toFixed(0)}% | ` +
    `F_slope ${(props.factors.slope_accessibility * 100).toFixed(0)}% | ` +
    `F_edge ${(props.factors.edge_thinning * 100).toFixed(0)}%` +
    `</div>`
  );
}

function buildThreatPopupHtml(props: ThreatCellProperties): string {
  const cellId = escapeHtml(props.cell_id);
  const tier = escapeHtml(formatStatusLabel(props.threat_tier));
  const driver = escapeHtml(formatThreatDriver(props.dominant_driver));
  const sector = escapeHtml(formatMunicipalityShort(props.municipality));
  const distRoad =
    props.metrics.distance_to_road_m !== null
      ? `${Math.round(props.metrics.distance_to_road_m)} m`
      : 'N/A';
  const distClear =
    props.metrics.distance_to_clearing_m !== null
      ? `${Math.round(props.metrics.distance_to_clearing_m)} m`
      : 'N/A';
  const slope =
    props.metrics.slope_deg !== null
      ? `${props.metrics.slope_deg.toFixed(1)}°`
      : 'N/A';

  return (
    `<div class="threat-popup">` +
    `<div><strong>Cell ${cellId}</strong> (${sector})</div>` +
    `<div>Score: <strong>${props.threat_score_100.toFixed(1)} / 100</strong> (${tier})</div>` +
    `<div>Dominant Driver: ${driver}</div>` +
    `<hr>` +
    `<div>Distance to Road: ${distRoad}</div>` +
    `<div>Distance to Clearing: ${distClear}</div>` +
    `<div>Terrain Slope: ${slope}</div>` +
    `<hr>` +
    `<div>Road Proximity: ${(props.factors.road_proximity * 100).toFixed(1)}%</div>` +
    `<div>Clearing Proximity: ${(props.factors.clearing_proximity * 100).toFixed(1)}%</div>` +
    `<div>Slope Accessibility: ${(props.factors.slope_accessibility * 100).toFixed(1)}%</div>` +
    `<div>Edge Thinning: ${(props.factors.edge_thinning * 100).toFixed(1)}%</div>` +
    `</div>`
  );
}
