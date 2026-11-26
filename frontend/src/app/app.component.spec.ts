import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { provideRouter } from '@angular/router';
import { AppComponent } from './app.component';
import { DashboardComponent } from './features/dashboard/dashboard.component';
import { DetectionCluster } from './features/dashboard/dashboard.service';
import {
  extractGeometryCentroid,
  formatLatLng,
  latLngToUtm,
} from './core/utils/geo.utils';

describe('AppComponent & Geospatial Console', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AppComponent, DashboardComponent],
      providers: [provideRouter([]), provideHttpClient()],
    }).compileComponents();
  });

  it('should create the app shell', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    expect(app).toBeTruthy();
  });

  it('should convert Angat WGS84 coordinates to UTM Zone 51N accurately', () => {
    const utm = latLngToUtm(14.922, 121.0525, 51);
    expect(utm.zone).toBe(51);
    expect(utm.hemisphere).toBe('N');
    expect(utm.easting).toBeGreaterThan(280000);
    expect(utm.easting).toBeLessThan(310000);
    expect(utm.northing).toBeGreaterThan(1640000);
    expect(utm.formatted).toContain('51N');
  });

  it('should extract polygon centroid and format WGS84 degrees', () => {
    const poly = {
      type: 'Polygon',
      coordinates: [
        [
          [121.05, 14.92],
          [121.055, 14.92],
          [121.055, 14.924],
          [121.05, 14.924],
          [121.05, 14.92],
        ],
      ],
    };
    const centroid = extractGeometryCentroid(poly);
    expect(centroid.lat).toBeCloseTo(14.922, 3);
    expect(centroid.lng).toBeCloseTo(121.0525, 4);
    expect(formatLatLng(centroid.lat, centroid.lng)).toBe('14.9220° N, 121.0525° E');
  });

  it('should filter clusters by Calibrated (0.840) vs Surveillance (0.500), sector, and sort order', () => {
    const fixture = TestBed.createComponent(DashboardComponent);
    const comp = fixture.componentInstance;

    const sampleClusters: DetectionCluster[] = [
      {
        id: 1,
        scene_id: 10,
        geometry: { type: 'Point', coordinates: [121.0525, 14.922] },
        hectares_lost: 2.45,
        ndvi_delta: -0.42,
        detector_layer: 'both',
        confidence_score: 0.945,
        status: 'new',
        reviewed: false,
        municipality: 'norzagaray',
        capture_date: '2025-06-15T00:00:00',
        scene_source: 'sentinel-2',
        centroid: { lat: 14.922, lng: 121.0525 },
        utm: latLngToUtm(14.922, 121.0525, 51),
        severityTier: 'critical',
      },
      {
        id: 2,
        scene_id: 10,
        geometry: { type: 'Point', coordinates: [121.012, 14.862] },
        hectares_lost: 1.1,
        ndvi_delta: -0.22,
        detector_layer: 'rule_based',
        confidence_score: 0.72,
        status: 'new',
        reviewed: false,
        municipality: 'san_jose_del_monte',
        capture_date: '2025-06-15T00:00:00',
        scene_source: 'sentinel-2',
        centroid: { lat: 14.862, lng: 121.012 },
        utm: latLngToUtm(14.862, 121.012, 51),
        severityTier: 'watch',
      },
    ];

    comp.allClusters.set(sampleClusters);
    comp.isLoading = false;

    // Default Calibrated (0.840) keeps only cluster #1 (conf 0.945)
    expect(comp.confidenceThreshold()).toBe(0.84);
    expect(comp.filteredClusters().length).toBe(1);
    expect(comp.filteredClusters()[0].id).toBe(1);
    expect(comp.criticalClusterCount()).toBe(1);

    // Switch to Surveillance (0.500) -> includes both clusters
    comp.setThresholdPreset(0.5);
    expect(comp.thresholdPresetMode()).toBe('surveillance');
    expect(comp.filteredClusters().length).toBe(2);

    // Filter by sector 'san_jose_del_monte' -> keeps only cluster #2
    comp.onSectorChange('san_jose_del_monte');
    expect(comp.filteredClusters().length).toBe(1);
    expect(comp.filteredClusters()[0].id).toBe(2);

    // Reset sector and test cluster selection + inspector drawer lifecycle
    comp.onSectorChange('all');
    comp.selectCluster(sampleClusters[0]);
    expect(comp.selectedCluster()?.id).toBe(1);

    comp.closeInspector();
    expect(comp.selectedCluster()).toBeNull();

    // Test sidebar & mobile bottom sheet toggles and base layer switch
    expect(comp.sidebarCollapsed()).toBeFalse();
    comp.toggleSidebar();
    expect(comp.sidebarCollapsed()).toBeTrue();

    expect(comp.mobileSheetExpanded()).toBeFalse();
    comp.toggleMobileSheet();
    expect(comp.mobileSheetExpanded()).toBeTrue();

    expect(comp.baseLayerMode()).toBe('topo');
    comp.setBaseLayer('satellite');
    expect(comp.baseLayerMode()).toBe('satellite');
  });
});
