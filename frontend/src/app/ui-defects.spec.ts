import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import {
  HttpTestingController,
  provideHttpClientTesting,
} from '@angular/common/http/testing';
import { provideRouter } from '@angular/router';

import { AuthService } from './core/services/auth.service';
import {
  HydrologyEventDossierOut,
  HydrologyHydraulicsOut,
} from './core/services/predictive-intelligence.service';
import { MicroclimatePanelComponent } from './features/microclimate/microclimate-panel.component';
import { DetectionInspectorComponent } from './features/dashboard/detection-inspector/detection-inspector.component';
import { DashboardComponent } from './features/dashboard/dashboard.component';
import { latLngToUtm } from './core/utils/geo.utils';

describe('UI/UX Defect Regressions', () => {
  beforeEach(async () => {
    localStorage.clear();
    await TestBed.configureTestingModule({
      imports: [
        MicroclimatePanelComponent,
        DetectionInspectorComponent,
        DashboardComponent,
      ],
      providers: [
        provideRouter([]),
        provideHttpClient(),
        provideHttpClientTesting(),
      ],
    }).compileComponents();
  });

  afterEach(() => {
    localStorage.clear();
  });

  it('should never render UNDEFINED in AuthService.getOfficeLabel() when office is omitted or stored as "undefined"', () => {
    const auth = TestBed.inject(AuthService);
    const httpMock = TestBed.inject(HttpTestingController);

    // Pre-existing polluted localStorage session
    localStorage.setItem('office', 'undefined');
    localStorage.setItem('role', 'pdrrmo');
    expect(auth.getOfficeLabel()).toBe('PDRRMO: Province-wide');

    // Polluted session with no valid role either falls back to OPERATIONS
    localStorage.setItem('office', 'undefined');
    localStorage.removeItem('role');
    expect(auth.getOfficeLabel()).toBe('OPERATIONS: Province-wide');

    // Login payload omitting `office` derives from `role` and clears stale municipality
    localStorage.setItem('municipality', 'norzagaray');
    auth.login('pdrrmo@bulacan.gov.ph', 'secret').subscribe();
    const req = httpMock.expectOne('http://127.0.0.1:8000/auth/login');
    req.flush({
      access_token: 'tok-123',
      role: 'pdrrmo',
      municipality: null,
    });
    expect(localStorage.getItem('office')).toBe('pdrrmo');
    expect(localStorage.getItem('municipality')).toBeNull();
    expect(auth.getOfficeLabel()).toBe('PDRRMO: Province-wide');

    // Municipal DRRMO role maps cleanly
    auth.login('drrmo@norzagaray.gov.ph', 'secret').subscribe();
    const req2 = httpMock.expectOne('http://127.0.0.1:8000/auth/login');
    req2.flush({
      access_token: 'tok-456',
      role: 'municipal_drrmo',
      municipality: 'norzagaray',
    });
    expect(auth.getOfficeLabel()).toBe('DRRMO: Norzagaray');

    httpMock.verify();
  });

  it('should deduplicate identical modelNote and disclaimer lines in MicroclimatePanelComponent', () => {
    const fixture = TestBed.createComponent(MicroclimatePanelComponent);
    const comp = fixture.componentInstance;

    const note =
      'Physics-based GIS and radiometric estimates intended for watershed hazard triage.';
    comp.modelNote = note;
    comp.disclaimer = note;
    expect(comp.footnoteLines).toEqual([note]);

    comp.disclaimer = 'Distinct secondary disclaimer.';
    expect(comp.footnoteLines).toEqual([note, 'Distinct secondary disclaimer.']);
  });

  it('should render superscript m³ and m³/s instead of raw &sup3; entities in DetectionInspectorComponent', () => {
    const fixture = TestBed.createComponent(DetectionInspectorComponent);
    const comp = fixture.componentInstance;

    comp.cluster = {
      id: 7,
      scene_id: 2,
      geometry: { type: 'Point', coordinates: [121.0525, 14.922] },
      hectares_lost: 1.5,
      ndvi_delta: -0.35,
      detector_layer: 'both',
      confidence_score: 0.91,
      status: 'new',
      reviewed: false,
      municipality: 'norzagaray',
      capture_date: '2025-06-15T00:00:00',
      scene_source: 'sentinel-2',
      centroid: { lat: 14.922, lng: 121.0525 },
      utm: latLngToUtm(14.922, 121.0525, 51),
      severityTier: 'critical',
    };
    const hydraulics: HydrologyHydraulicsOut = {
      scenario_name: 'habagat_heavy',
      scenario_label: 'Habagat Heavy',
      rainfall_mm: 200,
      duration_hours: 6,
      antecedent_rain_7d_mm: 40,
      amc_condition: 'AMC-II',
      slope_deg: 28.5,
      slope_estimated: false,
      hectares_affected: 1.5,
      ndvi_pre: 0.78,
      ndvi_post: 0.43,
      canopy_cover_pre: 0.9,
      canopy_cover_post: 0.35,
      mannings_n_pre: 0.4,
      mannings_n_post: 0.12,
      mannings_n_reduction_pct: 70,
      curve_number_pre: 62,
      curve_number_post: 81,
      runoff_depth_pre_mm: 78,
      runoff_depth_post_mm: 142,
      velocity_pre_ms: 0.6,
      velocity_post_ms: 1.4,
      time_of_concentration_pre_min: 35,
      time_of_concentration_post_min: 18,
      time_to_peak_pre_hr: 1.2,
      time_to_peak_post_hr: 0.7,
      runoff_volume_pre_m3: 1170,
      runoff_volume_post_m3: 2620,
      flood_volume_delta_m3: 1450,
      peak_discharge_pre_m3s: 1.1,
      peak_discharge_post_m3s: 2.35,
      peak_discharge_delta_m3s: 1.25,
      risk_tier: 'high',
      downstream_dam: 'Angat Dam',
      distance_to_dam_km: 4.2,
      downstream_barangays: ['San Mateo'],
      downstream_flow_line: null,
      centroid: { lat: 14.922, lng: 121.0525 },
    };
    const dossier: HydrologyEventDossierOut = {
      event_id: 7,
      municipality: 'norzagaray',
      persisted: true,
      simulation: {
        type: 'Feature',
        id: 1,
        geometry: { type: 'Point', coordinates: [121.0525, 14.922] },
        properties: {
          simulation_id: 1,
          event_id: 7,
          municipality: 'norzagaray',
          scenario_name: 'habagat_heavy',
          scenario_label: 'Habagat Heavy',
          rainfall_mm: 200,
          duration_hours: 6,
          antecedent_rain_7d_mm: 40,
          amc_condition: 'AMC-II',
          slope_deg: 28.5,
          slope_estimated: false,
          hectares_affected: 1.5,
          canopy_cover_pre: 0.9,
          canopy_cover_post: 0.35,
          mannings_n_pre: 0.4,
          mannings_n_post: 0.12,
          mannings_n_reduction_pct: 70,
          curve_number_pre: 62,
          curve_number_post: 81,
          velocity_pre_ms: 0.6,
          velocity_post_ms: 1.4,
          time_of_concentration_pre_min: 35,
          time_of_concentration_post_min: 18,
          runoff_volume_pre_m3: 1170,
          runoff_volume_post_m3: 2620,
          flood_volume_delta_m3: 1450,
          peak_discharge_pre_m3s: 1.1,
          peak_discharge_post_m3s: 2.35,
          peak_discharge_delta_m3s: 1.25,
          risk_tier: 'high',
          downstream_dam: 'Angat Dam',
          distance_to_dam_km: 4.2,
          downstream_barangays: ['San Mateo'],
          downstream_flow_line: null,
          centroid: { lat: 14.922, lng: 121.0525 },
          triggered_by: 'test',
          computed_at: null,
        },
      },
      hydraulics,
      presets: { habagat_heavy: hydraulics },
      hydrograph: [],
      preset_hydrographs: {},
      disclaimer: '',
    };
    comp.hydrologyDossier = dossier;

    fixture.detectChanges();
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('m³');
    expect(text).toContain('m³/s');
    expect(text).not.toContain('&sup3;');
  });

  it('should default map legend collapsed on mobile viewports (<= 900px)', () => {
    const fixture = TestBed.createComponent(DashboardComponent);
    const comp = fixture.componentInstance;
    const expectedExpanded = window.innerWidth > 900;
    expect(comp.legendExpanded()).toBe(expectedExpanded);
  });
});
