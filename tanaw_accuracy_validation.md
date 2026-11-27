# TANAW Angat Watershed Monitoring — End-to-End Predictive Accuracy Validation Report

**Validation Date:** November 26, 2026  
**Target Environment:** Local Live Stack (`http://localhost:4200/dashboard`, PDRRMO Province-wide scope)  
**Target Cluster Evaluated:** `CLUSTER #4` (Highest-Risk Disturbance — Doña Remedios Trinidad, Bulacan)  
**Evidence Sources:** Live UI extraction by `@ui-driver` (Swarm Board Post `#4`), read-only audit of TANAW physics engines, and authoritative real-world OSINT from DOST-PAGASA, NWRB/MWSS, DENR-MGB, Bulacan PDRRMO, NPC/JICA, and peer-reviewed hydrological baselines.  
**UI Capture Reference:** [`dashboard_inspector_highest_risk.png`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/brain/3816cda3-8ede-48d2-a805-49e90e15a728/dashboard_inspector_highest_risk.png) (captured by `@ui-driver`, Board Post `#4`)

---

## 1. Executive Summary & Overall Accuracy Verdict

### Overall Verdict: **PARTIALLY REALISTIC (SCENARIO RUNOFF VOLUME) / CONDITIONALLY UNRELIABLE FOR LIVE OPERATIONS (CRITICAL CALIBRATION & PIPELINE GAPS)**

| Validation Pillar | Verdict | Key Finding |
| :--- | :--- | :--- |
| **SCS-CN Runoff Volume Delta (`+2,490 m³`)** | **Realistic (Design-Storm Scale)** | For a hypothetical `200 mm / 6h` PAGASA Red Warning storm on `4.20 ha` of freshly cleared `30.3°` terrain, `+59.28 mm` excess runoff depth (`+2,489.65 m³`, runoff ratio `59.7% → 89.3%`) aligns closely with SCS-CN + Huang et al. (2006) steep-slope theory and Angat's high `~0.77` watershed runoff ratio. |
| **Peak Discharge & Surge (`+1.40 m³/s`, `2.75 m³/s` post)** | **Overestimated (5.4×–7.4× Bug)** | [`hydrology.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/hydrology.py#L411-L418) clamps storm duration `d_eff_hr = min(dur_hr, 1.0)` while feeding the entire 6-hour runoff depth into the NRCS peak equation, compressing a 6-hour storm into a `1.51 hr` hydrograph. This inflates peak discharge **5.41×** vs. true 6-hour NRCS (`0.51 m³/s`) and **7.08×** above the 100%-impervious Rational ceiling (`0.39 m³/s`). |
| **Hydrological Risk Tier Logic** | **Defective (Non-Monotonic Inversion)** | Cluster `#4` is rated **`Critical Risk`** at `100 mm` (`+1,783 m³`) and `200 mm` (`+2,490 m³`) but **downgraded to `High Risk`** at `350 mm` (`+2,935 m³`, `+2.03 m³/s`) because the relative surge-ratio threshold (`≥75%`) shrinks asymptotically at extreme rainfall ([`hydrology.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/hydrology.py#L342-L346)). |
| **Erosion Risk (`>30°` Slope)** | **False Negative (Suppressed in Live UI)** | Despite Hydrology (`30.33°`), Threat Matrix (`30.21°`), and DENR-MGB mapping all confirming steep `>30°` high-susceptibility Sierra Madre terrain in DRT, `DetectionInspectorComponent` shows **no Erosion Risk panel** and Dashboard KPI reports **`0`** steep-slope alerts because `/events/4` stores `slope_deg: null` and [`microclimate.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/microclimate.py#L374-L377) lacks a DEM/prior fallback. Furthermore, if triggered, its RUSLE equation outputs `1,191–1,720 t/ha/yr` — **2.4×–3.4× above** severe Luzon upland benchmarks (`170–500 t/ha/yr`). |
| **Live Environmental Telemetry Alignment** | **Decoupled (Seeded Demo Data)** | Live PAGASA data on **Nov 26, 2026 (8:00 AM)** shows Angat Dam at **`210.23 m`** (`+0.23 m` above NHWL, `0` gates open, **`5.65 m³/s` inflow**, **no significant 24h rain**). TANAW's dashboard displays seeded synthetic readings (`205.99 m`, `-4.24 m` error, labeled `Drawdown Caution`) and runs uncoupled `200 mm / 6h` design-storm simulations (`antecedent_rain_7d_mm = null`). |
| **Spatial Threat Classification (`85.22/100 Imminent`)** | **Qualitatively Sound / Needs DEM** | Co-located cell `angat_500m_17_20` correctly prioritizes DRT interior clearing adjacent to timber access corridors (`53.4 m`), aligning with DENR/MWSS pressure zones, though terrain slope relies on a coarse lat/lon linear prior rather than actual Copernicus/SRTM DEM elevation. |

---

## 2. Raw Extracted TANAW Predictions (Verbatim from Board Post `#4`)

The following values were extracted live from `http://localhost:4200/dashboard` (`DetectionInspectorComponent` and backing API endpoints) by `@ui-driver` in **Swarm Board Post `#4`** (`2026-11-26 20:22:20`).

### 2.1 Feed Ranking & Highest-Risk Cluster Verification

Dashboard summary under Calibrated threshold (`≥0.840`): **4 clusters**, **4 High-Alert (`≤ -0.30`)**, **12.10 ha** filtered canopy loss, **Steep-Slope (`>30°`) KPI = `0`**, **Watershed Risk = `Elevated`**.

| Rank | Cluster ID | Municipality | ΔNDVI | Area Lost (ha) | Confidence | Detector Layer | WGS84 Centroid | Capture Date | Workflow Status |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **1 (Selected)** | **`#4`** | **DRT** | **`-0.560`** | **`4.20`** | **`97.5%`** | **`BOTH`** | **`15.0420° N, 121.1825° E`** | **`2026-11-19`** | **`Under Review`** |
| 2 | `#2` | Norzagaray | `-0.510` | `3.80` | `99.0%` | `BOTH` | `14.9625° N, 121.0830° E` | `2026-11-19` | `New` |
| 3 | `#1` | Norzagaray | `-0.420` | `2.45` | `94.5%` | `BOTH` | `14.9220° N, 121.0525° E` | `2026-11-19` | `New` |
| 4 | `#3` | DRT | `-0.380` | `1.65` | `88.5%` | `BOTH` | `15.0225° N, 121.1420° E` | `2026-11-19` | `New` |
| 5 *(Surveillance)* | `#5` | SJDM | `-0.220` | `1.10` | `72.0%` | `RULE` | `14.8620° N, 121.0120° E` | `2026-11-19` | `New` |

### 2.2 `DetectionInspectorComponent` — Cluster `#4` Core Telemetry

| Field / Metric | Exact UI / API Extracted Value (Board Post `#4`) |
| :--- | :--- |
| **Cluster / Scene / Alert IDs** | `CLUSTER #4` \| `SCENE #1` \| Alert ID `#4` (`severity: elevated`, generated `2026-11-19T11:52:37.345217`) |
| **Severity Pill & Status** | `High Alert (ΔNDVI ≤ -0.30)` \| `Status: Under Review` |
| **Municipality / Sector** | `Doña Remedios Trinidad` (`drt`) |
| **WGS84 (EPSG:4326)** | `15.0420° N, 121.1825° E` (polygon bbox `[121.180, 15.040]`–`[121.185, 15.044]`) |
| **UTM Grid (EPSG:32651)** | `51N 304615E 1663776N` |
| **Net Canopy Index Drop (ΔNDVI)** | `-0.560` (`ndvi_pre = 0.78 → ndvi_post = 0.22`; `canopy_cover: 0.9394 → 0.0116`) |
| **Classifier Confidence** | `97.5%` / `p=0.975 (Calibrated)` |
| **Canopy Loss Area** | `4.20 ha` |
| **Acquisition Pass / Source** | `2026-11-19` (`sentinel-2-demo`, UI label `10 m Sentinel-2 Multi-Temporal Composite`) |
| **Detection Layer** | `Dual-Layer Confirmed (Rule + Random Forest)` |
| **Forest Change Reference** | `Hansen Global Forest Change (2024 Basin Benchmark)` |
| **Event DB Ancillary Fields (`/events/4`)** | `slope_deg: null`, `elevation_m: null`, `rainfall_7d_mm: null`, `rainfall_30d_mm: null`, `compound_hazard_score: null` |

### 2.3 Hydrological Runoff Impact — All Three Inspector Scenarios (Cluster `#4`)

Common parameters across all scenarios: `slope_deg = 30.33°` (UI `30.3°`, `slope_estimated: true`), `Manning's n: 0.371 → 0.036` (raw `0.3705 → 0.0359`, `-90.31%` surface friction), `curve_number_pre = 72.99 → curve_number_post = 92.95`, `amc_condition = normal_amc2`, `antecedent_rain_7d_mm = null`, Target Reservoir = **`Angat Dam`** (`14.0 km` downstream; raw `13.971 km`), Downstream Barangays = **`Bayabas`, `Kalawakan`, `Camachin`, `Sapang Bulak`**, `triggered_by = on_demand`.

| Scenario Preset | Rainfall / Duration | Risk Tier | Runoff Depth Pre → Post (mm) | Runoff Volume Pre → Post (m³) | Flood Volume Delta (m³) | Peak Discharge Pre → Post (m³/s) | Peak Discharge Delta (m³/s) | Time of Concentration Pre → Post (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Moderate Monsoon** | `100 mm / 6h` | `Critical Risk` | `37.64 → 80.09` | `1,581.02 → 3,363.97` | **`+1,783 m³`** (`+1,782.95`) | `0.38 → 1.19` | **`+0.81 m³/s`** (`+0.8064`) | `35.54 → 8.76` |
| **Habagat Heavy (Default Active)** | **`200 mm / 6h`** | **`Critical Risk`** | **`119.32 → 178.60`** | **`5,011.61 → 7,501.25`** | **`+2,490 m³`** (`+2,489.65`) | **`1.36 → 2.75`** (`1.3550 → 2.7548`) | **`+1.40 m³/s`** (`+1.3998`) | **`26.93 → 6.64`** (`Tp: 0.7693 → 0.5664 hr`; `v: 0.0971 → 1.0026 m/s`) |
| **Extreme Typhoon (Ondoy-Ulysses)** | `350 mm / 6h` | `High Risk` *(inverted!)* | `258.00 → 327.89` | `10,836.09 → 13,771.54` | **`+2,935 m³`** (`+2,935.45`) | `3.15 → 5.18` | **`+2.03 m³/s`** (`+2.0283`) | `21.53 → 5.31` |

### 2.4 Erosion Risk (`>30°`), Threat Matrix, Dam Bands & Co-Occurrence (Verbatim State)

| Subsystem | Extracted Value / UI State (Board Post `#4`) |
| :--- | :--- |
| **Erosion Risk (`>30°`) in Inspector** | **Not displayed** (section absent); Dashboard KPI `Steep-Slope (>30°) = 0`; `/environmental-alerts/erosion` returns `total_count: 0, features: []`; `/environmental-alerts/summary` returns `active_erosion_count: 0`, `max_slope_deg: null`, `max_landslide_susceptibility_index: null`, `max_soil_loss_t_ha_yr: null`. |
| **Threat Matrix `#1` Hotspot (`threat-matrix-v1`, 500 m)** | Cell `angat_500m_17_20` (DRT, `15.04264° N, 121.18136° E`): Threat Score = **`85.22 / 100`** (`0.8522`, tier `imminent`), `dominant_driver = clearing_contagion`, `distance_to_road_m = 53.4 m`, `distance_to_clearing_m = 0 m`, `slope_deg = 30.21°` (`angat_topographic_prior`). |
| **Hydrological Co-Occurrence (Inspector)** | Displayed: *"No NWRB dam drawdowns or NDRRMC flood incidents co-occurred within the 14-day temporal window for this cluster."* (Backend Alert `#4` JSON holds `correlated_dam_ids: [43, 47]`, `correlated_flood_ids: [6, 7, 8]`, but `dam_correlations: []` and `flood_correlations: []`). |
| **Dashboard Reservoir Bands (dated Nov 26, 2026 — `Critical Band`)** | Angat: **`205.99 m`** (`Drawdown Caution`; Min Op `180.0 m`, NHWL `212.0 m`) \| Ipo: **`100.55 m`** (`Spill Watch`; Min Op `98.0 m`, NHWL `101.0 m`) \| Bustos: **`17.30 m`** (`Gate Alert`; Min Op `15.0 m`, NHWL `17.5 m`). |
| **Micro-Climate & LST Console (`/microclimate`)** | `0` Active Steep-Slope Erosion Alerts (`>30°`), `0` Sustained Thermal Clusters, Peak `+ΔLST = 0.00 °C`, Total Sustained Degraded Area = `0.00 ha` (*"No Thermal Degradation Reports Found"*). |

---

## 3. Real-World Authoritative Ground-Truth Data (Angat Watershed, Bulacan)

### 3.1 Live PAGASA Dam Telemetry & Basin Rainfall (November 26, 2026)

| Parameter | Authoritative Real-World Observation | Date / Timestamp | Primary Source |
| :--- | :--- | :---: | :--- |
| **Angat Dam Reservoir Water Level (RWL)** | **`210.23 m`** (`+0.07 m` from `210.16 m` on Nov 25, 2026) | Nov 26, 2026, 8:00 AM | [DOST-PAGASA Dam Information](https://pagasa.dost.gov.ph/flood#dam-information) |
| **Angat Dam NHWL & Rule Curve** | NHWL: **`210.00 m`** (flood season; managed up to `212.00 m` non-flood); Rule Curve: **`204.58 m`** (`+0.23 m` above NHWL, `+5.65 m` above rule curve) | Nov 26, 2026, 8:00 AM | [DOST-PAGASA Dam Information](https://pagasa.dost.gov.ph/flood#dam-information) |
| **Angat Dam Gate Opening & Inflow** | **0 gates open** (no spilling); **Inflow = `5.65 m³/s` (cms)** | Nov 26, 2026, 8:00 AM | [DOST-PAGASA Dam Information](https://pagasa.dost.gov.ph/flood#dam-information) |
| **Ipo Dam Status** | RWL: **`99.80 m`** (down from `100.33 m`; NHWL `101.10 m`); **0 gates open**; **Inflow = `0.00 m³/s`** | Nov 26, 2026, 8:00 AM | [DOST-PAGASA Dam Information](https://pagasa.dost.gov.ph/flood#dam-information) |
| **Angat Sub-Basin 24h Observed & Forecast Rain** | Observed 24h: **No significant rainfall recorded**; 24h Forecast: **`0–10 mm`**; Dam levels expected steady | Nov 26, 2026 | [DOST-PAGASA Hydro-Meteorological Updates](https://www.pagasa.dost.gov.ph) |
| **Synoptic Weather & Bulacan Advisories** | **Easterlies** & localized afternoon/evening thunderstorms; periodic short-term PAGASA NCR-PRSD thunderstorm advisories flagging Norzagaray & DRT for isolated showers (`22–33 °C`); **no active typhoon or PAGASA Red/Orange Warning** | Late Nov 2026 | [DOST-PAGASA](https://www.pagasa.dost.gov.ph) \| [Bulacan PDRRMO](https://pdrrmo.bulacan.gov.ph) |
| **2026 Seasonal Context & NWRB/MWSS Outlook** | Recovered from historic July 2026 drought low (`150.42–150.6 m`) via *Habagat* rains; PAGASA/NWRB/MWSS issue **El Niño watch** projecting `60%–99%` watershed rainfall deficits (Dec 2026–Feb 2027) against `~75 m³/s` allocations (projected drawdown to `~202.06 m` end-Dec, `~191.75 m` end-Jan, `~180.05 m` end-Feb) | Nov 2026 | [DOST-PAGASA](https://www.pagasa.dost.gov.ph) \| [ABS-CBN News / NWRB-PAGASA Briefing](https://news.abs-cbn.com) \| [BusinessWorld](https://www.bworldonline.com) |

### 3.2 DENR-MGB, NDRRMC & Bulacan PDRRMO Geohazard Baselines

| Agency / Jurisdiction | Authoritative Geohazard & Advisory Profile | Source |
| :--- | :--- | :--- |
| **PAGASA Official Rainfall Warnings** | **Yellow:** `7.5–15 mm/hr` \| **Orange:** `15–30 mm/hr` \| **Red:** `>30 mm/hr` (or `>65 mm` sustained over 3 hours, signaling immediate evacuation for severe flooding/landslides). | [DOST-PAGASA](https://www.pagasa.dost.gov.ph) |
| **DENR-MGB Region III — Doña Remedios Trinidad (DRT)** | Largest, most mountainous Bulacan municipality spanning the southern Sierra Madre. Interior barangays (**Camachin, Kalawakan, Talbak, Bayabas, Pulong Sampalok, Sapang Bulak**) carry **Moderate to High / Very High susceptibility** to rain-induced landslides and upland flash floods due to steep terrain and complex volcanic-sedimentary geology (e.g., Bayabas Formation). | [DENR-MGB](https://www.mgb.gov.ph) \| [Bulacan PDRRMO](https://pdrrmo.bulacan.gov.ph) |
| **DENR-MGB Region III — Norzagaray** | **Barangay San Lorenzo** designated **High** landslide susceptibility; **San Mateo** (Bitbit River) Moderate with localized slope/riverbank failure hotspots; low-lying riverside barangays (**Matictic, San Mateo, Poblacion**) exposed to rapid flooding during Angat/Ipo dam releases. | [DENR-MGB](https://www.mgb.gov.ph) \| [Bulacan PDRRMO](https://pdrrmo.bulacan.gov.ph) |
| **NDRRMC / Operation Listo** | Pre-emptive/forced evacuation triggers tied to sustained PAGASA heavy rainfall advisories, MGB geohazard barangay lists, and Angat/Ipo/Bustos spillway gate openings. | [Bulacan PDRRMO](https://pdrrmo.bulacan.gov.ph) |

### 3.3 Published Hydrological, Topographic & Erosion Baselines (Angat Watershed)

| Baseline Parameter | Published Ground-Truth Value / Range | Authoritative Reference |
| :--- | :--- | :--- |
| **Watershed Reserve & Catchment Area** | Proclamation area: **`62,309 ha`** (`55,709 ha` MWD Angat Dam sub-catchment + `~6,600 ha` Ipo Pilot Reserve); effective upstream drainage area: **`568 km²`** (`546–573 km²` across NPC/JICA/SWAT studies). | [ADB / DENR-MWSS Watershed Reports](https://www.adb.org) \| [JICA](https://www.jica.go.jp) |
| **Elevation & Slope Distribution** | Elevation: `~53–490 masl` at river channels up to `1,206–1,400+ masl` (upper Matulid/Sierra Madre ridges). DENR slope classes predominantly **18–30% (Steep)**, **30–50% (Very Steep)**, and **>50% (`>26.6°`; `>58%` = `>30°`, Severely Steep)** across interior DRT. | [DENR](https://www.denr.gov.ph) \| [DENR-BMB](https://bmb.gov.ph) \| [Province of Bulacan](https://bulacan.gov.ph) |
| **Annual Rainfall & Runoff Ratio** | Basin long-term mean: **`2,155 mm/yr`** up to **`3,000–4,000+ mm/yr`** at upper Sierra Madre NPC/PAGASA gauges (**Maputi, Matulid, Talaguio**; `4,500+ mm/yr` in La Niña). High mean annual runoff ratio **`~0.77`**; dense forest/brushland covers `~95.5%` of the reserve. | [MDPI Water / Angat Hydro-Meteorological Studies](https://www.mdpi.com) \| [JICA](https://www.jica.go.jp) |
| **Reservoir Storage & Extreme Typhoon Benchmarks** | Gross storage: **`~850 MCM`** (`850,000,000 m³`); Spillway capacity: **`4,200 m³/s`**; PMF / Design flood inflow: **`5,800 m³/s`** (typhoon daily peaks `>1,000 m³/s`). Historical storms: **Typhoon Ulysses (Nov 2020)** `>200 mm/24h`, Angat peaked at `211.30 m` (spilling); **Typhoon Karding (Sep 2022)** up to `255.8 mm/24h`, Angat rose `~7 m`; **Habagat/Carina (Jul 2024)** `461.4 mm/24h` at Science Garden (exceeding Ondoy `455 mm`), Angat jumped `>4 m` in 24h (`178.41 → 182.80 m`). | [DOST-PAGASA](https://www.pagasa.dost.gov.ph) \| [JICA](https://www.jica.go.jp) \| [MDPI](https://www.mdpi.com) |
| **RUSLE Rainfall Erosivity (`R`-Factor, SI)** | Southeast Asia / Philippines tropical monsoon zones exceed **`5,000 MJ·mm·ha⁻¹·h⁻¹·yr⁻¹`** (localized typhoon peaks `>10,000 MJ·mm·ha⁻¹·h⁻¹·yr⁻¹`) per Panagos et al. (2017) GloREDa. | [ESDAC / GloREDa (Panagos et al., 2017)](https://esdac.jrc.ec.europa.eu) |
| **Philippine Upland Soil Erosion Rates (`t/ha/yr`)** | Dense tropical forest: **`0.2–5 t/ha/yr`** \| Open grasslands / denuded slopes: **`50–260 t/ha/yr`** \| Bare cultivated slopes / active *kaingin*: **`170–500+ t/ha/yr`** (PCARRD/DOST, World Bank, Luzon watershed assessments). | [FAO](https://www.fao.org) \| [Visayas State Univ. / Asio Erosion Benchmarks](https://www.vsu.edu.ph) |

---

## 4. Side-by-Side Quantitative & Qualitative Comparison

### 4.1 Hydrological Impact (Runoff Volume & Peak Discharge)

| Dimension | TANAW Output (Cluster `#4`, `4.20 ha`, DRT) | Real-World Ground Truth / Hydrological Benchmark | Quantitative Discrepancy & Assessment |
| :--- | :--- | :--- | :--- |
| **Rainfall Forcing** | Default: **`200 mm / 6h`** (`33.33 mm/hr`, `amc2` — `antecedent_rain_7d_mm = null`) | **Nov 26, 2026 Live:** `0 mm` observed / `0–10 mm` 24h forecast.<br>**PAGASA Red Warning Threshold:** `>30 mm/hr` (`>65 mm/3h`). | **Live mismatch (`∞` / `20×`):** Does not reflect Nov 26 dry weather (where TANAW's own SCS-CN yields `0.00 m³` at `0 mm` and `+62.45 m³` at `10 mm`).<br>**Scenario validity:** `33.33 mm/hr` *does* accurately represent a sustained PAGASA Red Warning stress test. |
| **Runoff Depth & Volume Delta (`200 mm / 6h`)** | Pre: `119.32 mm` (`5,011.61 m³`)<br>Post: `178.60 mm` (`7,501.25 m³`)<br>**Delta: `+59.28 mm` (`+2,490 m³`)** | SCS-CN + Huang et al. (2006) steep-slope (`α = tan 30.33° = 0.585`) yields `CN 72.99 → 92.95` (valid within Huang's `0.14–1.40 m/m` range). Angat Reservoir gross capacity = `850,000,000 m³`. | **Order-of-magnitude realistic at patch scale** (`59.7% → 89.3%` runoff ratio matches tropical clay-loam clearing). At reservoir scale, `+2,490 m³` is `0.00029%` of Angat Dam storage — locally hazardous to DRT barangay tributaries (`Camachin`, `Kalawakan`, `Bayabas`, `Sapang Bulak`), not reservoir-filling alone. |
| **Peak Discharge & Surge (`200 mm / 6h`)** | Pre: `1.36 m³/s`<br>Post: **`2.75 m³/s`** (`65.59 m³/s/km²`)<br>**Delta: `+1.40 m³/s`** (`+103.3%`) | **True 6-hr NRCS (`D = 6h`, `Tp = 3.07h`):** Pre `0.32` → Post **`0.51 m³/s`** (Delta **`+0.19 m³/s`**).<br>**Rational Ceiling (`C=1.0`, `I=33.3 mm/h`):** **`0.39 m³/s`**.<br>**Live Angat Dam Total Inflow (568 km²):** **`5.65 m³/s`**. | **Severe Overestimation (`5.41×` post peak; `7.37×` delta):** Clamping `d_eff_hr = min(dur_hr, 1.0)` in [`hydrology.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/hydrology.py#L411-L418) makes a single `4.20 ha` patch output **48.8%** of the entire `568 km²` Angat Dam's actual Nov 26 inflow and **7.08×** the 100%-impervious Rational ceiling for uniform 6h rain. |
| **Risk Tier Progression Across Storms** | `100 mm`: **`Critical`** (`+1,783 m³`, `+0.81 m³/s`)<br>`200 mm`: **`Critical`** (`+2,490 m³`, `+1.40 m³/s`)<br>`350 mm`: **`High`** (`+2,935 m³`, `+2.03 m³/s`) | Physical hazard increases strictly monotonically with rainfall intensity (`350 mm / 6h` = Ondoy/Carina extreme class). | **Critical Logic Bug (Hazard Inversion):** At `350 mm`, `delta_Qp / Qp_pre` drops to `64.4%` (`<75%`) while `delta_V` (`2,935 m³`) stays `<5,000 m³`, causing an Ondoy-class typhoon to be rated **less severe** than a moderate monsoon. |

### 4.2 Erosion Risk (`>30°` Slope) & Landslide Susceptibility

| Dimension | TANAW Live UI Output (Cluster `#4`) | Real-World Ground Truth (DENR-MGB / Luzon RUSLE) | Quantitative Discrepancy & Assessment |
| :--- | :--- | :--- | :--- |
| **Steep-Slope Alert Trigger (`>30°`)** | **Absent (`0` active alerts across watershed; panel hidden in Inspector)** | Interior DRT (`15.0420° N, 121.1825° E`; barangays Camachin, Kalawakan, Bayabas, Sapang Bulak) lies in rugged Sierra Madre `>30%–50%+` slope terrain with **Moderate–High / Very High DENR-MGB landslide susceptibility**. | **Critical False Negative:** Hydrology (`30.33°`) and Threat Matrix (`30.21°`) both recognize Cluster `#4` as `>30°`, yet Erosion Alerting silently returns `None` because `/events/4` has `slope_deg: null` ([`microclimate.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/microclimate.py#L374-L377)). |
| **RUSLE Annual Soil Loss (`t/ha/yr`)** | **Not rendered** (`max_soil_loss_t_ha_yr: null`).<br>*Simulated counterfactual if `30.33°` passed to `compute_erosion_metrics()`*: **`1,190.88 t/ha/yr`** (dry/null rain, `LSI=0.61 Watch`) to **`1,720.16 t/ha/yr`** (`>300 mm/30d` wet, `LSI=0.69 High`). | Dense forest: `0.2–5 t/ha/yr`.<br>Denuded upland slopes: `50–260 t/ha/yr`.<br>Active *kaingin* / bare mountain slopes: **`170–500+ t/ha/yr`**.<br>GloREDa SI `R`-factor: `5,000–10,000+ MJ·mm/(ha·h·yr)`. | **Dual Discrepancy:** (1) `R` (`4,500–6,500`) and `K` (`0.032`) are realistic for Luzon, **but** (2) applying McCool `LS = 18.59` over an unbroken `L_p = 120 m` cap with bare `C = 0.445` inflates estimated soil loss **2.4×–3.4× above** upper Luzon *kaingin* benchmarks (`500 t/ha/yr`). |

### 4.3 Threat Classification, Dam Telemetry & Co-Occurrence

| Dimension | TANAW Live Output (Nov 26, 2026) | Real-World Ground Truth (Nov 26, 2026) | Assessment |
| :--- | :--- | :--- | :--- |
| **Threat Matrix (`angat_500m_17_20`)** | **`85.22 / 100` (`Imminent`)**, driver `clearing_contagion`, `53.4 m` to road (`DRT-Camachin Timber Haul Trail`), `30.21°` slope (`angat_topographic_prior`). | DENR/MWSS studies identify interior DRT logging trails and edge clearings as primary watershed encroachment vectors; `~95.5%` of reserve remains forested. | **Qualitatively aligned** for patrol prioritization, but slope comes from a linear lat/lon regression (`6 + 115*(lon-120.99) + 18*(lat-14.92)`) rather than a real 30 m DEM, missing local ridge/valley topography. |
| **Angat / Ipo Dam Levels** | Angat: **`205.99 m`** (`Drawdown Caution`, `Critical Band`)<br>Ipo: **`100.55 m`** (`Spill Watch`)<br>Bustos: **`17.30 m`** (`Gate Alert`) | Angat: **`210.23 m`** (`+0.23 m` above `210 m` NHWL, `0` gates open, `5.65 m³/s` inflow)<br>Ipo: **`99.80 m`** (NHWL `101.10 m`, `0` gates, `0.00 m³/s`) | **Direct Telemetry Error:** Angat is **`-4.24 m` too low** (triggering a false `Drawdown Caution` when the reservoir is actually above NHWL), and Ipo is **`+0.75 m` too high** (triggering a false `Spill Watch`). Caused by static synthetic curves in [`seed_demo_data.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/seed_demo_data.py#L92-L175). |
| **Hydrological Co-Occurrence** | Inspector displays *"No NWRB dam drawdowns or NDRRMC flood incidents co-occurred"* despite Alert `#4` holding `correlated_dam_ids: [43, 47]` and `correlated_flood_ids: [6, 7, 8]`. | No active Bulacan flood event or dam spilling on Nov 26, 2026. | **Internal Data-Hydration Bug:** Backend links correlation IDs on `Alert`, but `EventDossier` returns empty lists `[]` to the Inspector. |

---

## 5. Model Realism Analysis, Root-Cause Discrepancies & Calibration Recommendations

### 5.1 Summary of Verified Code-Level Root Causes

1. **Peak Discharge 1-Hour Duration Clamp (`High Severity — Math Bug`)**  
   In [`backend/app/services/hydrology.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/hydrology.py#L411-L418):
   ```python
   d_eff_hr = min(dur_hr, 1.0)
   tp_pre_hr = (d_eff_hr / 2.0) + 0.6 * (tc_pre_min / 60.0)
   qp_post_m3s = (0.208 * area_km2 * q_post_mm) / tp_post_hr
   ```
   Using `d_eff_hr = 1.0` with total 6-hour runoff `q_post_mm` violates temporal distribution physics for a 6-hour storm (`dur_hr = 6.0`). For a 4.20 ha patch with `t_c = 6.64 min`, `t_c << D`, so equilibrium discharge approaches the Rational peak (`0.39 m³/s` at uniform `33.33 mm/hr`), or `~0.51–0.90 m³/s` under a peaked SCS Type II/III storm hyetograph — not `2.75 m³/s`.

2. **Non-Monotonic Risk Tier Inversion (`High Severity — Decision-Support Bug`)**  
   In [`backend/app/services/hydrology.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/hydrology.py#L342-L351), `CRITICAL` depends on relative `peak_surge_ratio >= 0.75` when `flood_volume_delta_m3 < 5000`. Because `Q_post / Q_pre → 1` as `P → ∞` in SCS-CN, larger storms produce *smaller* percentage surges (`212%` at `100 mm` → `103%` at `200 mm` → `64.4%` at `350 mm`), paradoxically downgrading an Extreme Typhoon below a Moderate Monsoon.

3. **Erosion Alert Silent Drop on `slope_deg = null` (`High Severity — False Negative`)**  
   In [`backend/app/services/microclimate.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/microclimate.py#L374-L377), `evaluate_erosion_landslide_risk()` immediately returns `None` if `event.slope_deg is None`, whereas [`hydrology.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/hydrology.py#L39) and [`threat_matrix.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/threat_matrix.py#L58) fall back to `estimate_angat_slope_deg()`. Additionally, [`seed_demo_data.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/seed_demo_data.py#L381-L398) seeds events without `slope_deg` and never invokes `evaluate_erosion_landslide_risk()`.

4. **RUSLE Over-Prediction on Steep Slopes (`Medium Severity — Calibration`)**  
   In [`backend/app/services/microclimate.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/microclimate.py#L331-L340), setting `L_p = clamp(sqrt(area_m2), 22.13, 120.0)` with `m = 0.5` and `S = 16.8*sin(theta) - 0.50` produces `LS = 18.59` at `30.33°`, driving soil loss to `1,191–1,720 t/ha/yr` — well above field-validated Luzon bare-slope erosion (`170–500 t/ha/yr`) because hillslope flow convergence transitions from sheet/rill erosion to concentrated channels well before `120 m` (typically `30–60 m` effective slope length on rugged Sierra Madre terrain).

5. **Static Synthetic Telemetry vs. Live PAGASA/NWRB Feeds (`High Severity — Operational Fidelity`)**  
   [`backend/seed_demo_data.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/seed_demo_data.py#L92-L175) populates synthetic dam elevations (`205.99 m` vs. live `210.23 m` on Nov 26, 2026) and leaves `rainfall_7d_mm` / `rainfall_30d_mm` unpopulated (`null`), preventing AMC-I/III soil moisture adjustment and creating misleading `Drawdown Caution` / `Spill Watch` banners.

---

### 5.2 Prioritized Calibration & Engineering Recommendations

| Priority | Component | Concrete Fix / Calibration Action |
| :---: | :--- | :--- |
| **P0** | **Peak Discharge Hydrology** ([`hydrology.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/hydrology.py#L411-L418)) | Remove the `min(dur_hr, 1.0)` duration clamp when using total storm `Q_mm`. Either (a) convolve incremental SCS-CN excess rainfall over a 6-hour PAGASA/SCS Type II storm hyetograph (e.g., 15-min time steps) with the unit hydrograph, or (b) use full `D = dur_hr` (`Tp = D/2 + 0.6*Tc`) for uniform-storm screening, keeping peak discharges within physical Rational/NRCS bounds (`~0.5–0.9 m³/s` for `4.20 ha` at `200 mm/6h`). |
| **P0** | **Monotonic Risk Tiers** ([`hydrology.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/hydrology.py#L333-L351)) | Base `RunoffRiskTier` on **absolute physical impact thresholds** (e.g., `flood_volume_delta_m3`, `peak_discharge_delta_m3s`, and `peak_discharge_post_m3s` × slope hazard) rather than relative `delta_Qp / Qp_pre` alone, guaranteeing that higher rainfall never downgrades a cluster's risk tier. |
| **P0** | **Steep-Slope Erosion Parity** ([`microclimate.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/app/services/microclimate.py#L374-L377), [`seed_demo_data.py`](file:///C:/Users/Joevan%20Delos%20Santos/.gemini/antigravity/worktrees/tanaw-watershed-monitoring/remediate_audit_findings_ml/backend/seed_demo_data.py#L378-L399)) | Sample Copernicus/SRTM DEM (or fall back to `estimate_angat_slope_deg()` with a `slope_estimated` flag) inside `evaluate_erosion_landslide_risk()` and persist `slope_deg` + `elevation_m` on every `DegradationEvent` during ingestion and seeding so `>30°` clusters never silently vanish from Erosion Risk monitoring. |
| **P1** | **Live PAGASA / NWRB Ingestion & UI Framing** | Replace static demo dam curves with a scheduled ingestion job polling [PAGASA Dam Information](https://pagasa.dost.gov.ph/flood#dam-information) and sub-basin 24h/7d rainfall gauges (Maputi, Matulid, Talaguio) to drive real `antecedent_rain_7d_mm` (AMC-I/II/III) and accurate dam status bands. Explicitly label Inspector runoff presets as **"Design-Storm Stress Tests"** alongside a **"Live 24h PAGASA Forecast"** scenario (`0–10 mm`). |
| **P1** | **RUSLE Calibration & Co-Occurrence Hydration** | Calibrate RUSLE `LS` slope length to `L_p ≤ 45–60 m` (or derive pixel-wise `LS` from 30 m Copernicus DEM flow accumulation) and apply a basin Sediment Delivery Ratio (SDR) so modeled steep-slope bare soil loss aligns with Luzon upland field benchmarks (`170–500 t/ha/yr`). Fix `EventDossier` serialization so `correlated_dam_ids` and `correlated_flood_ids` hydrate into `dam_correlations` / `flood_correlations` in the Inspector. |
