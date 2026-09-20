# Feature Specification: Incident Dossier PDF Export & Before/After Slider

This document outlines the operational significance, functional requirements, and structural specifications for two high-value TANAW capstone features: the **Incident Dossier PDF Export** and the **Before & After Split-Screen Slider**.

---

## 1. Feature Justification & Defense Impact

### The "Before & After" Split-Screen Slider (Frontend Showstopper)

* **Problem**: Panelists and non-technical stakeholders often disengage when evaluating raw floating-point metrics (e.g., `ndvi_delta = -0.42`, `confidence = 0.945`).
* **Solution**: An interactive curtain slider overlaying the baseline canopy (true-color RGB) with the current scene (with degraded mask overlay).
* **Impact**: Converts abstract spectral indices into clear visual evidence of canopy loss, logging roads, or agricultural encroachment.

### The Incident Dossier PDF Export (Operational Maturity)

* **Problem**: Academic systems often fail to explain real-world handoffs to municipal DRRMOs or DENR rangers.
* **Solution**: A one-click dispatch generator that compiles confirmed alerts into a formal, print-ready, one-page PDF briefing.
* **Impact**: Validates that the platform serves as an operational decision-support tool producing legally viable field artifacts rather than just an exploratory dashboard.

---

## 2. Technical Architecture & Task Division

| Feature | Primary Layer | Core Libraries / Tools | Deliverable Artifact |
| --- | --- | --- | --- |
| **Split-Screen Slider** | Frontend (Angular) | CSS `clip-path` or Leaflet Side-by-Side | Interactive modal on `/imagery/before-after/:id` |
| **Incident Dossier** | Backend (FastAPI) | Jinja2, WeasyPrint / ReportLab | Printable PDF endpoint via `GET /events/{id}/dossier` |

---

## 3. Incident Dossier Specification

The generated dossier must fit on a single standard A4/Letter page and contain the following six core sections:

### I. Administrative Metadata

* **Header**: Official agency branding (e.g., *Republic of the Philippines – Province of Bulacan / DENR PENRO Bulacan / PDRRMO*).
* **Reference Data**: Unique Case/Alert ID, UTC/PHT generation timestamp, reporting officer/operator email, and system origin tag (`TANAW-AUTODISPATCH-V1`).

### II. Spatial & Tactical Coordinates

* **Coordinates**: Centroid location formatted in WGS84 decimal degrees (`[lat, lon]`) and DMS (Degrees, Minutes, Seconds) for field GPS handhelds.
* **Jurisdiction**: Affected municipality (Norzagaray, DRT, or San Jose del Monte) and nearest downstream barangay.
* **Access Reference**: Estimated radial distance to the nearest known logging trail, river access point, or perimeter road.

### III. Detection & Remote Sensing Metrics

* **Total Canopy Lost**: Surface area cleared expressed in hectares ($ha$) and square meters ($m^2$).
* **Spectral Shift**: $\Delta\text{NDVI}$ magnitude, baseline acquisition date, and post-event satellite pass date.
* **Classification Status**: Detection layer verification (`both` vs. `rule_based`) and Random Forest model confidence score (e.g., $0.945$).

### IV. Visual Evidence Plate

* Static side-by-side thumbnail crops (or dual-layer composite) illustrating:
* **Frame A**: Pre-clearing baseline canopy cover.
* **Frame B**: Current scene with the degraded cluster boundary outlined in red vector geometry.



### V. Watershed & Hydrological Correlation

* Automated impact correlation statement generated from downstream metrics:
* Reservoir drawdown tracking: *“Clearing located in sub-catchment feeding Angat Reservoir; co-occurs within 30-day window of a $\ge 0.5\text{m}$ recorded dam level drop.”*
* Flood vulnerability link: *“Positioned upstream of historical flood reporting zone [Barangay Name].”*



### VI. Field Verification & Sign-Off Section

A physical sign-off block for deployed patrol officers:

* **Inspection Outcome**: Checkboxes for `[ ] Confirmed Illegal Logging`, `[ ] Slash-and-Burn (Kaingin)`, `[ ] Natural Landslide / Erosion`, `[ ] False Positive (Seasonal/Cloud Noise)`.
* **Field Evidence Confiscated**: Log notes for machinery, cut timber volume, or charcoal pits.
* **Signatures**: Dedicated signature lines for the Patrolling Forest Ranger, Team Lead, and Municipal DRRMO Officer.