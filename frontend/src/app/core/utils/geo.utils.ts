export interface GeoJsonGeometry {
  type: 'Point' | 'Polygon' | 'MultiPolygon' | string;
  coordinates: unknown;
}

export interface LatLngPoint {
  lat: number;
  lng: number;
}

export interface UtmCoordinate {
  zone: number;
  hemisphere: 'N' | 'S';
  easting: number;
  northing: number;
  formatted: string;
}

/**
 * Extracts a representative centroid (lat, lng) from a GeoJSON geometry
 * returned by the TANAW FastAPI backend (EPSG:4326, [lng, lat] coordinate order).
 */
export function extractGeometryCentroid(
  geometry: GeoJsonGeometry | null | undefined,
  fallbackIndex = 0
): LatLngPoint {
  if (!geometry || !geometry.coordinates) {
    return {
      lat: 14.95 + (fallbackIndex * 0.012) % 0.14,
      lng: 121.08 + (fallbackIndex * 0.015) % 0.16,
    };
  }

  if (geometry.type === 'Point') {
    const coords = geometry.coordinates as number[];
    if (Array.isArray(coords) && coords.length >= 2) {
      return { lng: Number(coords[0]), lat: Number(coords[1]) };
    }
  }

  if (geometry.type === 'Polygon') {
    const rings = geometry.coordinates as number[][][];
    if (Array.isArray(rings) && rings.length > 0 && rings[0].length > 0) {
      return computeRingCentroid(rings[0]);
    }
  }

  if (geometry.type === 'MultiPolygon') {
    const polys = geometry.coordinates as number[][][][];
    if (
      Array.isArray(polys) &&
      polys.length > 0 &&
      polys[0].length > 0 &&
      polys[0][0].length > 0
    ) {
      return computeRingCentroid(polys[0][0]);
    }
  }

  return {
    lat: 14.95 + (fallbackIndex * 0.012) % 0.14,
    lng: 121.08 + (fallbackIndex * 0.015) % 0.16,
  };
}

function computeRingCentroid(ring: number[][]): LatLngPoint {
  const count = ring.length > 1 &&
    ring[0][0] === ring[ring.length - 1][0] &&
    ring[0][1] === ring[ring.length - 1][1]
    ? ring.length - 1
    : ring.length;

  if (count <= 0) {
    return { lat: 14.96, lng: 121.11 };
  }

  let sumLng = 0;
  let sumLat = 0;
  for (let i = 0; i < count; i++) {
    sumLng += Number(ring[i][0]);
    sumLat += Number(ring[i][1]);
  }
  return {
    lat: sumLat / count,
    lng: sumLng / count,
  };
}

/**
 * Extracts outer ring [lat, lng] pairs from a GeoJSON Polygon/MultiPolygon
 * for Leaflet polygon & mask rendering.
 */
export function extractOuterRingLatLngs(
  geometry: GeoJsonGeometry | null | undefined
): [number, number][] {
  if (!geometry || !geometry.coordinates) {
    return [];
  }

  if (geometry.type === 'Polygon') {
    const rings = geometry.coordinates as number[][][];
    if (Array.isArray(rings) && rings.length > 0) {
      return rings[0].map((pt) => [Number(pt[1]), Number(pt[0])]);
    }
  }

  if (geometry.type === 'MultiPolygon') {
    const polys = geometry.coordinates as number[][][][];
    if (Array.isArray(polys) && polys.length > 0 && polys[0].length > 0) {
      return polys[0][0].map((pt) => [Number(pt[1]), Number(pt[0])]);
    }
  }

  return [];
}

/**
 * Converts WGS84 (latitude, longitude in decimal degrees) to UTM coordinates.
 * Defaults to UTM Zone 51N (EPSG:32651) used by Angat Watershed Sentinel-2 rasters.
 */
export function latLngToUtm(lat: number, lng: number, forceZone = 51): UtmCoordinate {
  const a = 6378137.0; // WGS84 semi-major axis
  const f = 1 / 298.257223563;
  const k0 = 0.9996;
  const e2 = 2 * f - f * f;
  const ep2 = e2 / (1 - e2);

  const zone = forceZone || Math.floor((lng + 180) / 6) + 1;
  const lonOrigin = (zone - 1) * 6 - 180 + 3; // 123 deg E for Zone 51

  const latRad = (lat * Math.PI) / 180;
  const lonRad = (lng * Math.PI) / 180;
  const lonOriginRad = (lonOrigin * Math.PI) / 180;

  const sinLat = Math.sin(latRad);
  const cosLat = Math.cos(latRad);
  const tanLat = Math.tan(latRad);

  const N = a / Math.sqrt(1 - e2 * sinLat * sinLat);
  const T = tanLat * tanLat;
  const C = ep2 * cosLat * cosLat;
  const A = cosLat * (lonRad - lonOriginRad);

  const M =
    a *
    ((1 - e2 / 4 - (3 * e2 * e2) / 64 - (5 * e2 * e2 * e2) / 256) * latRad -
      ((3 * e2) / 8 + (3 * e2 * e2) / 32 + (45 * e2 * e2 * e2) / 1024) *
        Math.sin(2 * latRad) +
      ((15 * e2 * e2) / 256 + (45 * e2 * e2 * e2) / 1024) *
        Math.sin(4 * latRad) -
      ((35 * e2 * e2 * e2) / 3072) * Math.sin(6 * latRad));

  const easting =
    k0 *
      N *
      (A +
        ((1 - T + C) * A * A * A) / 6 +
        ((5 - 18 * T + T * T + 72 * C - 58 * ep2) * Math.pow(A, 5)) / 120) +
    500000.0;

  let northing =
    k0 *
    (M +
      N *
        tanLat *
        ((A * A) / 2 +
          ((5 - T + 9 * C + 4 * C * C) * Math.pow(A, 4)) / 24 +
          ((61 - 58 * T + T * T + 600 * C - 330 * ep2) * Math.pow(A, 6)) /
            720));

  const hemisphere: 'N' | 'S' = lat >= 0 ? 'N' : 'S';
  if (hemisphere === 'S') {
    northing += 10000000.0;
  }

  const roundedE = Math.round(easting);
  const roundedN = Math.round(northing);

  return {
    zone,
    hemisphere,
    easting: roundedE,
    northing: roundedN,
    formatted: `${zone}${hemisphere} ${roundedE}E ${roundedN}N`,
  };
}

/**
 * Formats decimal degrees into a crisp operational string (e.g. "14.9220° N, 121.0525° E").
 */
export function formatLatLng(lat: number, lng: number): string {
  const ns = lat >= 0 ? 'N' : 'S';
  const ew = lng >= 0 ? 'E' : 'W';
  return `${Math.abs(lat).toFixed(4)}° ${ns}, ${Math.abs(lng).toFixed(4)}° ${ew}`;
}
