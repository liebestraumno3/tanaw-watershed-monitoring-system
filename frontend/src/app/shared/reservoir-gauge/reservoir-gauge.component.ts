import { Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';

export interface DamLevelReading {
  dam_name: string;
  level_m: number;
  reading_date: string;
}

export type ReservoirStatusTone = 'normal' | 'caution' | 'critical';

export interface ReservoirGaugeModel {
  damName: string;
  levelM: number;
  readingDateLabel: string;
  scaleMin: number;
  scaleMax: number;
  minOp: number;
  normalHigh: number;
  levelPct: number;
  minOpPct: number;
  normalHighPct: number;
  statusLabel: string;
  tone: ReservoirStatusTone;
  thresholdNote: string;
}

interface DamBandSpec {
  scaleMin: number;
  scaleMax: number;
  minOp: number;
  normalHigh: number;
  evaluate: (levelM: number) => { statusLabel: string; tone: ReservoirStatusTone };
  thresholdNote: string;
}

const DAM_BAND_SPECS: Record<string, DamBandSpec> = {
  angat: {
    scaleMin: 160,
    scaleMax: 220,
    minOp: 180,
    normalHigh: 212,
    thresholdNote: 'Min Op 180.0 m | Caution < 210.0 m | Normal High 212.0 m',
    evaluate: (levelM: number) => {
      if (levelM < 180) {
        return { statusLabel: 'Critical Low', tone: 'critical' };
      }
      if (levelM < 210) {
        return { statusLabel: 'Drawdown Caution', tone: 'caution' };
      }
      if (levelM >= 212) {
        return { statusLabel: 'Spill Watch', tone: 'caution' };
      }
      return { statusLabel: 'Normal Operating', tone: 'normal' };
    },
  },
  ipo: {
    scaleMin: 95,
    scaleMax: 102,
    minOp: 98,
    normalHigh: 101,
    thresholdNote: 'Min Op 98.0 m | Spill Watch >= 100.5 m | Normal High 101.0 m',
    evaluate: (levelM: number) => {
      if (levelM >= 100.5) {
        return { statusLabel: 'Spill Watch', tone: 'critical' };
      }
      if (levelM < 98) {
        return { statusLabel: 'Drawdown Caution', tone: 'caution' };
      }
      return { statusLabel: 'Normal Operating', tone: 'normal' };
    },
  },
  bustos: {
    scaleMin: 14,
    scaleMax: 18.5,
    minOp: 15,
    normalHigh: 17.5,
    thresholdNote: 'Min Op 15.0 m | Gate Alert >= 17.3 m | Normal High 17.5 m',
    evaluate: (levelM: number) => {
      if (levelM >= 17.3) {
        return { statusLabel: 'Gate Alert', tone: 'critical' };
      }
      if (levelM < 15) {
        return { statusLabel: 'Drawdown Caution', tone: 'caution' };
      }
      return { statusLabel: 'Normal Operating', tone: 'normal' };
    },
  },
};

@Component({
  selector: 'app-reservoir-gauge',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './reservoir-gauge.component.html',
  styleUrl: './reservoir-gauge.component.scss',
})
export class ReservoirGaugeComponent {
  @Input() damLevels: DamLevelReading[] = [];

  get gauges(): ReservoirGaugeModel[] {
    return this.damLevels.map((dam) => this.buildGauge(dam));
  }

  private buildGauge(dam: DamLevelReading): ReservoirGaugeModel {
    const key = dam.dam_name.trim().toLowerCase().replace(/\s+dam$/i, '');
    const spec = DAM_BAND_SPECS[key] ?? this.fallbackSpec(dam.level_m);
    const evaluated = spec.evaluate(dam.level_m);

    return {
      damName: dam.dam_name,
      levelM: dam.level_m,
      readingDateLabel: this.formatReadingDate(dam.reading_date),
      scaleMin: spec.scaleMin,
      scaleMax: spec.scaleMax,
      minOp: spec.minOp,
      normalHigh: spec.normalHigh,
      levelPct: this.toPercent(dam.level_m, spec.scaleMin, spec.scaleMax),
      minOpPct: this.toPercent(spec.minOp, spec.scaleMin, spec.scaleMax),
      normalHighPct: this.toPercent(spec.normalHigh, spec.scaleMin, spec.scaleMax),
      statusLabel: evaluated.statusLabel,
      tone: evaluated.tone,
      thresholdNote: spec.thresholdNote,
    };
  }

  private fallbackSpec(levelM: number): DamBandSpec {
    const scaleMax = Math.max(Math.ceil(levelM * 1.2), 100);
    return {
      scaleMin: 0,
      scaleMax,
      minOp: Math.round(scaleMax * 0.5),
      normalHigh: Math.round(scaleMax * 0.9),
      thresholdNote: 'Reference elevation band',
      evaluate: () => ({ statusLabel: 'Normal Operating', tone: 'normal' }),
    };
  }

  private toPercent(value: number, min: number, max: number): number {
    if (max <= min) {
      return 0;
    }
    const raw = ((value - min) / (max - min)) * 100;
    return Math.max(0, Math.min(100, Number(raw.toFixed(1))));
  }

  private formatReadingDate(rawDate: string): string {
    if (!rawDate) {
      return 'Date unavailable';
    }
    const parsed = new Date(rawDate);
    if (Number.isNaN(parsed.getTime())) {
      return rawDate;
    }
    return parsed.toLocaleDateString('en-US', {
      month: 'short',
      day: '2-digit',
      year: 'numeric',
    });
  }
}
