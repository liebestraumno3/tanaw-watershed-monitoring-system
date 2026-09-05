import { Component, Input, OnChanges } from '@angular/core';
import { CommonModule } from '@angular/common';

@Component({
  selector: 'app-sparkline',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './sparkline.component.html',
  styleUrl: './sparkline.component.scss',
})
export class SparklineComponent implements OnChanges {
  @Input() values: number[] = [];
  @Input() labels: string[] = [];
  @Input() title = '';

  pathD = '';
  peakValue = 0;
  peakLabel = '';

  private width = 800;
  private height = 60;

  ngOnChanges(): void {
    if (this.values.length === 0) return;
    const max = Math.max(...this.values);
    const min = Math.min(...this.values);
    const range = max - min || 1;
    const points = this.values.map((v, i) => {
      const x = (i / (this.values.length - 1)) * this.width;
      const y = this.height - ((v - min) / range) * this.height;
      return `${x},${y}`;
    });
    this.pathD = points.join(' ');
    this.peakValue = max;
    const peakIndex = this.values.indexOf(max);
    this.peakLabel = this.labels[peakIndex] || '';
  }
}
