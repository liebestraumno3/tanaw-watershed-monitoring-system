import { Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';

export type RiskLevel = 'normal' | 'watch' | 'elevated';

@Component({
  selector: 'app-risk-badge',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './risk-badge.component.html',
  styleUrl: './risk-badge.component.scss',
})
export class RiskBadgeComponent {
  @Input() level: RiskLevel = 'normal';
  @Input() subtitle = 'FLOOD RISK';

  get label(): string {
    return this.level.toUpperCase();
  }
}
