import { Component } from '@angular/core';
import { CommonModule } from '@angular/common';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';

@Component({
  selector: 'app-microclimate-panel',
  standalone: true,
  imports: [CommonModule, AppHeaderComponent],
  templateUrl: './microclimate-panel.component.html',
  styleUrl: './microclimate-panel.component.scss',
})
export class MicroclimatePanelComponent {}
