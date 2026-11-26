import { Component, EventEmitter, Input, Output } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router, RouterLink, RouterLinkActive } from '@angular/router';
import { AuthService } from '../../core/services/auth.service';

@Component({
  selector: 'app-header',
  standalone: true,
  imports: [CommonModule, RouterLink, RouterLinkActive],
  templateUrl: './app-header.component.html',
  styleUrl: './app-header.component.scss',
})
export class AppHeaderComponent {
  @Input() subtitle = 'Angat Watershed Monitoring Console';
  @Input() proclamationRef = '';
  @Input() showRefresh = false;
  @Input() isRefreshing = false;

  @Output() refreshClicked = new EventEmitter<void>();

  constructor(
    private readonly authService: AuthService,
    private readonly router: Router
  ) {}

  get officeLabel(): string {
    return this.authService.getOfficeLabel();
  }

  onRefresh(): void {
    if (!this.isRefreshing) {
      this.refreshClicked.emit();
    }
  }

  onLogout(): void {
    this.authService.logout();
    void this.router.navigate(['/login']);
  }
}
