import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { NotificationService, NotifyTestResponse } from './notification.service';
import { SidebarComponent } from '../../shared/sidebar/sidebar.component';
import { AppHeaderComponent } from '../../shared/app-header/app-header.component';
import { AuthService } from '../../core/services/auth.service';

@Component({
  selector: 'app-notification-preview',
  standalone: true,
  imports: [CommonModule, RouterLink, SidebarComponent, AppHeaderComponent],
  templateUrl: './notification-preview.component.html',
  styleUrl: './notification-preview.component.scss',
})
export class NotificationPreviewComponent implements OnInit {
  alertId!: number;
  selectedChannel: 'sms' | 'email' = 'email';
  result: NotifyTestResponse | null = null;
  isSending = false;
  errorMessage = '';
  userInitials = '';
  officeLabel = '';

  smsPreview = 'TANAW ALERT: Vegetation loss detected near your area. Log in to the dashboard to view details. This is a government advisory — do not reply.';
  emailSubject = 'TANAW Watershed Alert — Action May Be Required';
  emailPreview = 'A vegetation-loss event has been flagged in your monitored area, with possible correlation to recent dam or flood data. Please log in to the TANAW dashboard to review full details and confirm or dismiss this alert.';

  constructor(
    private route: ActivatedRoute,
    private notificationService: NotificationService,
    private authService: AuthService
  ) {}

  ngOnInit(): void {
    this.officeLabel = this.authService.getOfficeLabel();
    this.userInitials = this.officeLabel.slice(0, 2).toUpperCase();
    this.alertId = Number(this.route.snapshot.paramMap.get('id'));
  }

  selectChannel(channel: 'sms' | 'email'): void {
    if (channel === 'sms') return; // not available yet — future work per thesis Ch. 5
    this.selectedChannel = channel;
    this.result = null;
  }

  sendTest(): void {
    this.isSending = true;
    this.errorMessage = '';
    this.notificationService.sendTest(this.alertId, this.selectedChannel).subscribe({
      next: (data) => {
        this.result = data;
        this.isSending = false;
      },
      error: (err) => {
        this.errorMessage = err.error?.detail || 'Could not send test notification.';
        this.isSending = false;
      },
    });
  }
}
