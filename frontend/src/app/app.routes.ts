import { Routes } from '@angular/router';
import { LoginComponent } from './features/login/login.component';
import { DashboardComponent } from './features/dashboard/dashboard.component';
import { AlertsListComponent } from './features/alerts/alerts-list.component';
import { AlertDetailComponent } from './features/alert-detail/alert-detail.component';
import { NotificationPreviewComponent } from './features/notification-preview/notification-preview.component';
import { authGuard } from './core/guards/auth.guard';

export const routes: Routes = [
  { path: '', redirectTo: '/login', pathMatch: 'full' },
  { path: 'login', component: LoginComponent },
  { path: 'dashboard', component: DashboardComponent, canActivate: [authGuard] },
  { path: 'alerts', component: AlertsListComponent, canActivate: [authGuard] },
  { path: 'alerts/:id', component: AlertDetailComponent, canActivate: [authGuard] },
  { path: 'alerts/:id/notify', component: NotificationPreviewComponent, canActivate: [authGuard] },
];
