import { bootstrapApplication } from '@angular/platform-browser';
import { provideZonelessChangeDetection } from '@angular/core';
import { App } from './app/app';

/** Bootstraps the root Angular component with zoneless change detection. */
function startApplication(): void {
  bootstrapApplication(App, {
    providers: [provideZonelessChangeDetection()],
  }).catch((error: unknown) => console.error(error));
}

startApplication();
