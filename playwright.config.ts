import { defineConfig } from '@playwright/test';

// Locally (HEADED=1) we drive the real GPU via ANGLE-Vulkan on DISPLAY;
// in CI we use headless Chromium + SwiftShader.
const headed = !!process.env.HEADED;

export default defineConfig({
  testDir: './e2e',
  timeout: 300_000,
  workers: 1,
  reporter: 'list',
  use: {
    baseURL: 'http://127.0.0.1:4173',
    headless: !headed,
    // Headed local runs use the installed Google Chrome (real GPU drivers);
    // CI uses the downloaded Chromium headless shell (SwiftShader/temp GPU).
    ...(headed ? { channel: 'chrome' as const } : {}),
    launchOptions: {
      args: headed
        ? [
            '--no-sandbox',
            '--disable-gpu-sandbox',
            '--use-angle=vulkan',
            '--enable-features=Vulkan,WebGPUDeveloperFeatures',
          ]
        : process.platform === 'win32'
          ? ['--enable-unsafe-swiftshader']
          : ['--no-sandbox', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
    },
  },
  webServer: {
    command: 'npm run build && npm run preview -- --port 4173 --host 127.0.0.1',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: !process.env.CI,
    timeout: 240_000,
  },
});
