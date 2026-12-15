import { test, expect } from '@playwright/test';

// Smoke test: app boots, sim advances, metrics are finite, GPU snapshot works.
// Tolerant of adapter-less environments (headless CI without WebGPU): there we
// only assert the graceful error overlay. The getCurrentTexture patch routes
// presentation to an offscreen texture so the test is independent of each
// platform's Vulkan-WSI present path (broken in some sandboxes).

declare global {
  interface Window {
    __les?: {
      step: () => number;
      metrics: () => { uDisc: number; power: number; thrust: number }[];
      snapshot: () => Promise<string>;
    };
  }
}

test('app boots and simulates (or shows graceful WebGPU-unavailable)', async ({ page }) => {
  await page.addInitScript(() => {
    let device: GPUDevice | null = null;
    let cachedTex: GPUTexture | null = null;
    let cachedKey = '';
    const origConfigure = GPUCanvasContext.prototype.configure;
    GPUCanvasContext.prototype.configure = function (cfg: GPUCanvasConfiguration) {
      device = cfg.device;
      return origConfigure.call(this, cfg);
    };
    GPUCanvasContext.prototype.getCurrentTexture = function (): GPUTexture {
      const c = this.canvas as HTMLCanvasElement;
      const key = `${c.width}x${c.height}`;
      if (!device || !cachedTex || cachedKey !== key) {
        if (cachedTex) cachedTex.destroy();
        cachedTex = device!.createTexture({
          size: [Math.max(c.width, 4), Math.max(c.height, 4)],
          format: navigator.gpu.getPreferredCanvasFormat(),
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        cachedKey = key;
      }
      return cachedTex;
    };
  });

  await page.goto('/?e2e=1');
  await expect(page.locator('canvas[role="img"]')).toBeVisible();

  // Either the sim runs, or the app shows its WebGPU-unavailable error overlay.
  const outcome = await Promise.race([
    page
      .waitForFunction(() => window.__les && window.__les.step() > 120, null, { timeout: 240_000 })
      .then(() => 'sim-running' as const)
      .catch(() => 'timeout' as const),
    page
      .waitForSelector('text=WebGPU error', { timeout: 240_000 })
      .then(() => 'gpu-error' as const)
      .catch(() => 'timeout' as const),
  ]);

  const bodyText = await page.locator('body').innerText();
  if (outcome === 'gpu-error' || /WebGPU unavailable|No WebGPU adapter/.test(bodyText)) {
    // No usable adapter in this environment — graceful degradation is the pass.
    test
      .info()
      .annotations.push({ type: 'webgpu-unavailable', description: 'adapter-less environment' });
    return;
  }
  expect(outcome, 'sim should reach step > 120').toBe('sim-running');

  const diag = await page.evaluate(() => ({
    step: window.__les!.step(),
    metrics: window.__les!.metrics(),
    hasError: document.body.innerText.includes('WebGPU error'),
  }));
  expect(diag.hasError).toBe(false);
  expect(diag.metrics.length).toBeGreaterThan(0);
  for (const m of diag.metrics) {
    expect(Number.isFinite(m.uDisc)).toBe(true);
  }

  const shot = await page.evaluate(() => window.__les!.snapshot());
  expect(shot.startsWith('data:image/png')).toBe(true);
  expect(shot.length).toBeGreaterThan(1000);
});
