// ============================================================
//  Turbine renderer – 2-D canvas overlay
//
//  Draws rotor discs and towers on a transparent <canvas>
//  positioned over the WebGPU canvas.  Using Canvas2D avoids
//  the need for vertex buffers and a full WebGPU render pipeline
//  for simple annotation geometry.
// ============================================================

export type TurbineOverlay = {
  x:        number;   // lattice index
  y:        number;
  radius:   number;   // lattice cells
  yawDeg:   number;
};

export class TurbineRenderer {
  private canvas: HTMLCanvasElement | null = null;
  private ctx:    CanvasRenderingContext2D | null = null;

  attach(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx    = canvas.getContext('2d');
  }

  drawTurbines(
    turbines: TurbineOverlay[],
    nx: number,
    ny: number,
    time: number,
  ) {
    if (!this.canvas || !this.ctx) return;
    const { width, height } = this.canvas;
    const ctx = this.ctx;

    ctx.clearRect(0, 0, width, height);

    for (const t of turbines) {
      const px = (t.x / nx) * width;
      const py = height - (t.y / ny) * height;   // flip Y
      const r  = (t.radius / nx) * width;

      // Rotor disc (ellipse for slight 3-D feel)
      ctx.beginPath();
      ctx.ellipse(px, py, r, r * 0.25, 0, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(250, 200, 60, 0.85)';
      ctx.lineWidth   = 2;
      ctx.stroke();

      // Blades (3-blade rotor, rotating with time)
      const rpm  = 12;                              // approx. for animation
      const angV = (rpm * 2 * Math.PI) / 60;
      const baseAngle = (time * angV * 0.016) % (Math.PI * 2);

      for (let b = 0; b < 3; b++) {
        const angle = baseAngle + (b * 2 * Math.PI) / 3;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(px + Math.cos(angle) * r, py + Math.sin(angle) * r * 0.25);
        ctx.strokeStyle = 'rgba(250, 200, 60, 0.5)';
        ctx.lineWidth   = 1.5;
        ctx.stroke();
      }

      // Tower
      ctx.beginPath();
      ctx.moveTo(px, py + r * 0.15);
      ctx.lineTo(px, py + r * 1.6);
      ctx.strokeStyle = 'rgba(200, 220, 255, 0.55)';
      ctx.lineWidth   = 2;
      ctx.stroke();

      // Hub dot
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255, 220, 80, 0.9)';
      ctx.fill();
    }
  }

  // WebGPU-native stub – see comment above for context.
  // Production: vertex buffer with tower/nacelle/blade mesh + GPU instancing.
  drawTurbinesGPU(
    _commandEncoder: GPUCommandEncoder,
    _turbines: TurbineOverlay[],
    _time: number,
  ) {
    // TODO: WebGPU instanced mesh renderer for nacelle + rotor + blade paths.
  }
}
