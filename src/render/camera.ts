// ── OrbitCamera ───────────────────────────────────────────────
// Z-up world, spherical coords around a look-at target.
export class OrbitCamera {
  eye:     [number, number, number] = [0, 0, 0];
  right:   [number, number, number] = [1, 0, 0];
  up:      [number, number, number] = [0, 0, 1];
  forward: [number, number, number] = [0, 1, 0];
  fovY = Math.PI / 4;   // 45° vertical FOV

  constructor(
    public target:    [number, number, number] = [64, 48, 20],
    public azimuth:   number = Math.PI * 1.1,  // from +Y axis (compass-like)
    public elevation: number = 0.4,             // radians above horizontal
    public radius:    number = 250,
  ) { this._recompute(); }

  _recompute() {
    const ce = Math.cos(this.elevation), se = Math.sin(this.elevation);
    const sa = Math.sin(this.azimuth),   ca = Math.cos(this.azimuth);

    const ex = this.target[0] + this.radius * ce * sa;
    const ey = this.target[1] + this.radius * ce * ca;
    const ez = this.target[2] + this.radius * se;
    this.eye = [ex, ey, ez];

    // forward = normalize(target - eye)
    const dx = this.target[0] - ex, dy = this.target[1] - ey, dz = this.target[2] - ez;
    const fl = Math.hypot(dx, dy, dz) || 1;
    this.forward = [dx/fl, dy/fl, dz/fl];

    // right = normalize(cross(forward, worldUp)),  worldUp = (0,0,1)
    // cross(fwd, (0,0,1)) = (fwd.y, -fwd.x, 0)
    const rl = Math.hypot(this.forward[1], this.forward[0]) || 1;
    this.right = [this.forward[1]/rl, -this.forward[0]/rl, 0];

    // up = cross(right, forward)
    this.up = [
      this.right[1]*this.forward[2] - this.right[2]*this.forward[1],
      this.right[2]*this.forward[0] - this.right[0]*this.forward[2],
      this.right[0]*this.forward[1] - this.right[1]*this.forward[0],
    ];
  }

  handleMouseDelta(dx: number, dy: number, speed = 0.004) {
    this.azimuth  += dx * speed;
    this.elevation = Math.max(-Math.PI/2 + 0.05,
                      Math.min( Math.PI/2 - 0.05, this.elevation - dy * speed));
    this._recompute();
  }

  handleWheel(delta: number) {
    this.radius = Math.max(30, Math.min(1500, this.radius * (1 + delta * 0.001)));
    this._recompute();
  }

  resetTo(target: [number,number,number], az: number, el: number, r: number) {
    this.target = [...target] as [number,number,number];
    this.azimuth = az; this.elevation = el; this.radius = r;
    this._recompute();
  }

  private _cachedBuf: ArrayBuffer | null = null;
  private _cachedView: Float32Array | null = null;

  /**
   * Fills a 96-byte ArrayBuffer matching the WGSL Camera struct.
   * All fields are pure f32 — no u32 to avoid alignment traps.
   *
   *   struct Camera {
   *     eye_fov:  vec4<f32>;  // bytes  0-15  eye.xyz, tan(fovY/2)
   *     rgt_asp:  vec4<f32>;  // bytes 16-31  right.xyz, aspect
   *     up_time:  vec4<f32>;  // bytes 32-47  up.xyz, simTime
   *     fwd_wdir: vec4<f32>;  // bytes 48-63  forward.xyz, windDirRad
   *     grid_spd: vec4<f32>;  // bytes 64-79  nx,ny,nz, windSpeed(lattice)
   *     turb_pad: vec4<f32>;  // bytes 80-95  turbCount, 0, 0, 0
   *   }
   */
  writeBuffer(
    buf:              ArrayBuffer,
    aspect:           number,
    time:             number,
    windDirDeg:       number,
    windSpeedLattice: number,
    nx: number, ny: number, nz: number,
    turbCount: number,
    vizMode:   number = 0,   // 0=deficit, 1=vorticity, 2=Q-criterion
  ) {
    if (this._cachedBuf !== buf || !this._cachedView) {
      this._cachedBuf = buf;
      this._cachedView = new Float32Array(buf);
    }
    const f = this._cachedView;
    const fovTan = Math.tan(this.fovY / 2);
    f[ 0] = this.eye[0];     f[ 1] = this.eye[1];     f[ 2] = this.eye[2];     f[ 3] = fovTan;
    f[ 4] = this.right[0];   f[ 5] = this.right[1];   f[ 6] = this.right[2];   f[ 7] = aspect;
    f[ 8] = this.up[0];      f[ 9] = this.up[1];      f[10] = this.up[2];      f[11] = time;
    f[12] = this.forward[0]; f[13] = this.forward[1]; f[14] = this.forward[2]; f[15] = windDirDeg * Math.PI / 180;
    f[16] = nx;              f[17] = ny;              f[18] = nz;              f[19] = windSpeedLattice;
    f[20] = turbCount;       f[21] = vizMode;          f[22] = 0;               f[23] = 0;
  }
}
