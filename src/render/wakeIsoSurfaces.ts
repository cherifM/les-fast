// ============================================================
//  Wake iso-surface renderers – production stubs
//
//  These renderers operate on the LBM macro buffer (rho, ux, uy, uz)
//  and extract flow features as renderable geometry or volumes.
// ============================================================

export class WakeIsoSurfaceRenderer {
  /**
   * Q-criterion iso-surface.
   *
   * Production pipeline:
   *   1. Dispatch a compute pass that reads the macro buffer and
   *      finite-differences the velocity gradients at every cell to
   *      compute Q = 0.5·(‖Ω‖² − ‖S‖²).
   *   2. Write a scalar Q-field to a 3-D texture.
   *   3. Threshold the texture with a marching-cubes compute shader
   *      (or GPU-side interval arithm. ray-casting) and emit a triangle
   *      mesh into a vertex buffer.
   *   4. Render the mesh with a lit material pass.
   */
  renderQCriterion(
    _commandEncoder: GPUCommandEncoder,
    _macroBuffer:    GPUBuffer,
  ) {
    // TODO
  }

  /**
   * Velocity-deficit volume.
   *
   * Production pipeline:
   *   1. Compute ΔU/U∞ = 1 − |u(x,y,z)| / U_inflow(z) in a compute pass.
   *   2. Write the scalar to a 3-D texture.
   *   3. Ray-march the volume in a fragment pass with a semi-transparent
   *      transfer function (e.g. ΔU > 5 % → faint blue smoke).
   */
  renderVelocityDeficit(
    _commandEncoder: GPUCommandEncoder,
    _macroBuffer:    GPUBuffer,
  ) {
    // TODO
  }

  /**
   * Vorticity magnitude iso-surface.
   *
   * Production pipeline:
   *   1. Compute ω = ∇ × u via a compute shader.
   *   2. Visualise |ω| = threshold as a iso-surface (marching cubes)
   *      coloured by helicity (u · ω / |u||ω|).
   */
  renderVorticity(
    _commandEncoder: GPUCommandEncoder,
    _macroBuffer:    GPUBuffer,
  ) {
    // TODO
  }
}
