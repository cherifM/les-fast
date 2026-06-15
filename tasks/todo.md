# Fix: screen flickering on Windows

## Root cause
All GPU work for a frame (sim steps, metrics, particles, screen render) is recorded
into one command encoder and submitted once. `SolverMetrics.dispatch()` records a
`copyBufferToBuffer` into a SINGLE staging buffer while `read()` may still have that
buffer mapped via `mapAsync`. Copying into a mapped buffer makes the whole command
buffer invalid → the submit (including the render pass) is dropped → the frame is
never presented → flicker. Worse on Windows because readback latency is higher.

## Plan (minimal change)
- [ ] Double-buffer the metrics staging buffer in `SolverMetrics.ts`:
      - two staging buffers + per-buffer `inFlight` flags + `latestSlot`
      - `dispatch()` copies into the slot that is NOT currently being read (skips if busy)
      - `read()` maps `latestSlot` only when it is free
- [ ] (Safety) Reconfigure the WebGPU context after a canvas resize so the swapchain
      can't present a stale/mismatched texture on Windows.
- [ ] `npx tsc --noEmit` + `npx vite build` to verify.
- [ ] Ask user to retest on Windows (WebGPU can't be verified headless).

## Review
- `SolverMetrics.ts`: replaced the single `staging` buffer with two staging buffers
  (`staging[]`), per-buffer `inFlight[]` flags, and `latestSlot`. `dispatch()` now
  copies into the slot not being read (skips if both busy); `read()` maps `latestSlot`
  only when free. This guarantees a metrics copy is never recorded into a mapped
  buffer, so the per-frame command buffer stays valid and the render is always
  presented — eliminating the dropped-frame flicker.
- `OffshoreWindFarmLab.tsx`: the resize ResizeObserver now reconfigures the WebGPU
  context after changing the canvas backing store, so the swapchain can't present a
  stale texture on resize (secondary flicker source on Windows/D3D12).
- Verified: `npx tsc --noEmit` clean; `npx vite build` succeeds.
- Not testable headless — needs a retest on the Windows machine.

