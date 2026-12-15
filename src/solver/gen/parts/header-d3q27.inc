// ============================================================
//  D3Q27  Lattice-Boltzmann  ·  TRT collision  ·  Smagorinsky LES
//  WebGPU compute shader
//
//  Why D3Q27 + TRT?
//  · D3Q27: all 27 velocity directions (including body diagonals) →
//    fully isotropic momentum transport, no staircase artefacts
//  · TRT (two-relaxation-time): separate ω+ for shear (viscosity),
//    ω- for anti-symmetric modes.  Magic parameter Λ=3/16 eliminates
//    checkerboard spurious modes and grid-scale Gibbs instabilities.
//  · Together they give substantially better LES quality than D3Q19-BGK.
// ============================================================

