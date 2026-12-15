// Iso-surface overlay: simple perspective projection of extracted mesh
// triangles using the same Camera uniform layout as scene3D.wgsl.

struct Camera {
  eye_fov:  vec4<f32>,
  rgt_asp:  vec4<f32>,
  up_time:  vec4<f32>,
  fwd_wdir: vec4<f32>,
  grid_spd: vec4<f32>,
  turb_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Camera;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) color: vec3<f32>,
};

@vertex fn vs_main(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
) -> VOut {
  let eye = cam.eye_fov.xyz;
  let tanFov = cam.eye_fov.w;
  let right = cam.rgt_asp.xyz;
  let aspect = cam.rgt_asp.w;
  let up = cam.up_time.xyz;
  let fwd = cam.fwd_wdir.xyz;
  let rel = position - eye;
  let cz = max(dot(rel, fwd), 0.001);
  let cx = dot(rel, right) / (cz * tanFov * aspect);
  let cy = dot(rel, up) / (cz * tanFov);
  var out: VOut;
  out.pos = vec4<f32>(cx, cy, 0.5, 1.0);
  out.normal = normal;
  out.color = color;
  return out;
}

@fragment fn fs_main(in: VOut) -> @location(0) vec4<f32> {
  let sunDir = normalize(vec3<f32>(-0.6, 0.3, 1.0));
  let n = normalize(in.normal);
  let diff = max(dot(n, sunDir), 0.0);
  let col = in.color * (0.55 + 0.45 * diff);
  return vec4<f32>(col, 0.82);
}
