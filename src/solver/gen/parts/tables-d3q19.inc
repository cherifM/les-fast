const Q: u32 = 19u;

const SLT_cxi = array<i32,19>(0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0);
fn cxi(q: u32) -> i32 { return SLT_cxi[q]; }
const SLT_cyi = array<i32,19>(0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1);
fn cyi(q: u32) -> i32 { return SLT_cyi[q]; }
const SLT_czi = array<i32,19>(0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1);
fn czi(q: u32) -> i32 { return SLT_czi[q]; }
fn weight(q: u32) -> f32 {
  if (q == 0u) { return 1.0/3.0; }
  if (q <= 6u) { return 1.0/18.0; }
  return 1.0/36.0;
}
const SLT_oppositeDir = array<u32,19>(0u,2u,1u,4u,3u,6u,5u,8u,7u,10u,9u,12u,11u,14u,13u,16u,15u,18u,17u);
fn oppositeDir(q: u32) -> u32 { return SLT_oppositeDir[q]; }
// z-specular: flip cz, keep cx,cy  (verified against D3Q19 velocity table)
const SLT_zMirror = array<u32,19>(0u,1u,2u,3u,4u,6u,5u,7u,8u,9u,10u,13u,14u,11u,12u,17u,18u,15u,16u);
fn zMirror(q: u32) -> u32 { return SLT_zMirror[q]; }

