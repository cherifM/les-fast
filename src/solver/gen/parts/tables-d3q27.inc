const Q: u32 = 27u;

// ── D3Q27 velocity tables ─────────────────────────────────────
// Order: rest(1), faces(6), edges(12), corners(8)
const SLT_cxi = array<i32,27>(
     0,  1,-1, 0, 0, 0, 0,   // rest + 6 faces
     1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0,  // 12 edges
     1,-1, 1,-1, 1,-1, 1,-1  // 8 corners
  );
fn cxi(q: u32) -> i32 { return SLT_cxi[q]; }
const SLT_cyi = array<i32,27>(
     0, 0, 0, 1,-1, 0, 0,
     1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1,
     1, 1,-1,-1, 1, 1,-1,-1
  );
fn cyi(q: u32) -> i32 { return SLT_cyi[q]; }
const SLT_czi = array<i32,27>(
     0, 0, 0, 0, 0, 1,-1,
     0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1,
     1, 1, 1, 1,-1,-1,-1,-1
  );
fn czi(q: u32) -> i32 { return SLT_czi[q]; }
fn weight(q: u32) -> f32 {
  if (q == 0u) { return 8.0/27.0; }   // rest
  if (q <= 6u)  { return 2.0/27.0; }  // faces
  if (q <= 18u) { return 1.0/54.0; }  // edges
  return 1.0/216.0;                    // corners
}

// Opposite direction: (-cx,-cy,-cz)
const SLT_oppositeDir = array<u32,27>(
    0u, 2u, 1u, 4u, 3u, 6u, 5u,
   10u, 9u, 8u, 7u,14u,13u,12u,11u,18u,17u,16u,15u,
   26u,25u,24u,23u,22u,21u,20u,19u
  );
fn oppositeDir(q: u32) -> u32 { return SLT_oppositeDir[q]; }

// z-specular reflection: flip cz, keep cx,cy
const SLT_zMirror = array<u32,27>(
    0u, 1u, 2u, 3u, 4u, 6u, 5u,   // rest + faces: (5↔6)
    7u, 8u, 9u,10u,13u,14u,11u,12u,17u,18u,15u,16u, // edges: (11↔13),(12↔14),(15↔17),(16↔18)
   23u,24u,25u,26u,19u,20u,21u,22u  // corners: (19↔23),(20↔24),(21↔25),(22↔26)
  );
fn zMirror(q: u32) -> u32 { return SLT_zMirror[q]; }

