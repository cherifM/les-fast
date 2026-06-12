# TODO — Planned Enhancements

## 2. Weibull Distribution Fit to ERA5 Data

**Goal**: Replace the fixed Rayleigh assumption (k=2) in `AepPanel.tsx` with a proper Weibull fit computed from the uploaded ERA5 records.

**What to implement**:
- **MLE / Least-squares Weibull fit** to the ERA5 speed histogram:
  - Estimate shape parameter `k` (Weibull k) and scale parameter `c` using the Method of Moments or Maximum Likelihood Estimation
  - `k` controls the distribution shape (Rayleigh = k=2; offshore typically k=2.0–2.4; onshore k=1.6–2.0)
  - `c` is the Weibull scale (related to mean by `Vmean = c × Γ(1+1/k)`)
- **UI changes** in `AepPanel.tsx`:
  - Add "Weibull fit" as a third distribution option (alongside Rayleigh and ERA5 histogram)
  - Display fitted k and c parameters
  - Show fitted Weibull curve overlaid on the ERA5 histogram
- **AEP formula update**:
  - Replace `rayleighPDF(v, vmean)` with `weibullPDF(v, k, c)`
  - `PDF(v) = (k/c) × (v/c)^(k−1) × exp(−(v/c)^k)`

**Files to modify**: `src/components/AepPanel.tsx`, `src/components/Era5Importer.tsx`

**References**:
- IEC 61400-1 §11.9 (wind resource assessment)
- Carta et al. (2009) _Review of wind speed distributions and their application in wind energy analysis_

---

## 3. Uncertainty Quantification — Monte Carlo Wind Variability

**Goal**: Propagate wind speed uncertainty through the AEP calculation using Monte Carlo sampling, to produce confidence intervals (P10/P50/P90) rather than a single AEP estimate.

**What to implement**:
- **Uncertainty sources**:
  - Interannual variability: σ_IAV ≈ 6% of mean wind speed (typical offshore)
  - Measurement uncertainty: σ_meas ≈ 2–3% (anemometer calibration)
  - Wake model uncertainty: σ_wake ≈ 5–10% of farm power
- **Monte Carlo engine** (pure TypeScript, runs in a Web Worker to avoid blocking UI):
  - Draw N=1000 samples of `Vmean ~ N(μ, σ_IAV²)` and Weibull k ± uncertainty
  - Compute AEP for each sample using the power curve
  - Report P10, P50, P90 percentiles
- **UI**: 
  - Add "Run MC (N=1000)" button in `AepPanel.tsx`
  - Show P10/P50/P90 bars below the AEP summary
  - Mini histogram of the AEP distribution
- **Performance**: Target <500 ms for N=1000 samples (pure JS is fast enough for this)

**Files to create**: `src/utils/monteCarloAep.ts` (or Web Worker file)  
**Files to modify**: `src/components/AepPanel.tsx`

**References**:
- DNV-ST-0437 §9 (wind resource uncertainty)
- Clifton et al. (2016) _IEA Wind TCP Task 32: Workshop on Wind Lidar Uncertainty_

---

## 4. Turbine Layout Export / Import as JSON

**Goal**: Allow users to save their custom turbine layouts to a JSON file and reload them in a future session, or share layouts between users.

**What to implement**:

### 4a. Export
- **"Export layout" button** in `TurbineLayoutEditor.tsx`
- Serialises the turbine array to JSON:
  ```json
  {
    "version": 1,
    "domain": { "nx": 128, "ny": 96, "nz": 48 },
    "turbines": [
      { "x": 35, "y": 20, "z": 0, "radius": 6, "hubHeight": 24, "ct": 0.78, "yawDeg": 0 },
      ...
    ]
  }
  ```
- Triggers `URL.createObjectURL(new Blob([json], {type:'application/json'}))` download

### 4b. Import
- **"Import layout" button** (file input) in `TurbineLayoutEditor.tsx`
- Parses JSON, validates fields (nx/ny bounds check, radius > 0, etc.)
- If domain doesn't match current preset, show warning: "Layout was designed for NX×NY×NZ — scaling to current domain?"
- **Scaling**: if the user confirms, rescale `x`, `y` proportionally: `x_new = x_old × (nx_new / nx_old)`
- Loads turbines into editor canvas without triggering restart yet (user clicks Apply)

### 4c. Layout presets (optional)
- Bundle 2–3 example layouts in the source as JSON:
  - `"grid_5x2"` — 5 columns × 2 rows, 7D spacing
  - `"staggered_3x3"` — classic offshore stagger
  - `"cluster_3"` — 3 tight clusters of 3
- Accessible from a "Load preset" dropdown in the editor

**Files to modify**: `src/components/TurbineLayoutEditor.tsx`  
**Files to create** (optional): `src/data/layoutPresets.ts`
