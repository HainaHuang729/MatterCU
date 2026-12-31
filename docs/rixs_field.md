# Offline angle feedback and optional optical tracking

No part of this workflow connects to a beamline. It makes no assumptions about which controls, logs or images a remote user can access. All outputs are advisory. Use a fresh directory for each call.

## When you can only send angles and receive results

```bash
mattercu rixs-scan guide examples/rixs_guide.json --out review1
```

Use one JSON log per mount, optical configuration, polarization, detector ROI and angle convention. Supply the station's signed sample angle in degrees without conversion. A scattering-arm angle is a different quantity. Do not mix samples or conditions. Start a new log after adjustments that break comparability. If available, list only operator-approved angles in `plan_deg`, in order, with no duplicates. It is optional. Each call replays the events and returns one suggestion in `step.csv` and `run.json`. Append the actual result and replay.

| Event field | Meaning |
|---|---|
| theta_deg | Required signed sample angle. Equal numeric values group repeat measurements. |
| kind | counts, signal, or spectrum |
| value | Raw nonnegative integer for counts, nonnegative scalar for signal |
| seconds, flux | Optional exposure in seconds and mean incident I0 during the exposure. Flux is only valid with seconds for counts. Do not pass an integrated monitor or normalize twice. |
| spectrum | At least five [coordinate, intensity] pairs in strictly increasing order for spectrum |

Optional root `category` is synthetic or unverified_prediction. Set the root field `matched` to true only for comparable scales and identical settings, including identical exposure when seconds are missing. Counts with explicit times use counts per second, divided by mean flux when available. Relative values and processed spectra require matched=true. Spectrum intensity scales and grids must be comparable. Comparisons clip negative bins to zero, sum intensities and report overlap of normalized positive parts plus signed centroid difference in sample bins. Use a fixed regular grid. A centroid shift does not estimate a physical energy-zero correction.

`measure` starts a plan. `repeat` requests a second or third read at the same angle. `check_scale` asks for comparable input. `reference` asks to revisit the most recent repeatable angle. `review` stops for operator assessment. `record` or `next` acknowledges repeatable signals, with the next target taken only from the supplied list. The thresholds are screening conventions. Require a min/max intensity ratio of 0.70 against the first frame, spectral overlap 0.80 and absolute centroid displacement ≤1.25 bins. Gross photon counts must total at least 100. This nominal Poisson criterion does not measure magnetic peak uncertainty. After three unsuccessful comparable frames or two blank frames, use a previous reference if available. A reference check uses ratio ≥0.75 and at least 50 raw counts. Never infer position, motor directions or stripe identity from this output. Identical spectra at different positions are indistinguishable.

## Photo alone

Install optional dependencies via `pip install '.[vision]'` in a source checkout. Use a single oriented RGB photo with one isolated, unobstructed film against a representative background at the image border.

```bash
mattercu rixs-scan stripe mount.png --out inspect_photo
mattercu rixs-scan stripe mount.png --target green --out inspect_target
```

The first call writes binary outline.png and a colour-class map bands.png. The second adds target.png and the target pixel centroid. The six opponent-hue classes are red, yellow, green, cyan, blue and magenta. Pick the scientific target by its known appearance. There is no manual XY seed. These masks do not measure local composition. This small-field method assumes accessible chromatic regions, modest gradients, distinct hues, several pixels across the stripe, one clear target and a stable camera. Reject glare, mixtures, repeated colours, clips, shadows, frame changes, cropped backgrounds and ambiguous cases. A review may also be required when the numerical checks pass. A mounted photo alone never yields XYZ. A 2D detector image is not an optical sample image.

## Optional calibrated log

`mattercu rixs-scan stripe session.json --out tracked` expects an immutable labeled mount and unchanged camera. All image paths must be relative to this session's directory. Do not reuse images for withheld checks. Each image is oriented using EXIF before use. The top-level fields are as follows.

* `mount_id` and `target` are a nonempty identifier and a named hue. `limits_mm` gives [minXYZ, maxXYZ] in calibrated orthonormal readback coordinates. A box is not a collision-clearance or trajectory check.
* `reference` has the eight-column independently focused A/B readings documented in [positioning](rixs_positioning.md). Lab +X is the beam, +Z the rotation axis. The signed theta zero is the surface normal. The pivot fit discriminates fixed and rotating axes. No phone orientation, magnification, sign, camera angle or focus can be inferred from an unregistered picture.
* `calibration` is a list of records with theta_deg, xyz_mm, withheld (boolean) plus either image (a unique bright neutral fiducial on a dark field) or its measured uv_px (column, row). Require at least eight training poses spanning XYZ on both sides of the reference and at least three check poses. Use actual corresponding measurements. Never fabricate readings. The local affine camera is uv = b + A·d_lab. The signed motor-to-lab mapping uses the calibrated pivot. Reject coplanarity, transverse degeneracy, unsupported fields and residuals above 9 µm. The training span is a bounding box, not proof of calibration throughout that volume. Use independent site-specific validation, especially with lens distortion.
* `views` contains at least three records with theta_deg, xyz_mm and image. Fit material XYZ by stacking A·R(theta) against the measured target centers after subtracting b and actual lab translations. Check projected area, rank and conditioning. The last view is withheld and requires reprojection within 16 µm. It provides the rectified template for future views. A homography from a single surface cannot supply unrestricted depth.
* `returns` is an ordered list with unique increasing integer index and a view record under `view`. Use `anchor_uv_px` from a separate static reticle aligned to the optical origin to detect camera drift. Setting root `require_anchor` to true refuses returns that lack this evidence. Errors above 9 µm are rejected. Without such a reference a displaced camera can produce confidently wrong results.
* With one new frame, `transverse_only` gives an advisory candidate in orthonormal stage coordinates while retaining the unverified depth. The routine compares a segmented center with subpixel mask registration in a rectified material plane. A 10× upsampled correlation grid does not imply accuracy of 0.1 pixel. A second post-settling record `settled` may include the final position and photo for the same angle. Then the item additionally needs `independent_depth` true, `depth_residual_um` and a validated positive total `bound_um` below 25 including registration and drift until exposure. The physical beam intersection must be on the identified band. `witness_consistent` requires both estimated surface distance and depth residual plus the bound within 25 µm. It does not certify the full beam footprint, actual independence, absolute accuracy or stability through exposure. tracking.csv then reports the final observed readback. A missing stationary reference remains a risk.
* A calibrated image replay does not acquire axial probes. Independent metrology is external. The simulation additionally models the phase 8 nine-point axial probe and contrast check. Conditional timing requires all extra sensing and site controls. No image output is an instruction to move equipment.

## Optional edge registration without a camera

Add `"edge_method": "pcc"` to a phase 8 locate log or pass edge_method="pcc" to RIXSLocator. Registration still uses the original cold-start estimator. During recovery each pair of opposite edges is aligned to its template by scikit-image phase_cross_correlation with normalization=None and upsample_factor=10. The physical zero is preserved. Reject shifts larger than seven samples or discrepancies over 10 µm with respect to the change-point estimator. Use batches actually observed at the requested coordinates. Changing the estimator can change later queries. The default remains `change`. No angle-only message can supply these profiles.
