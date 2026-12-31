# Offline RIXS sample registration

`mattercu rixs-scan locate examples/rixs_location.json --out inspect_mount` calibrates a synthetic fixture and requests the first missing observations. Read `run.json`, `pending.csv` (if requested), `locations.csv` (completed angles) and `review.json`. Use a fresh output directory for each replay. The command has no hardware interface. A pending table describes target samples for an offline replay. It carries no approval for motion, trajectory, collision clearance, beam exposure, interlocks, or unattended operation.

## Scope and prerequisites

The aim is to return to the physical center of an isolated, distinguishable, nearly rectangular film after each signed theta change. An arbitrary buried region, featureless stripe, multiple identical targets, or an unmarked target that moves relative to the fixture can require external metrology. The only starting coordinates come from a calibrated fixture. A new sample does not require estimates of its position, width or thickness.

* Use orthonormal millimetres. Lab X runs along the incident beam, Z along the rotation axis. At zero the film plane is YZ. Preconvert the readbacks, angles, handedness, virtual axes and offsets. Fix all other axes, arm, optical acceptance and thermal state for one log. Use new markers or revalidate calibration after changes. A site engineer must verify the entire reachable path for any actual acquisition. Axis-aligned limits alone cannot certify collision clearance.
* The current preset assumes access to 0, +40, −35 degrees, a ±1.2 mm transverse scan window around reference A, film edges inside ±1.12 mm, 0.095–1.12 mm sides, and absolute offset along the normal at most 0.35 mm. It requires projected widths ≥0.068 mm and absolute incidence ≤60 degrees for returns. These are offline engineering assumptions. No particular facility is certified.
* Measure both fiducials at the incident-beam and analyzer common focus with independent depth information. Supply at least five distinct training angles spanning 55–180 degrees and two separate held-out angles spanning at least 30 degrees within that range, preferably reverse-direction revisits. The markers need ≥0.10 mm transverse separation. The two-marker vector must select one layout. For translations on the rotor it is constant, and for fixed axes it rotates as R(theta). An unresolved angular sign requires separate commissioning.
* For reference A the fit is g(theta) = c + R(s theta) r, with s = −1 for rotating translations and +1 for lab translations. The fitted r has zero Z component. c is an effective circle center in readback space. Its Z is the reference level. A single track cannot separate the absolute mechanical axis, marker eccentricity, source and analyzer offsets. Reference residuals must be ≤6 µm, baseline deviations below about 9 µm. The model never extrapolates an angle.
* The receiver measures two raw count channels with paired dwell times and positive flux ratios. Use an element-sensitive on/off contrast, a registered background and stable fast signal. An independent calibrated depth response is required for the focus probes. This version fits a Gaussian axial standard plus flat background with supplied sigma 0.020–0.055 mm. Direct TEY currents, normalized spectra and arbitrary camera intensities need separate calibrated noise models.

## Log and API

The example gives the full header. `category` accepts `synthetic` or `unverified_prediction`. Give one immutable `mount_id` and a `target_id`. Use `reference` rows [signed_theta_deg, A_X, A_Y, A_Z, B_X, B_Y, B_Z, withheld_0_or_1], `limits_mm` as [minimum_XYZ,maximum_XYZ], `focus_sigma_mm`, and ordered `angles_deg`. Start with an empty `packets` list. Never carry old packets across remounts.

Each call processes records in sequence and stops at the first missing batch. For a completed batch append a JSON object with the following fields and replay the complete file.

| Field | Meaning |
|---|---|
| mount_id, index | Repeat the mount identifier and the requested zero-based angle index. Discovery uses −1. |
| name, theta_deg, seconds | Match batch, signed angle and dwell per energy per point in the request. |
| xyz_mm | N×3 measured readbacks in requested order, within 5 µm per coordinate of the nominal grid. This implementation evaluates the nominal grid. Include residual positioning error in the independent error budget. |
| counts | N×3 nonnegative integer on/off counts plus their I0-on / I0-off ratio in [0.5, 2]. For a focus batch use N×1 independent integer counts. |

The Python interface exports `mattercu.rixs.calibrate_rixs_pivot`, `RIXSLocator` and `replay_location`. A callable passed to the locator accepts a Packet and returns its counts matrix. It must be an offline data source. Call `register()` once, then `recover(theta)` for each return. Catch `mattercu.rixs.positioning.Review` and withhold a position. Input errors are ValueError. The CLI retains review reasons and the input SHA-256.

## Gates

The survey uses multiscale Poisson contrast, then checks both directions with through-scans and fine edges. A second view estimates depth. An unused third view must agree within 14 µm. Measured transverse shifts satisfy y = −p_x sin(theta) − p_y cos(theta) and z = −p_z. This gives target g − p on rotating axes or g − R(theta)p on fixed axes. Reuse the original registration every time. Each return checks the two opposing edges in both directions, projected widths, axial peak and fresh center contrast. Weak batches can request a longer dwell. The target is defined by edges, regardless of a brighter subregion. The location table reports XYZ in the stage frame and corrections in lab coordinates.

A `candidate` lacks independent identity and post-settling confirmation. A completed replay only means its input sequence ended. For optional independent confirmation, `witnesses` maps stringified indices to objects containing matching `mount_id`, `target_id`, numeric `index`, `theta_deg`, `independent` set to true, `residual_um` equal to [u,v,depth] measured against the actual intended mark after settling, and `bound_um`, an externally established positive total error bound including possible motion until exposure. A `corroborated` label requires max(hypot(u,v), abs(depth)) + bound ≤25 µm. The program cannot verify provenance, timing or physical independence. A supplied but contradictory witness or tracking failure yields `review`. A missing witness leaves a candidate. Even a corroborated estimate remains advisory. Stop using the log if markers, optics, sample attachment or other axes change.

All thresholds are design choices for simulation. Validate them against withheld, independently registered real returns and motion times before drawing beamtime or accuracy conclusions. A 25 µm tolerance can be too large for a micron-scale domain.

## Optional independent image at registration

For large intensity gradients or a possible hidden region, verify the outline before requesting return probes. A materially different silhouette and a contrast-defined target are incompatible with this center model. Supply a top-level `outline` object with matching `mount_id`, `target_id`, `independent` true, `origin_yz_mm` for the first pixel center in material coordinates relative to A, `pixel_um` (positive, at most 20), `bound_um` and the binary 2D `mask` of a calibrated independent structural image. Column and row numbers increase along material +Y and +Z at theta zero. The image must cover ±1.12 mm in both directions. The bound must include pixel sampling, segmentation, optical mapping and marking uncertainties. Use the entire image, preserving relative scale and absolute registration. This package does not segment raw photographs.

The estimator never sees the image during discovery. After the third view, the checker requires one interior connected component, at least 94% fill in its bounding box, center discrepancy plus bound ≤25 µm and maximum dimension discrepancy plus twice the bound ≤50 µm. A rejected outline ends the replay before any return batch. Do not include data past that point. A successful check addresses initial registration only. It cannot establish stability after rotation. A missing optional outline leaves contrast-only registration, vulnerable to a dark portion of the target.
