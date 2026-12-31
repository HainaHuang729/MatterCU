# RIXS screenshot assistant

This offline assistant gives one next step at a time. It never communicates with a beamline. Use one session per sample, orientation, polarization, ROI and acquisition mode. Do not use a displayed peak maximum as a fitted magnetic excitation.

## Run on macOS

Install the vision extra of this MatterCU build. Native screenshot recognition requires macOS Vision and the Swift command-line tools. Models run locally. The first image compiles a small Swift helper. Other platforms can replay saved OCR lines via --ocr.

```sh
mattercu rixs-scan screen --serve --open-browser
mattercu rixs-scan screen shot.png --theta 12 --out first
mattercu rixs-scan screen shot2.png --theta 12 --state first/session.json --out second
```

In the local page, enter the signed sample theta, paste or drop an English PNG or JPEG and check the preview before recording. Leave exposure and plan control disabled if unavailable. Verify the chosen angle is allowed at the station. Save the session JSON before leaving. The CLI outputs a raw preview record, a decision, a session of eligible events and an optional display-only trace. Check the preview before using that session in another invocation. The --ocr JSON is a list of recognized lines with text, score and normalized top-left [left,top,right,bottom] box. A wrapper with tokens and sha verifies the source file digest.

## Required evidence

An explicit th or theta readout must match the supplied sample angle within 0.05 degrees. tth and offsets are separate. Finished independent readings require an increasing frame or file number, an explicit complete status, an independent-frame label and either a trace or a raw count. For example use fields Frame, th, tth, Status, Exposure in seconds, ROI counts, Mean I0, Window ID, and Independent frame. Do not relabel unknown or cumulative quantities to satisfy this requirement. A live I0 meter is not the frame mean. A multi-panel Blue Magpie image is treated as a display, with the lower-right panel used only when its ticks and coloured curve are readable.

For shape review use a single continuous, high-contrast colour curve on linear axes with three or more OCR-readable ticks on each axis. Output is limited to the common readable interval and excludes calibration, magnetic decomposition and spatial inference. No plotted brightness is counted as photons. A 20 micrometre same-angle motor readback change is a review flag, not a measured beam displacement.

## Scheduling

An optional plan lists only already approved angles. By default it stays in order. Reordering preserves all points. No list means the assistant never invents a new angle. Repeats compare the same geometry, optional corrected flux, and coarsened display shapes. Strong contrast may trigger a return to a stable angle and then to the target. If both remain stable, a difference in amplitude alone cannot identify its cause. Only acknowledge site_checked after independent on-site verification. Use a fresh session if conditions change.

A raw-count budget requires a separately calibrated goal, known frame-mean I0 and an identified ROI. The example 26,000-count goal, 90 s first frame, 360 s routine cap and optional 30 s increments are simulation settings. A diagnostic reference or return is additional exposure. A capped point may miss the count goal. Check the goal_met field and raw spectra. Limit decisions and dose always remain with the operator. Neither spatially_verified nor precision_verified can become true here. Conditions invisible on a screenshot, transient loss during integration and OCR errors can all invalidate a suggestion.
