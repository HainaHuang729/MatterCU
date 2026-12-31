"""Unified ``mattercu rixs-scan`` CLI registration and dispatch."""

from __future__ import annotations

import numpy as np

__all__ = ["add_scan_parser", "run_scan"]


def add_scan_parser(sub):
    """Register the ``rixs-scan`` subcommand tree on the root MatterCU CLI."""
    parser = sub.add_parser(
        "rixs-scan",
        help="Plan accessible momenta or inspect calibrated magnetic spectra offline.",
    )
    from .alignment import add_field_parsers, add_locate_parser, add_screen_parser
    from .audit import add_audit_parser, add_fast_plan_parser
    from .lines import add_campaign_parser, add_next_parser, add_unpaired_parsers
    from .triage import add_live_parsers
    from .workflow import add_workflow_parsers

    actions = parser.add_subparsers(dest="action", required=True)
    add_screen_parser(actions)
    add_next_parser(actions)
    add_audit_parser(actions)
    add_campaign_parser(actions)
    add_fast_plan_parser(actions)
    add_live_parsers(actions)
    add_locate_parser(actions)
    add_field_parsers(actions)
    add_unpaired_parsers(actions)
    add_workflow_parsers(actions)
    return parser


def run_scan(args):
    """Dispatch a parsed ``rixs-scan`` action to its corresponding handler."""
    try:
        if args.action == "screen":
            from .alignment import run_screen

            return run_screen(args)
        if args.action in ("guide", "stripe"):
            from .alignment import run_guide, run_stripe

            return run_guide(args) if args.action == "guide" else run_stripe(args)
        if args.action == "locate":
            from .alignment import run_locate

            return run_locate(args)
        if args.action == "audit":
            from .audit import run_audit

            return run_audit(args)
        if args.action == "fast-plan":
            from .audit import run_fast_plan

            return run_fast_plan(args)
        if args.action in ("xas-qc", "emap", "live"):
            from .triage import run_emap, run_live, run_xas_qc

            if args.action == "xas-qc":
                return run_xas_qc(args)
            if args.action == "emap":
                return run_emap(args)
            return run_live(args)
        if args.action == "campaign":
            from .lines import run_campaign

            return run_campaign(args)
        if args.action in ("invert", "drift"):
            from .lines import run_drift, run_invert

            return run_invert(args) if args.action == "invert" else run_drift(args)
        if args.action == "next":
            from .lines import run_next

            return run_next(args)
        from .workflow import _fit, _plan

        return _fit(args) if args.action == "fit" else _plan(args)
    except (OSError, ValueError, RuntimeError, TypeError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"rixs-scan {args.action}: {exc}") from exc
