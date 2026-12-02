"""Standalone offline demonstration and optional model-backed runs."""
import argparse
import json
from pathlib import Path
import queue
import sys
import time
import webbrowser


def positive(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive finite number") from None
    import math
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="Frankenbot: hierarchical agents + MuJoCo + live decisions")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("demo", "verify"):
        part = sub.add_parser(command)
        part.add_argument("--scenario", default="plain")
        part.add_argument("--backend", choices=("rule", "rule-push", "llm"), default="rule")
        part.add_argument("--config", help="INI file; credentials are never CLI arguments")
        part.add_argument("--instruction")
        part.add_argument("--targets", help="comma-separated colors to verify independently")
        part.add_argument("--leave", help="comma-separated colors that must stay on the floor")
        part.add_argument("--order", help="comma-separated delivery order, a subset of --targets")
        part.add_argument("--vision", action="store_true")
        part.add_argument("--perception-mode", choices=("oracle", "ideal-local"), default="oracle")
        part.add_argument("--max-seconds", type=positive, default=240, help="simulation-time limit")
        part.add_argument("--log-dir", default="logs")
        part.add_argument("--out", default="artifacts/result.json")
        if command == "demo":
            part.add_argument("--port", type=int, default=8765)
            part.add_argument("--speed", type=positive, default=1, help="simulated seconds per wall second")
            part.add_argument("--no-browser", action="store_true")
            part.add_argument("--exit-on-complete", action="store_true")
    args = parser.parse_args(argv)
    from .experiments.scenarios import SCENARIOS
    if args.scenario not in SCENARIOS:
        parser.error("unknown scenario; choose from " + ", ".join(sorted(SCENARIOS)))
    if args.vision and args.backend != "llm":
        parser.error("--vision requires --backend llm")
    if args.instruction and args.targets is None:
        parser.error("--instruction requires --targets for independent physical evaluation")
    if args.command == "demo" and not 0 <= args.port <= 65526:
        parser.error("--port must be between 0 and 65526")

    from .runtime import SimulationSession
    from .simulation.dashboard import DashboardServer
    server = None
    messages = queue.Queue()
    result = None
    colors = lambda value: None if value is None else tuple(c.strip() for c in value.split(",") if c.strip())
    try:
        with SimulationSession(scenario=args.scenario, backend=args.backend, config=args.config,
                               log_dir=args.log_dir, render=args.command == "demo", vision=args.vision,
                               perception_mode=args.perception_mode, instruction=args.instruction,
                               targets=colors(args.targets), leave=colors(args.leave), order=colors(args.order)) as session:
            if args.command == "demo":
                def on_message(text):
                    if session.complete or session.stop_reason:
                        return False, "this run has ended; restart the demo for another mission"
                    if session.backend != "llm":
                        return False, "natural-language messages require --backend llm"
                    messages.put(text)
                    return True, "queued for the simulation thread"
                server = DashboardServer(session.snapshot, port=args.port, on_message=on_message,
                                         scene_provider=lambda: session.scene_png, presentation_home=True)
                url = server.start()
                print(f"[Frankenbot] {url}\n[Frankenbot] Operator / full plan: {url}planner", flush=True)
                print(f"[Frankenbot] Backend: {args.backend}; perception: {args.perception_mode}; speed: {args.speed:g}x", flush=True)
                if not args.no_browser:
                    webbrowser.open(url)
            wall_start, sim_start = time.monotonic(), float(session.data.time)
            while not session.complete and session.data.time - sim_start < args.max_seconds:
                while not messages.empty():
                    session.brain.say(messages.get_nowait())
                session.step()
                if args.command == "demo":
                    ahead = (session.data.time - sim_start) / args.speed - (time.monotonic() - wall_start)
                    if ahead > 0:
                        time.sleep(min(ahead, .02))
                elif args.backend == "llm" and getattr(session.brain, "_req", None) is not None:
                    time.sleep(float(session.model.opt.timestep))
            # Let released objects settle, checking physics independently.
            session.stop_reason = "complete" if session.complete else "time_limit"
            import mujoco
            for _ in range(500):
                mujoco.mj_step(session.model, session.data)
                session.brain.ctx.monitor.step()
            session.publish()
            result = session.result()
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
            print(f"[Frankenbot] goal_met={result['goal_met']} in_bin={result['n_correct']}/{result['n_balls']}; result={path.resolve()}", flush=True)
            if server is not None and not args.exit_on_complete:
                print("[Frankenbot] Final state retained. Ctrl+C to stop; rerun the command for another mission.", flush=True)
                while True:
                    time.sleep(.5)
    except KeyboardInterrupt:
        return (0 if result["goal_met"] and result["termination"] == "complete" else 1) if result is not None else 130
    except (ValueError, OSError) as error:
        print(f"[Frankenbot] {error}", file=sys.stderr)
        return 1
    finally:
        if server is not None:
            server.stop()
    return 0 if result and result["goal_met"] and result["termination"] == "complete" else 1
