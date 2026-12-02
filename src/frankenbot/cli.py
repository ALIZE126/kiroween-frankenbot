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
        part.add_argument("--scenario", default="fragile_recovery" if command == "demo" else "plain")
        part.add_argument("--backend", choices=("rule", "rule-push", "llm"), default=None)
        part.add_argument("--config", help="INI file; credentials are never CLI arguments")
        part.add_argument("--instruction")
        part.add_argument("--targets", help="comma-separated colors to verify independently")
        part.add_argument("--leave", help="comma-separated colors that must stay on the floor")
        part.add_argument("--order", help="comma-separated delivery order, a subset of --targets")
        part.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None)
        part.add_argument("--service", help="named profile in services.ini")
        part.add_argument("--perception-mode", choices=("oracle", "ideal-local"), default=None)
        part.add_argument("--max-seconds", type=positive, default=240, help="simulation-time limit")
        part.add_argument("--log-dir", default="logs")
        part.add_argument("--out", default="artifacts/result.json")
        if command == "demo":
            part.add_argument("--port", type=int, default=8765)
            part.add_argument("--speed", type=positive, default=1, help="simulated seconds per wall second")
            part.add_argument("--no-browser", action="store_true")
            part.add_argument("--exit-on-complete", action="store_true")
    args = parser.parse_args(argv)
    args.backend = args.backend or ("llm" if args.command == "demo" else "rule")
    args.vision = args.vision if args.vision is not None else args.backend == "llm"
    if args.command == "demo" and args.backend == "llm" and args.config is None:
        from .agent.config import SERVICES_CONFIG_PATH
        if not SERVICES_CONFIG_PATH.is_file():
            parser.error("copy config/services.example.ini to config/services.ini and configure a VLM service, or pass --config")
        args.config = str(SERVICES_CONFIG_PATH)
    from .experiments.scenarios import SCENARIOS
    if args.scenario not in SCENARIOS:
        parser.error("unknown scenario; choose from " + ", ".join(sorted(SCENARIOS)))
    args.perception_mode = args.perception_mode or SCENARIOS[args.scenario].perception_mode
    if args.vision and args.backend != "llm":
        parser.error("--vision requires --backend llm")
    if args.instruction and args.targets is None:
        parser.error("--instruction requires --targets for independent physical evaluation")
    if args.command == "demo" and not 0 <= args.port <= 65526:
        parser.error("--port must be between 0 and 65526")

    from .runtime import SimulationSession
    from .simulation.dashboard import DashboardServer
    from .mission_control import MissionControl
    colors = lambda value: None if value is None else tuple(c.strip() for c in value.split(",") if c.strip())
    settings = dict(scenario=args.scenario, backend=args.backend, config=args.config, service=args.service,
                    log_dir=args.log_dir, render=args.command == "demo", vision=args.vision,
                    perception_mode=args.perception_mode, instruction=args.instruction,
                    targets=colors(args.targets), leave=colors(args.leave), order=colors(args.order),
                    playback_speed=args.speed if args.command == "demo" else 1.0)
    server, result = None, None
    try:
        if args.command == "verify":
            with SimulationSession(**settings) as session:
                initial = float(session.data.time)
                while not session.complete and session.data.time - initial < args.max_seconds:
                    session.step()
                    if args.backend == "llm" and getattr(session.brain, "_req", None) is not None:
                        time.sleep(float(session.model.opt.timestep))
                result = finish(session, args)
        else:
            with MissionControl(**settings) as control:
                messages = queue.Queue(maxsize=10)
                def on_message(text):
                    s = control.session
                    if not s.started or s.complete or s.stop_reason:
                        return False, "start a mission before sending a message"
                    if s.backend != "llm":
                        return False, "natural-language messages require the VLM backend"
                    try:
                        messages.put_nowait(text)
                    except queue.Full:
                        return False, "please wait for the previous message"
                    return True, "queued"
                server = DashboardServer(control.snapshot, port=args.port, on_message=on_message,
                                         scene_provider=lambda: control.session.scene_png,
                                         presentation_home=True, on_control=control.submit)
                url = server.start()
                print(f"[Frankenbot] {url} — ready; click Start mission", flush=True)
                if not args.no_browser:
                    webbrowser.open(url)
                generation, wall_start, sim_start, was_paused = -1, None, None, False
                while True:
                    control.tick()
                    session = control.session
                    if generation != control.generation:
                        generation = control.generation
                        wall_start, sim_start, result = None, None, None
                        while not messages.empty():
                            messages.get_nowait()
                    while not messages.empty():
                        session.brain.say(messages.get_nowait())
                    if session.started and wall_start is None:
                        wall_start, sim_start = time.monotonic(), float(session.data.time)
                    if was_paused and not session.paused and wall_start is not None:
                        wall_start = time.monotonic() - (session.data.time - sim_start) / args.speed
                    was_paused = session.paused
                    if session.started and result is None and (session.complete or session.data.time - sim_start >= args.max_seconds):
                        result = finish(session, args)
                        if args.exit_on_complete:
                            break
                    if not session.started or session.paused or result is not None:
                        time.sleep(.02)
                    else:
                        ahead = (session.data.time - sim_start) / args.speed - (time.monotonic() - wall_start)
                        if ahead > 0:
                            time.sleep(min(ahead, .02))
    except KeyboardInterrupt:
        return 130 if result is None else (0 if succeeded(result) else 1)
    except (ValueError, OSError) as error:
        print(f"[Frankenbot] {error}", file=sys.stderr)
        return 1
    finally:
        if server is not None:
            server.stop()
    return 0 if result and succeeded(result) else 1


def succeeded(result):
    return result["goal_met"] and result["termination"] == "complete"


def finish(session, args):
    import mujoco
    session.stop_reason = "complete" if session.complete else "time_limit"
    for _ in range(500):
        mujoco.mj_step(session.model, session.data)
        session.brain.ctx.monitor.step()
    session.publish()
    result = session.result()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"[Frankenbot] goal_met={result['goal_met']} in_bin={result['n_correct']}/{result['n_balls']}; result={path.resolve()}", flush=True)
    return result
