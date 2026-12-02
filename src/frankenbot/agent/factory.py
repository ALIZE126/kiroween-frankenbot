"""Build the autonomy "brain" selected on the command line / config file."""

from __future__ import annotations
import secrets
import time

from frankenbot.agent.config import resolve
from frankenbot.agent.hierarchical_agent import HierarchicalAgent
from frankenbot.agent.orchestrator import LLMConfig, LLMOrchestrator, RuleBasedOrchestrator
from frankenbot.agent.vision import FrameGrabber

BRAINS = ("agent", "planner")
ORCHESTRATORS = ("rule", "llm", "rule-push")


def make_brain_factory(brain=None, orchestrator=None, instruction=None,
                       llm_url=None, llm_model=None, llm_api_key=None,
                       llm_timeout=None, prefetch=None, vision=None,
                       file_values=None, scenario=None, wait_for_instruction=False,
                       decision_log_dir=None, interactive=False, scripted_operator=True, planner_vision=None,
                       perception_mode=None):
    """
    Return a callable (model, data, tracker, base, arm) -> brain.

    Arguments left as None fall back to environment variables, then to
    file_values (from frankenbot.agent.config.load_config_file), then to defaults.

    brain="fsm" keeps the legacy hard-coded RobotStateMachine.
    brain="agent" builds the hierarchical agent with the chosen L1 backend.
    """
    s = resolve(
        cli={"brain": brain, "orchestrator": orchestrator,
             "instruction": instruction, "llm_url": llm_url,
             "llm_model": llm_model, "llm_api_key": llm_api_key,
             "llm_timeout": llm_timeout, "prefetch": prefetch, "vision": vision,
             "decision_log_dir": decision_log_dir, "planner_vision": planner_vision,
             "perception_mode": perception_mode},
        file_values=file_values,
    )
    src = s["_sources"]
    if s["brain"] not in BRAINS:
        raise ValueError(f"brain must be one of {BRAINS}, got {s['brain']!r} "
                         f"(from {src['brain']})")
    from frankenbot.agent.local_perception import MODES as PERCEPTION_MODES
    if s["perception_mode"] not in PERCEPTION_MODES:
        raise ValueError(f"perception_mode must be one of {PERCEPTION_MODES}, got {s['perception_mode']!r} "
                         f"(from {src['perception_mode']})")
    if s["perception_mode"] != "oracle" and s["brain"] != "planner":
        raise ValueError("perception_mode ideal-local is implemented for --brain planner only")
    if s["orchestrator"] not in ORCHESTRATORS:
        raise ValueError(f"orchestrator must be one of {ORCHESTRATORS}, got "
                         f"{s['orchestrator']!r} (from {src['orchestrator']})")

    if s["orchestrator"] == "rule-push" and s["brain"] != "planner":
        raise ValueError("orchestrator 'rule-push' is the hand-written baseline of --brain planner only")

    def _wrap(build):
        """Attach the scenario's scripted disturbances/operator replies to any brain."""
        if scenario is None:
            return build
        from frankenbot.experiments.scenarios import ScenarioBrain
        def _wrapped(model, data, tracker, base, arm):
            if scenario.setup is not None:
                scenario.setup(model, data)
            return ScenarioBrain(build(model, data, tracker, base, arm), model, data, tracker, base, arm, scenario,
                                 scripted_operator)
        return _wrapped
    if s["brain"] == "planner":
        return _make_planner_factory(s, src, instruction, scenario, wait_for_instruction, _wrap, interactive)

    config = None
    if s["orchestrator"] == "llm":
        config = LLMConfig(base_url=s["llm_url"], model=s["llm_model"],
                           api_key=s["llm_api_key"], timeout_s=s["llm_timeout"],
                           instruction=s["instruction"])
        key_state = f"set ({src['llm_api_key']})" if config.api_key else "none"
        print(f"[agent] LLM orchestrator: {config.base_url} model={config.model} "
              f"api_key={key_state} timeout={config.timeout_s:g}s")
        LLMOrchestrator(config)   # validate URL scheme now, not at first decision
    else:
        if s["instruction"]:
            print("[agent] note: instruction is only used by the llm orchestrator")
        if src["vision"] != "default" and s["vision"]:
            print("[agent] note: vision is only used by the llm orchestrator")

    use_vision = bool(s["vision"]) and config is not None

    def _build(model, data, tracker, base, arm):
        orch = (LLMOrchestrator(config) if config is not None
                else RuleBasedOrchestrator())
        grabber = None
        if use_vision:
            try:
                grabber = FrameGrabber(
                    model, data,
                    cameras={"next": s["vision_cameras_next"],
                             "recovery": s["vision_cameras_recovery"],
                             "speculative": s["vision_cameras_speculative"]},
                    width=s["vision_width"], height=s["vision_height"])
            except ValueError as e:
                print(f"[agent] vision disabled: {e}")
        return HierarchicalAgent(model, data, tracker, base, arm, orchestrator=orch,
                                 vision=grabber, prefetch=s["prefetch"])

    _build = _wrap(_build)
    _build.settings = {k: v for k, v in s.items() if k != "llm_api_key"}
    return _build


def _make_planner_factory(s, src, instruction, scenario, wait_for_instruction, wrap, interactive=False):
    """brain=planner: LLM (or rule) High-Level Agent -> Skill-Level Agent -> controllers."""
    from frankenbot.agent.decision_log import DecisionLog
    from frankenbot.agent.llm_client import ChatClient
    from frankenbot.agent.task_agent import TaskAgent
    from frankenbot.agent.task_planner import LLMPlanner, RulePlanner
    from frankenbot.agent.rule_baseline import RulePushPlanner
    text = instruction or s["instruction"] or (scenario.instruction if scenario is not None else None)
    if s["orchestrator"] == "llm":
        # a plan is a long answer: unless the user set a timeout, allow more than the 30 s default
        timeout = 60.0 if src["llm_timeout"] == "default" else s["llm_timeout"]
        client = ChatClient(s["llm_url"], s["llm_model"], s["llm_api_key"], timeout,
                            provider=s["llm_provider"], region=s["llm_region"],
                            aws_profile=s["llm_aws_profile"], max_tokens=s["llm_max_tokens"])
        print(f"[planner] LLM: {client.describe()} (key from {src['llm_api_key']})")
    else:
        client = None
    def _build(model, data, tracker, base, arm):
        planner = (LLMPlanner(client) if client is not None
                   else RulePushPlanner() if s["orchestrator"] == "rule-push" else RulePlanner())
        tag = "-".join(x for x in (getattr(scenario, "name", None), s["orchestrator"]) if x)
        log = DecisionLog(directory=s["decision_log_dir"] or None,
                          run_id=f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}-{secrets.token_hex(2)}")   # parallel runs never share a file
        camera = None
        if s["planner_vision"]:
            if client is None:
                print("[planner] note: planner vision needs --orchestrator llm; images are off")
            else:
                from frankenbot.agent.planner_vision import VisionError, VLMCamera
                try:
                    camera = VLMCamera(model, data, s["planner_camera"], s["planner_image_width"],
                                       s["planner_image_height"])
                    print(f"[planner] vision ON: {camera.describe()} (plan + escalation requests)")
                except VisionError as e:
                    raise ValueError(f"VLM camera unavailable: {e}") from None
        want = getattr(scenario, "perception_mode", "oracle")
        if scenario is not None and want != s["perception_mode"]:
            print(f"[planner] note: scenario {scenario.name} is meant for perception_mode={want}; running with "
                  f"{s['perception_mode']} (results of this run are diagnostic only)")
        brain = TaskAgent(model, data, tracker, base, arm, planner=planner,
                          instruction=None if wait_for_instruction else text, log=log,
                          noise_sigma=s["perception_noise"], wait_for_instruction=wait_for_instruction,
                          interactive=interactive, camera=camera, perception_mode=s["perception_mode"],
                          prelude=getattr(scenario, "prelude", None) or None)
        if s["planner_vision"] and camera is None and client is not None:
            brain.vision.update(mode="requested", status="unavailable", error="camera could not be created")
        log.add("run_config", brain="planner", planner=s["orchestrator"],
                llm_url=s["llm_url"] if client is not None else None,
                llm_model=s["llm_model"] if client is not None else None,
                llm_timeout_s=(client.timeout_s if client is not None else None),
                planner_vision=bool(camera is not None), camera=(camera.describe() if camera else None),
                perception_mode=s["perception_mode"],
                scenario=getattr(scenario, "name", None), seed=getattr(scenario, "seed", None))
        print(f"[planner] decision log: {log.path}" if log.path else "[planner] decision log: memory only")
        return brain
    built = wrap(_build)
    built.settings = {k: v for k, v in s.items() if k != "llm_api_key"}
    return built
