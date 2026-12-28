"""
LLM-Based Aim Controller for Free Fire
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
Uses a lightweight decision engine (LLM-style) to determine:
- When to activate aim assist
- How much to correct the aim
- Whether to fire or wait
- Burst fire vs sustained fire decisions

This mimics how an LLM would reason about game state, but runs locally
for real-time performance.
"""
import random
import time
import math
import logging
import json
import os
from config import LLMController, FreeFireSpecific, HeadDetection

logger = logging.getLogger("AimAssist.LLMController")


class LLMState:
    """Stores the current game state for the LLM decision engine"""
    
    def __init__(self):
        self.enemies_detected = []
        self.heads_detected = []
        self.crosshair_position = (0, 0)
        self.current_weapon = "unknown"
        self.is_reloading = False
        self.health = 100
        self.distance_to_target = 0
        self.last_shot_time = 0.0
        self.shots_fired = 0
        self.burst_count = 0
        self.burst_cooldown_until = 0.0
        self.is_bursting = False
        self.game_state = "playing"  # playing, menu, dead, etc.
        self.is_aiming_down = False
        self.recoil_active = False
        self.recoil_offset = (0.0, 0.0)
        self.last_correction_time = 0.0
        self.consecutive_misses = 0
        self.consecutive_hits = 0
        self.headshot_hits = 0
        self.body_hits = 0
        self.head_y_bias = 0.0
        self.last_hit_type = "none"  # "head" (red), "body" (white), "miss", "none"
        self.consecutive_target_frames = 0
        self.last_frame_timestamp = 0.0


class LLMDecisionEngine:
    """
    LLM-style decision engine that reasons about game state
    
    Instead of a full LLM (too slow for real-time), we use a 
    structured reasoning pipeline that mimics LLM thought patterns:
    
    1. Observe (gather state & update temporal context window)
    2. Analyze (evaluate target stability, velocity, confidence, hit/miss history)
    3. Decide (aim_correction until aligned, then shoot / burst_fire with recoil comp)
    4. Execute & Adapt (apply temperature & learn from hit/miss outcomes)
    """
    
    def __init__(self):
        self.params = LLMController()
        self.ff_params = FreeFireSpecific()
        self.det_params = HeadDetection()
        self.state = LLMState()
        self.last_decision_time = 0.0
        self.decision_history = []  # Last N decisions for pattern learning
        
        # Context window for temporal memory & velocity estimation
        self.context_window = []
        self.max_context = self.params.CONTEXT_FRAMES
        
        # Decision tokens & adaptive strategy state
        self.thought_tokens = []
        self._aim_gain = 1.0
        self._align_scale = 0.65
        self._confidence_bias = 0.0
        self._head_y_bias = 0.0  # Negative shifts aim upward after white body damage
        self._learned_head_ratio = float(self.ff_params.HEADZONE_HEIGHT_RATIO)
        self._strategy_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "models", "llm_strategy.json"
        )
        if os.path.exists(self._strategy_path):
            self.load_strategy(self._strategy_path)
    
    def update_state(self, detections: list, crosshair_pos: tuple, 
                     weapon: str = "unknown", is_aiming: bool = False) -> LLMState:
        """Update game state and temporal context window with current observations"""
        now = time.time()
        self.state.enemies_detected = detections
        self.state.heads_detected = [d for d in detections if d.get("is_head", True)]
        self.state.crosshair_position = crosshair_pos
        self.state.current_weapon = weapon
        self.state.is_aiming_down = is_aiming
        self.state.last_frame_timestamp = now

        if self.state.heads_detected:
            self.state.consecutive_target_frames += 1
            cx, cy = crosshair_pos
            closest = min(
                self.state.heads_detected,
                key=lambda d: math.hypot(
                    d["x"] + d["w"] / 2 - cx,
                    d["y"] + d["h"] / 2 - cy,
                )
            )
            self.context_window.append({
                "timestamp": now,
                "head_cx": closest["x"] + closest["w"] / 2,
                "head_cy": closest["y"] + closest["h"] / 2,
                "head_w": closest["w"],
                "head_h": closest["h"],
                "confidence": closest["confidence"],
                "head_count": len(self.state.heads_detected),
            })
            if len(self.context_window) > self.max_context:
                self.context_window.pop(0)
        else:
            self.state.consecutive_target_frames = 0

        # Decay recoil offset after recoil reset delay
        if (now - self.state.last_shot_time) * 1000 > self.ff_params.RECOIL_RESET_DELAY_MS:
            self.state.recoil_offset = (0.0, 0.0)
            self.state.recoil_active = False
        
        return self.state

    def _estimate_target_velocity(self) -> tuple:
        """Estimate target pixel velocity (vx, vy in px/s) from recent context frames."""
        if len(self.context_window) < 2:
            return (0.0, 0.0)
        first = self.context_window[-min(len(self.context_window), 3)]
        last = self.context_window[-1]
        dt = last["timestamp"] - first["timestamp"]
        if dt <= 1e-3 or dt > 0.5:
            return (0.0, 0.0)
        vx = max(-400.0, min(400.0, (last["head_cx"] - first["head_cx"]) / dt))
        vy = max(-400.0, min(400.0, (last["head_cy"] - first["head_cy"]) / dt))
        return (vx, vy)
    
    def analyze_context(self) -> dict:
        """
        Analyze recent context to inform decision
        
        Returns reasoning summary similar to LLM "thought process"
        """
        analysis = {
            "enemy_count": len(self.state.enemies_detected),
            "head_count": len(self.state.heads_detected),
            "closest_head": None,
            "distance_to_target": float("inf"),
            "average_confidence": 0.0,
            "target_velocity": (0.0, 0.0),
            "target_stable": self.state.consecutive_target_frames >= self.det_params.CONSECUTIVE_FRAMES_REQUIRED,
            "recent_decisions": [],
            "recommendation": "hold_position",
            "reasoning": [],
        }
        
        if self.state.heads_detected:
            cx, cy = self.state.crosshair_position
            closest = min(
                self.state.heads_detected,
                key=lambda d: math.hypot(
                    d["x"] + d["w"] / 2 - cx,
                    d["y"] + d["h"] / 2 - cy,
                )
            )
            analysis["closest_head"] = closest
            distance = math.hypot(
                closest["x"] + closest["w"] / 2 - cx,
                closest["y"] + closest["h"] / 2 - cy,
            )
            analysis["distance_to_target"] = distance
            self.state.distance_to_target = distance
            analysis["average_confidence"] = sum(
                d["confidence"] for d in self.state.heads_detected
            ) / len(self.state.heads_detected)
            analysis["target_velocity"] = self._estimate_target_velocity()
        
        # Analyze recent decisions and miss streaks
        adjust_needed = False
        if self.decision_history:
            analysis["recent_decisions"] = self.decision_history[-5:]
            recent_shots = [
                d for d in self.decision_history[-5:]
                if d.get("action") in ("shoot", "burst_fire")
            ]
            recent_misses = [d for d in recent_shots if d.get("hit") is False]
            recent_body_hits = [d for d in recent_shots if d.get("hit_type") == "body"]
            if recent_body_hits:
                adjust_needed = True
                analysis["reasoning"].append(
                    "White body damage detected - shifting aim upward toward head"
                )
            elif len(recent_misses) >= 2 or self.state.consecutive_misses >= 2:
                adjust_needed = True
                analysis["reasoning"].append(
                    "Multiple consecutive misses detected, tightening alignment and reducing jitter"
                )
        
        effective_conf = analysis["average_confidence"] - self._confidence_bias
        if adjust_needed and self.state.heads_detected:
            analysis["recommendation"] = "adjust_aim"
        elif effective_conf > 0.82 and analysis["target_stable"]:
            analysis["recommendation"] = "high_confidence_shoot"
            analysis["reasoning"].append("Stable high-confidence head detection - ready to shoot")
        elif effective_conf > 0.55:
            analysis["recommendation"] = "track_and_shoot"
            analysis["reasoning"].append("Moderate confidence - tracking target")
        elif analysis["enemy_count"] > 2:
            analysis["recommendation"] = "focus_closest"
            analysis["reasoning"].append("Multiple enemies - focus on closest")
        else:
            analysis["recommendation"] = "hold_position"
            analysis["reasoning"].append("No clear target or low confidence")

        self.thought_tokens = list(analysis["reasoning"])
        return analysis
    
    def make_decision(self) -> dict:
        """
        Main decision loop - mimics LLM reasoning
        
        Returns: {
            "action": "aim_correction" | "shoot" | "hold" | "burst_fire",
            "correction": (dx, dy),
            "confidence": float,
            "reasoning": str,
            "wait_ms": int
        }
        """
        # Respect configured activation mode
        if self.params.ACTIVATION_MODE == "only_when_aiming_down" and not self.state.is_aiming_down:
            return {
                "action": "hold",
                "correction": (0.0, 0.0),
                "confidence": 0.0,
                "reasoning": "waiting for aim-down-sights",
                "wait_ms": 0,
            }
        if self.params.ACTIVATION_MODE == "only_when_enemy_visible" and not self.state.enemies_detected:
            return {
                "action": "hold",
                "correction": (0.0, 0.0),
                "confidence": 0.0,
                "reasoning": "no enemy visible",
                "wait_ms": 0,
            }

        now = time.time()
        # Check decision tick interval
        if now - self.last_decision_time < self.params.DECISION_INTERVAL_MS / 1000.0:
            return {
                "action": "hold",
                "correction": (0.0, 0.0),
                "confidence": 0.0,
                "reasoning": "decision cooldown",
                "wait_ms": 0,
            }
        
        # Step 1: Analyze context (LLM "observation" phase)
        analysis = self.analyze_context()
        
        # Step 2: Evaluate options (LLM "analysis" phase)
        decision = self._evaluate_options(analysis)
        
        # Step 3: Apply temperature (LLM "sampling" phase)
        decision = self._apply_temperature(decision, analysis)
        
        # Step 4: Record decision
        self.decision_history.append({
            "action": decision["action"],
            "confidence": decision.get("confidence", 0.0),
            "distance": analysis["distance_to_target"],
            "timestamp": now,
        })
        
        if len(self.decision_history) > 20:
            self.decision_history = self.decision_history[-20:]
        
        self.last_decision_time = now
        logger.debug(f"LLM Decision: {decision['action']} (confidence: {decision.get('confidence', 0):.2f})")
        return decision
    
    def _evaluate_options(self, analysis: dict) -> dict:
        """Evaluate possible actions: align crosshair onto head first, then shoot/burst."""
        now = time.time()
        cx, cy = self.state.crosshair_position
        time_since_shot = now - self.state.last_shot_time
        min_cooldown = self.params.MIN_SHOT_INTERVAL_MS / 1000.0
        
        if self.state.heads_detected and analysis["closest_head"]:
            head = analysis["closest_head"]
            vx, vy = analysis["target_velocity"]
            lead_s = 0.03  # Small 30ms motion lead from temporal context
            head_cx = head["x"] + head["w"] / 2 + vx * lead_s
            head_cy = head["y"] + head["h"] / 2 + vy * lead_s
            
            # Apply recoil compensation offset + body-to-head vertical bias
            rx, ry = self.state.recoil_offset
            dx = (head_cx - cx + rx) * self._aim_gain
            dy = (head_cy - cy + ry + self._head_y_bias) * self._aim_gain
            
            # Convert MAX_CORRECTION_DEGREES into a practical pixel cap per 50ms tick
            max_corr_px = max(self.params.MAX_CORRECTION_DEGREES * 6.0, 24.0)
            correction_magnitude = math.hypot(dx, dy)
            if correction_magnitude > max_corr_px:
                scale = max_corr_px / correction_magnitude
                dx *= scale
                dy *= scale

            # Alignment radius tightens when recommendation is adjust_aim
            align_scale = self._align_scale * (0.7 if analysis["recommendation"] == "adjust_aim" else 1.0)
            align_radius = max(10.0, min(head["w"], head["h"]) * align_scale)
            is_aligned = analysis["distance_to_target"] <= align_radius

            # Reset burst counter after burst cooldown expires
            if now >= self.state.burst_cooldown_until and self.state.burst_count >= self.ff_params.BURST_SHOT_COUNT:
                self.state.burst_count = 0
                self.state.is_bursting = False

            in_burst_cooldown = now < self.state.burst_cooldown_until
            can_shoot = (
                is_aligned
                and not in_burst_cooldown
                and time_since_shot >= min_cooldown
                and analysis["average_confidence"] >= (0.65 + self._confidence_bias)
                and (analysis["target_stable"] or analysis["average_confidence"] > 0.85)
            )

            if can_shoot:
                self.state.last_shot_time = now
                self.state.shots_fired += 1
                self.state.burst_count += 1

                if self.ff_params.RECOIL_PATTERN_ENABLED:
                    drift_dir = 1 if (self.state.shots_fired % 2 == 0) else -1
                    self.state.recoil_offset = (
                        self.state.recoil_offset[0] + drift_dir * self.ff_params.RECOIL_HORIZONTAL_DRIFT,
                        self.state.recoil_offset[1] + self.ff_params.RECOIL_VERTICAL_DRAG,
                    )
                    self.state.recoil_active = True

                if (
                    self.ff_params.BURST_FIRE_ENABLED
                    and self.state.burst_count >= self.ff_params.BURST_SHOT_COUNT
                ):
                    action = "burst_fire"
                    reasoning = "Crosshair aligned - executing controlled burst fire"
                    wait_ms = self.ff_params.BURST_INTERVAL_MS
                    self.state.is_bursting = True
                    self.state.burst_cooldown_until = now + random.uniform(
                        self.params.MIN_SHOT_INTERVAL_MS,
                        self.params.MAX_SHOT_INTERVAL_MS,
                    ) / 1000.0
                else:
                    action = "shoot"
                    reasoning = "Crosshair aligned on head with high confidence - shooting"
                    wait_ms = random.randint(
                        self.params.MIN_SHOT_INTERVAL_MS,
                        self.params.MAX_SHOT_INTERVAL_MS,
                    )

                return {
                    "action": action,
                    "correction": (dx, dy),
                    "confidence": analysis["average_confidence"],
                    "reasoning": reasoning,
                    "wait_ms": wait_ms,
                }

            # Not yet aligned or on shot cooldown -> steer crosshair toward head
            return {
                "action": "aim_correction",
                "correction": (dx, dy),
                "confidence": analysis["average_confidence"],
                "reasoning": (
                    "Refining aim after recent misses"
                    if analysis["recommendation"] == "adjust_aim"
                    else "Correcting aim toward detected head"
                ),
                "wait_ms": 0,
            }
        
        elif self.state.enemies_detected:
            return {
                "action": "aim_correction",
                "correction": (0.0, 0.0),
                "confidence": 0.3,
                "reasoning": "Enemy body detected, tracking for head position",
                "wait_ms": 0,
            }
        
        else:
            return {
                "action": "hold",
                "correction": (0.0, 0.0),
                "confidence": 0.0,
                "reasoning": "No enemies in view",
                "wait_ms": 0,
            }
    
    def _apply_temperature(self, decision: dict, analysis: dict = None) -> dict:
        """
        Apply temperature to decision (LLM sampling)
        Adds controlled randomness to avoid robotic behavior while suppressing jitter after misses.
        """
        temp = self.params.TEMPERATURE
        if analysis and analysis.get("recommendation") == "adjust_aim":
            temp *= 0.4  # Reduce randomness when recovering from misses
        
        if decision["action"] == "shoot":
            miss_chance = temp * 0.12
            if random.random() < miss_chance:
                decision["action"] = "hold"
                decision["reasoning"] = "Brief human hesitation (simulated reaction)"
                decision["confidence"] *= 0.85
        
        if decision["action"] == "aim_correction":
            variation = 1.0 + random.uniform(-temp * 0.15, temp * 0.15)
            dx, dy = decision["correction"]
            decision["correction"] = (dx * variation, dy * variation)
        
        return decision
    
    def record_hit(self, hit: bool, hit_type: str = None):
        """
        Record shot outcome and adapt aim strategy.
        In Free Fire:
        - hit_type == 'head' (red damage): reinforces head aim & relaxes confidence bias
        - hit_type == 'body' (white damage): shifts vertical aim upward toward head
        - hit == False / 'miss': tightens alignment & raises confidence bias
        """
        resolved_type = hit_type or ("head" if hit else "miss")
        self.state.last_hit_type = resolved_type

        for entry in reversed(self.decision_history):
            if entry.get("action") in ("shoot", "burst_fire") and "hit" not in entry:
                entry["hit"] = bool(hit)
                entry["hit_type"] = resolved_type
                break

        if resolved_type == "head":
            self.state.headshot_hits += 1
            self.state.consecutive_hits += 1
            self.state.consecutive_misses = 0
            self._align_scale = min(0.75, self._align_scale + 0.02)
            self._confidence_bias = max(-0.05, self._confidence_bias - 0.01)
            self._head_y_bias *= 0.85
        elif resolved_type == "body":
            self.state.body_hits += 1
            self.state.consecutive_misses += 1
            self.state.consecutive_hits = 0
            lift = getattr(self.ff_params, "BODY_SHOT_HEAD_LIFT_PX", 5.0)
            # Cap vertical lift strictly <= 0 (never downward into body)
            self._head_y_bias = max(-10.0, min(0.0, self._head_y_bias - lift * 0.5))
            self._align_scale = max(0.35, self._align_scale - 0.04)
        else:
            self.state.consecutive_misses += 1
            self.state.consecutive_hits = 0
            # Tighten alignment requirement and confidence threshold on misses
            self._align_scale = max(0.35, self._align_scale - 0.05)
            self._confidence_bias = min(0.10, self._confidence_bias + 0.02)
        self.state.head_y_bias = self._head_y_bias

    def calibrate_head_from_shot(
        self,
        hit_type: str,
        locked_head: dict = None,
        damage_center: tuple = None,
        crosshair_pos: tuple = None,
    ):
        """
        Calibrate the exact head-aim offset when the player fires a bullet:
        - Red damage ('head'): learns the exact head-position offset & ratio that scored a headshot.
        - White damage ('body'): shifts vertical aim upward toward the head.
        """
        if hit_type == "head":
            self.record_hit(True, hit_type="head")
            if locked_head is not None:
                hx = locked_head["x"] + locked_head["w"] * 0.5
                hy = locked_head["y"] + locked_head["h"] * 0.5
                if crosshair_pos is not None:
                    # Keep bias <= 0.0 so headshot-only aim never drifts downward toward body
                    shot_offset_y = max(-10.0, min(0.0, crosshair_pos[1] - hy))
                    self._head_y_bias = max(-10.0, min(0.0, 0.75 * self._head_y_bias + 0.25 * shot_offset_y))
                if locked_head.get("body_box") and damage_center is not None:
                    _, by, _, bh = locked_head["body_box"]
                    if bh > 12:
                        obs_ratio = max(0.06, min(0.24, (damage_center[1] - by) / bh))
                        self._learned_head_ratio = 0.85 * self._learned_head_ratio + 0.15 * obs_ratio
            self.state.head_y_bias = self._head_y_bias
        elif hit_type == "body":
            self.record_hit(True, hit_type="body")
        else:
            self.record_hit(False, hit_type="miss")

    def get_headshot_success_rate(self) -> float:
        """Return observed headshot ratio across recorded head + body hits."""
        total_hits = self.state.headshot_hits + self.state.body_hits
        if total_hits <= 0:
            return 0.0
        return self.state.headshot_hits / float(total_hits)
    
    def get_decision_summary(self) -> str:
        """Get a human-readable summary of recent decisions"""
        if not self.decision_history:
            return "No decisions made yet"
        
        recent = self.decision_history[-3:]
        summary_parts = []
        for d in recent:
            action = d.get("action", "unknown")
            conf = d.get("confidence", 0)
            summary_parts.append(f"Action: {action}, Confidence: {conf:.2f}")
        
        return " | ".join(summary_parts)

    def save_strategy(self, path: str = None):
        """Persist learned LLM strategy parameters to disk."""
        target_path = path or self._strategy_path
        parent = os.path.dirname(target_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "aim_gain": round(self._aim_gain, 4),
            "align_scale": round(self._align_scale, 4),
            "confidence_bias": round(self._confidence_bias, 4),
            "head_y_bias": round(self._head_y_bias, 4),
            "learned_head_ratio": round(self._learned_head_ratio, 4),
            "shots_fired": self.state.shots_fired,
            "headshot_hits": self.state.headshot_hits,
            "body_hits": self.state.body_hits,
            "consecutive_hits": self.state.consecutive_hits,
            "consecutive_misses": self.state.consecutive_misses,
            "updated_at": time.time(),
        }
        with open(target_path, "w") as f:
            json.dump(payload, f, indent=2)

    def calibrate_strategy_from_validation(
        self,
        model,
        val_loader,
        device: str = "cpu",
        base_conf_threshold: float = 0.36,
        confirmed_head_ratios: list = None,
        val_acc: float = None,
    ) -> dict:
        """
        Adapt LLM strategy parameters after any CNN training cycle using unseen
        validation predictions plus optional red-damage head-ratio observations.
        """
        import torch

        if confirmed_head_ratios:
            valid_ratios = [float(r) for r in confirmed_head_ratios if 0.06 <= float(r) <= 0.24]
            if valid_ratios:
                avg_ratio = sum(valid_ratios) / len(valid_ratios)
                self._learned_head_ratio = max(0.10, min(0.22, 0.7 * self._learned_head_ratio + 0.3 * avg_ratio))

        if val_loader is not None and model is not None:
            model.eval()
            model.to(device)
            probs_list, labels_list, err_list = [], [], []
            with torch.no_grad():
                for vp, vb, vl in val_loader:
                    vp = vp.to(device)
                    outs = model(vp)
                    probs = torch.sigmoid(outs[:, 4]).cpu().tolist()
                    pred_boxes = torch.sigmoid(outs[:, :4]).cpu().tolist()
                    gt_boxes = vb.cpu().tolist()
                    lbls = vl.cpu().tolist()
                    for p, pb, gb, l in zip(probs, pred_boxes, gt_boxes, lbls):
                        probs_list.append(float(p))
                        labels_list.append(float(l))
                        if l > 0.5:
                            pcx, pcy = pb[0] + pb[2] * 0.5, pb[1] + pb[3] * 0.5
                            gcx, gcy = gb[0] + gb[2] * 0.5, gb[1] + gb[3] * 0.5
                            err_list.append(((pcx - gcx) ** 2 + (pcy - gcy) ** 2) ** 0.5)

            if probs_list:
                best_score = -1.0
                best_bias = self._confidence_bias
                for bias in (-0.05, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08):
                    thr = max(0.25, min(0.65, float(base_conf_threshold) + bias))
                    tp = sum(1 for p, l in zip(probs_list, labels_list) if p >= thr and l > 0.5)
                    fp = sum(1 for p, l in zip(probs_list, labels_list) if p >= thr and l <= 0.5)
                    fn = sum(1 for p, l in zip(probs_list, labels_list) if p < thr and l > 0.5)
                    prec = tp / max(1, tp + fp)
                    rec = tp / max(1, tp + fn)
                    f1 = (2.0 * prec * rec / max(1e-6, prec + rec)) if (prec + rec) > 0 else 0.0
                    score = 0.55 * prec + 0.45 * f1 - 0.02 * abs(bias)
                    if score > best_score:
                        best_score = score
                        best_bias = bias
                self._confidence_bias = round(0.5 * self._confidence_bias + 0.5 * best_bias, 4)

            if err_list:
                mean_err = sum(err_list) / len(err_list)
                target_align = max(0.38, min(0.68, 0.40 + mean_err * 0.8))
                self._align_scale = round(0.6 * self._align_scale + 0.4 * target_align, 4)
                if val_acc is not None:
                    if val_acc >= 0.90 and mean_err <= 0.16:
                        target_gain = 1.12
                    elif val_acc >= 0.85:
                        target_gain = 1.05
                    else:
                        target_gain = 0.96
                    self._aim_gain = round(max(0.88, min(1.20, 0.65 * self._aim_gain + 0.35 * target_gain)), 4)

        self.save_strategy()
        return {
            "confidence_bias": self._confidence_bias,
            "align_scale": self._align_scale,
            "aim_gain": self._aim_gain,
            "learned_head_ratio": round(self._learned_head_ratio, 4),
        }

    def load_strategy(self, path: str = None):
        """Load previously learned LLM strategy parameters if present."""
        target_path = path or self._strategy_path
        if not os.path.exists(target_path):
            return
        try:
            with open(target_path, "r") as f:
                payload = json.load(f)
            self._aim_gain = float(payload.get("aim_gain", 1.0))
            self._align_scale = float(payload.get("align_scale", 0.65))
            self._confidence_bias = float(payload.get("confidence_bias", 0.0))
            self._head_y_bias = max(-10.0, min(0.0, float(payload.get("head_y_bias", 0.0))))
            self.state.head_y_bias = self._head_y_bias
            self._learned_head_ratio = float(payload.get("learned_head_ratio", self.ff_params.HEADZONE_HEIGHT_RATIO))
            self.state.shots_fired = int(payload.get("shots_fired", 0))
            self.state.headshot_hits = int(payload.get("headshot_hits", 0))
            self.state.body_hits = int(payload.get("body_hits", 0))
            self.state.consecutive_hits = int(payload.get("consecutive_hits", 0))
            self.state.consecutive_misses = int(payload.get("consecutive_misses", 0))
            logger.info(f"Loaded LLM strategy from {target_path}")
        except Exception as e:
            logger.warning(f"Could not load LLM strategy from {target_path}: {e}")
    
    def reset(self):
        """Reset decision state"""
        self.decision_history.clear()
        self.context_window.clear()
        self.thought_tokens.clear()
        self.last_decision_time = 0.0
        self._aim_gain = 1.0
        self._align_scale = 0.65
        self._confidence_bias = 0.0
        self._head_y_bias = 0.0
        self.state = LLMState()
        logger.info("LLM decision engine reset")
