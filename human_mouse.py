"""
Human-Like Mouse Movement Module
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
Mimics natural human hand movements to avoid detection by anti-cheat

Techniques used:
- Jerk/noise injection (humans don't move perfectly straight)
- Saccadic movement (humans make small jumps, not smooth sweeps)
- Acceleration/deceleration curves
- Breath-based micro-movement
- Mouse acceleration (Windows default)
- Deadzone (small movements ignored)
- Hand fatigue simulation
"""
import math
import random
import time
import numpy as np
import logging
from config import HumanMouse, AntiDetection

logger = logging.getLogger("AimAssist.HumanMouse")


class HumanMouseController:
    """Simulates natural human mouse movements"""
    
    def __init__(self):
        self.params = HumanMouse()
        self.anti_params = AntiDetection()
        self._start_time = time.time()
        self._last_saccade_time = 0
        self._breath_phase = 0
        self._fatigue_level = 0
        self._total_movement = 0
    
    def calculate_movement(self, target_x: float, target_y: float, 
                           current_x: float, current_y: float,
                           elapsed_ms: float = 0) -> dict:
        """
        Calculate human-like mouse movement from current to target position
        
        Returns: {
            "dx": float,      # Total X movement
            "dy": float,      # Total Y movement  
            "steps": list,    # Intermediate steps for smooth movement
            "duration_ms": float,  # Estimated duration
            "speed": float,   # Average speed
        }
        """
        # Calculate raw distance
        dx_raw = target_x - current_x
        dy_raw = target_y - current_y
        distance = math.sqrt(dx_raw**2 + dy_raw**2)
        
        if distance < self.anti_params.DEADZONE_PX:
            return {
                "dx": 0, "dy": 0, "steps": [], 
                "duration_ms": 0, "speed": 0
            }
        
        # Calculate speed with variance
        base_speed = self.params.MOVEMENT_SPEED_BASE + random.gauss(0, self.params.MOVEMENT_SPEED_VARIANCE)
        speed = max(10, base_speed)  # Minimum 10 px/s
        
        # Calculate duration
        duration_s = distance / speed
        duration_ms = duration_s * 1000
        
        # Add saccadic pauses
        if self.params.SACCADE_ENABLED:
            num_saccades = max(1, int(distance / 10))  # ~1 saccade per 10 pixels
            saccade_pause_ms = random.uniform(
                self.params.SACCADE_MIN_INTERVAL_MS,
                self.params.SACCADE_MAX_INTERVAL_MS
            )
            duration_ms += num_saccades * saccade_pause_ms
        
        # Generate movement steps (intermediate positions)
        steps = self._generate_movement_steps(
            current_x, current_y, target_x, target_y,
            distance, duration_ms
        )
        
        # Add breath-based drift
        if self.params.BREATH_ENABLED:
            breath_drift = self._calculate_breath_drift(elapsed_ms)
            for step in steps:
                step["x"] += breath_drift[0]
                step["y"] += breath_drift[1]
        
        # Add fatigue
        if self.anti_params.FATIGUE_ENABLED:
            fatigue = self._calculate_fatigue()
            for step in steps:
                step["x"] += random.gauss(0, fatigue)
                step["y"] += random.gauss(0, fatigue)
        
        # Apply curve deviation
        if self.params.CURVE_ENABLED:
            steps = self._apply_curve(steps, target_x, target_y)
        
        return {
            "dx": dx_raw,
            "dy": dy_raw,
            "steps": steps,
            "duration_ms": duration_ms,
            "speed": speed,
        }
    
    def _generate_movement_steps(self, start_x: float, start_y: float,
                                  end_x: float, end_y: float,
                                  distance: float, duration_ms: float) -> list:
        """
        Generate intermediate movement steps with human-like acceleration
        """
        num_steps = max(3, int(duration_ms / 16))  # ~60fps steps
        steps = []
        
        for i in range(num_steps + 1):
            t = i / num_steps  # 0 to 1
            
            # Human acceleration curve (ease-in-ease-out)
            t_smooth = self._ease_in_out(t)
            
            # Base linear interpolation
            x = start_x + (end_x - start_x) * t_smooth
            y = start_y + (end_y - start_y) * t_smooth
            
            # Add jerk/noise (humans don't move in straight lines)
            jerk_x = self._add_jerk(t, distance, self.params.JERK_INTENSITY)
            jerk_y = self._add_jerk(t, distance, self.params.JERK_INTENSITY)
            
            x += jerk_x
            y += jerk_y
            
            # Apply deadzone at start
            if t < 0.05:
                x = start_x
                y = start_y
            
            steps.append({
                "x": x,
                "y": y,
                "t": t,
                "delay_ms": (t * duration_ms),
            })
        
        return steps
    
    def _ease_in_out(self, t: float) -> float:
        """
        Ease-in-ease-out curve for natural acceleration
        Humans accelerate at start and decelerate at end
        """
        if t < self.params.ACCELERATION_PHASE:
            # Acceleration phase
            phase_t = t / self.params.ACCELERATION_PHASE
            return phase_t ** 2  # Quadratic acceleration
        elif t > 1 - self.params.DECELERATION_PHASE:
            # Deceleration phase
            phase_t = (t - (1 - self.params.DECELERATION_PHASE)) / self.params.DECELERATION_PHASE
            return 1 - (1 - phase_t) ** 2  # Quadratic deceleration
        else:
            # Constant speed phase
            return self.params.ACCELERATION_PHASE + (1 - self.params.ACCELERATION_PHASE - self.params.DECELERATION_PHASE) * (t - self.params.ACCELERATION_PHASE) / (1 - self.params.ACCELERATION_PHASE - self.params.DECELERATION_PHASE)
    
    def _add_jerk(self, t: float, distance: float, intensity: float) -> float:
        """Add random micro-movements (jerk) to mimic human hand"""
        # Frequency-based jitter
        freq = self.params.JERK_FREQUENCY
        jitter = math.sin(t * freq * math.pi * 2) * intensity * 2
        
        # Add random noise
        noise = random.gauss(0, intensity * 0.5)
        
        # Scale by distance (closer movements are more precise)
        scale = min(1, 20 / max(distance, 1))
        
        return (jitter + noise) * scale
    
    def _calculate_breath_drift(self, elapsed_ms: float) -> tuple:
        """Calculate breath-based mouse drift"""
        cycle = self.params.BREATH_CYCLE_MS
        phase = (elapsed_ms % cycle) / cycle
        
        # Sinusoidal drift
        drift = math.sin(phase * math.pi * 2) * self.params.BREATH_INTENSITY
        
        return (drift, 0)
    
    def _calculate_fatigue(self) -> float:
        """Calculate hand fatigue level based on uptime"""
        if not self.anti_params.FATIGUE_ENABLED:
            return 0
        
        uptime = time.time() - self._start_time
        if uptime < self.anti_params.FATIGUE_START_MS / 1000:
            return 0
        
        # Linear increase in fatigue
        fatigue_time = uptime - (self.anti_params.FATIGUE_START_MS / 1000)
        max_fatigue = self.anti_params.FATIGUE_MAX_INTENSITY
        fatigue = min(max_fatigue, fatigue_time / 300)  # Max after 5 more minutes
        
        self._fatigue_level = fatigue
        return fatigue
    
    def _apply_curve(self, steps: list, end_x: float, end_y: float) -> list:
        """Apply slight curve to movement path (humans rarely move perfectly straight)"""
        if not steps:
            return steps
        
        # Calculate curve center (perpendicular to line)
        start = steps[0]
        mid_idx = len(steps) // 2
        mid_step = steps[mid_idx]
        
        # Perpendicular offset
        dx = end_x - start["x"]
        dy = end_y - start["y"]
        length = math.sqrt(dx**2 + dy**2)
        if length == 0:
            return steps
        
        # Normal vector
        nx = -dy / length
        ny = dx / length
        
        # Apply curve at midpoint
        max_dev = self.params.CURVE_MAX_DEVIATION
        deviation = random.uniform(-max_dev, max_dev)
        
        # Only curve the middle portion of the movement
        for i, step in enumerate(steps):
            t = step["t"]
            # Curve is strongest in the middle, zero at start/end
            curve_factor = math.sin(t * math.pi)
            step["x"] += nx * deviation * curve_factor
            step["y"] += ny * deviation * curve_factor
        
        return steps
    
    def get_mouse_acceleration_curve(self) -> dict:
        """
        Return Windows-style mouse acceleration curve
        This makes the mouse feel more "natural" and less robotic
        """
        if not self.anti_params.WINDOWS_MOUSE_ACCELERATION:
            return {"enabled": False}
        
        # Windows default mouse acceleration is roughly:
        # speed_multiplier = 1 + (distance / threshold) * acceleration_factor
        return {
            "enabled": True,
            "threshold": 16,
            "acceleration_factor": 0.02,
            "formula": "speed * (1 + min(distance/threshold, 1) * factor)",
        }
    
    def should_pause(self) -> bool:
        """Determine if we should add a random pause (like human micro-stops)"""
        if not self.anti_params.RANDOM_PAUSE_ENABLED:
            return False
        
        # Random pause every 500ms to 3 seconds
        pause_chance = random.random()
        if pause_chance < 0.02:  # ~2% chance per tick
            pause_duration = random.uniform(
                self.anti_params.PAUSE_MIN_MS,
                self.anti_params.PAUSE_MAX_MS
            )
            logger.debug(f"Human pause: {pause_duration:.1f}ms")
            return True
        
        return False
    
    def reset(self):
        """Reset mouse controller state"""
        self._start_time = time.time()
        self._fatigue_level = 0
        logger.info("Human mouse controller reset")
