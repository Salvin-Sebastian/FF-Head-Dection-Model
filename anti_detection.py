"""
Anti-Detection Module for Free Fire Aim Assist
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
Multiple layers of stealth to avoid detection by Free Fire's anti-cheat

Strategies:
1. Dynamic threshold variation (detection sensitivity changes over time)
2. Randomized activation (not always on)
3. Natural mouse acceleration
4. Deadzone and dead-stop behavior
5. Movement limit per frame (can't move faster than human)
6. Simulated fatigue (performance degrades over time like a human)
7. Pattern variation (never the exact same movement twice)
"""
import random
import time
import math
import logging
from config import AntiDetection

logger = logging.getLogger("AimAssist.AntiDetection")


class AntiDetectionLayer:
    """Multi-layer anti-detection system"""
    
    def __init__(self):
        self.params = AntiDetection()
        self._start_time = time.time()
        self._activation_state = False
        self._dynamic_threshold = self.params.CONFIDENCE_THRESHOLD if hasattr(self.params, 'CONFIDENCE_THRESHOLD') else 0.72
        self._last_activation_check = 0
        self._activation_seed = random.random()
        self._shot_pattern = []  # Track shot timing patterns
        self._movement_history = []  # Track movement patterns
    
    def should_activate(self, current_confidence: float = None) -> bool:
        """
        Decide whether to activate aim assist right now
        
        Uses probability + confidence threshold + dynamic variation
        """
        if not self.params.RANDOMIZE_ACTIVATION:
            return True
        
        now = time.time()
        if now - self._last_activation_check < 0.5:
            return self._activation_state
        
        self._last_activation_check = now
        
        # Check base probability
        if random.random() > self.params.ACTIVATION_PROBABILITY:
            logger.debug("Activation check: probability failed")
            self._activation_state = False
            return False
        
        # Check confidence threshold (with dynamic variation)
        if current_confidence is not None:
            threshold = self._get_dynamic_threshold()
            if current_confidence < threshold:
                logger.debug(
                    f"Activation check: confidence {current_confidence:.2f} < "
                    f"threshold {threshold:.2f}"
                )
                self._activation_state = False
                return False
        
        logger.debug("Activation check: passed")
        self._activation_state = True
        return True
    
    def _get_dynamic_threshold(self) -> float:
        """Get dynamically varying confidence threshold"""
        if not self.params.DYNAMIC_THRESHOLD:
            return 0.72
        
        # Threshold oscillates slightly over time
        time_factor = math.sin(time.time() / 10) * self.params.THRESHOLD_VARIANCE
        base = 0.72
        threshold = base + time_factor
        self._dynamic_threshold = threshold
        return threshold
    
    def validate_movement(self, dx: float, dy: float) -> dict:
        """
        Validate if a mouse movement is within human-like parameters
        
        Returns: {
            "valid": bool,
            "dx": float,      # Possibly adjusted dx
            "dy": float,      # Possibly adjusted dy
            "reason": str,
        }
        """
        result = {"dx": dx, "dy": dy, "valid": True, "reason": "ok"}
        
        # Check deadzone
        magnitude = math.sqrt(dx**2 + dy**2)
        if magnitude < self.params.DEADZONE_PX:
            result["dx"] = 0
            result["dy"] = 0
            result["valid"] = True
            result["reason"] = "deadzone"
            return result
        
        # Check max pixels per frame
        max_px = self.params.MAX_PX_PER_FRAME
        if magnitude > max_px:
            scale = max_px / magnitude
            result["dx"] = dx * scale
            result["dy"] = dy * scale
            result["reason"] = "max_px_per_frame"
            result["valid"] = True
        
        # Distance-based sensitivity (smooth deterministic curve, no random choppiness)
        if self.params.DISTANCE_SENSITIVITY:
            sensitivity_factor = 1.0 / (1.0 + magnitude / 160.0)
            result["dx"] *= sensitivity_factor
            result["dy"] *= sensitivity_factor
        
        return result
    
    def record_shot(self, shot_time: float, hit: bool):
        """Record shot timing to detect unnatural patterns"""
        self._shot_pattern.append({
            "time": shot_time,
            "hit": hit,
        })
        
        # Keep only last 50 shots
        if len(self._shot_pattern) > 50:
            self._shot_pattern.pop(0)
    
    def check_shot_pattern(self) -> dict:
        """
        Analyze shot timing pattern for unnatural regularity
        
        Returns: {
            "is_natural": bool,
            "regularity": float,  # 0 = random, 1 = perfectly regular
            "avg_interval_ms": float,
        }
        """
        if len(self._shot_pattern) < 5:
            return {
                "is_natural": True,
                "regularity": 0,
                "avg_interval_ms": 0,
            }
        
        # Calculate intervals between shots
        intervals = []
        for i in range(1, len(self._shot_pattern)):
            interval = (self._shot_pattern[i]["time"] - 
                       self._shot_pattern[i-1]["time"]) * 1000
            intervals.append(interval)
        
        if not intervals:
            return {"is_natural": True, "regularity": 0, "avg_interval_ms": 0}
        
        # Calculate coefficient of variation (CV)
        avg_interval = sum(intervals) / len(intervals)
        if avg_interval == 0:
            return {"is_natural": True, "regularity": 0, "avg_interval_ms": 0}
        
        variance = sum((x - avg_interval) ** 2 for x in intervals) / len(intervals)
        std_dev = math.sqrt(variance)
        cv = std_dev / avg_interval  # Coefficient of variation
        
        # Humans have CV around 0.2-0.4, bots have CV near 0
        is_natural = cv > 0.15
        
        return {
            "is_natural": is_natural,
            "regularity": min(1, cv / 0.5),
            "avg_interval_ms": avg_interval,
        }
    
    def add_natural_noise(self, value: float, noise_level: float = 0.05) -> float:
        """Add small random noise to any value to make it less robotic"""
        noise = random.gauss(0, noise_level * abs(value))
        return value + noise
    
    def get_fatigue_factor(self) -> float:
        """Get current fatigue factor (increases over time)"""
        if not self.params.FATIGUE_ENABLED:
            return 1.0
        
        uptime = time.time() - self._start_time
        if uptime < self.params.FATIGUE_START_MS / 1000:
            return 1.0
        
        # Gradually increase fatigue
        fatigue_time = uptime - (self.params.FATIGUE_START_MS / 1000)
        max_fatigue = self.params.FATIGUE_MAX_INTENSITY
        factor = max(1 - max_fatigue, 1 - (fatigue_time / 600))  # Degradation over 10 min
        
        return factor
    
    def record_movement(self, dx: float, dy: float):
        """Record movement for pattern analysis"""
        self._movement_history.append({
            "dx": dx,
            "dy": dy,
            "magnitude": math.sqrt(dx**2 + dy**2),
            "timestamp": time.time(),
        })
        
        if len(self._movement_history) > 100:
            self._movement_history.pop(0)
    
    def get_movement_stats(self) -> dict:
        """Get statistics about recent movement patterns"""
        if not self._movement_history:
            return {}
        
        magnitudes = [m["magnitude"] for m in self._movement_history]
        return {
            "avg_magnitude": sum(magnitudes) / len(magnitudes),
            "max_magnitude": max(magnitudes),
            "min_magnitude": min(magnitudes),
            "total_movements": len(self._movement_history),
        }
    
    def reset(self):
        """Reset anti-detection state"""
        self._start_time = time.time()
        self._activation_state = False
        self._shot_pattern.clear()
        self._movement_history.clear()
        logger.info("Anti-detection layer reset")
