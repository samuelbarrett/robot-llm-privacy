import os
from pathlib import Path
import queue
import threading
import time
import json
import random
import cattrs
from collections import deque

from sota_thinclient import ConnectionManager
from sota_thinclient.pose import SotaState, Command

from modules.interruption import HighSeverityRobotInterruption, LowSeverityRobotInterruption


WORKER_TIMEOUT_INTERVAL_S = 0.5
ANIMATOR_SEND_PACER_MS = 100

LOW_INTERRUPTION_ANIMS = [
    "interrupt/1_low_raise_hand",
    "interrupt/2_low_hesitant",
    "interrupt/3_low_thinking",
]
HIGH_INTERRUPTION_ANIMS = [
    "interrupt/4_high_wave1",
    "interrupt/5_high_wave2",
]
POSES_DIR = "animations/poses"
HOLD_INTERUPTION_POSE_MS = 1000

TALK_ANIM = "talk_no_pausing"


class MotionController:
    """
    Motion controller for the Sota robot that manages sending poses and queuing animations.
    """
    
    def __init__(self, sota: ConnectionManager, dm):
        self.sota = sota
        self.dm = dm
        self.sota.pose.enable()
        state: SotaState = self.sota.pose.get_sota_state()
        self._servos_enabled = state.servos_enabled
        self._animation_worker: threading.Thread = threading.Thread(
            target=self._animation_worker
        )
        self._stop_event = threading.Event()
        self._animate = threading.Event()
        self._animation_queue = queue.Queue()
        
        # talk animation is handled differently than other anims - we track where we left off so we can resume from the same point later.
        self.current_anim_is_talk = False
        self.talk_anim_index = 0

    def send_pose_append(self, posename: str, msec: int):
        """Send a pose to be appended to the current motion queue."""
        self._send_pose(posename, msec, Command.APPEND)

    def send_pose_prepend(self, posename: str, msec: int):
        """Send a pose to be prepended to the current motion queue."""
        self._send_pose(posename, msec, Command.PREPEND)

    def send_pose_interrupt_prepend(self, posename: str, msec: int):
        """Send a pose to interrupt the current motion and prepend the new pose."""
        self._send_pose(posename, msec, Command.INTERRUPT_AND_PREPEND)

    def send_pose_clear_and_add(self, posename: str, msec: int):
        """Send a pose to clear the current motion queue and add the new pose."""
        self._send_pose(posename, msec, Command.CLEAR_AND_ADD)

    def _send_pose(self, posename: str, msec: int, command: Command):
        """Internal function to send a pose with the specified command."""
        try:
            pose_file = os.path.join(POSES_DIR, f"{posename}.json")
            pose: SotaState = MotionController.load_pose_from_file(pose_file)
            self._send_pose_object(pose, msec, command)
        except Exception as e:
            print(f"Error while setting pose: {e}")
            return

    def _send_pose_object(self, pose: SotaState, msec: int, command: Command):
        """Internal function to send a SotaState pose object with the specified command."""
        if not self._servos_enabled:
            self.sota.pose.set_servos_enabled(True)
            self._servos_enabled = True
        try:
            self.sota.pose.send_command(pose, msec=msec, command=command)
        except Exception as e:
            print(f"Error while setting pose: {e}")
            return
        
    def animation_state_hook(self, is_talking: bool):
        """
        Hook function to trigger animations based on talking state and interruption state. 
        This function is called by the AudioGatingModule when the talking state changes.
        """
        if is_talking:
            self.send_pose_clear_and_add("lights/eyes_active", 100)
            if self.dm.active_interruption:
                self.stop_animation()
                self.send_interruption_poses(self.dm.active_interruption)
                self.send_pose_append("neutral", 850)
            elif not self.dm.active_interruption:
                self.current_anim_is_talk = True
                self.start_animation(TALK_ANIM, loop=True)
        elif not is_talking:
            self.stop_animation()
            self.send_pose_prepend("lights/eyes_idle", 100)
            
    def send_interruption_poses(self, interruption):
        """Send interruption pose(s) based on severity."""
        if isinstance(interruption, LowSeverityRobotInterruption):
            pose = random.choice(LOW_INTERRUPTION_ANIMS)
            self.send_pose_append(pose, 800)
            self.send_pose_append(pose, HOLD_INTERUPTION_POSE_MS)
        elif isinstance(interruption, HighSeverityRobotInterruption):
            self.send_pose_append(HIGH_INTERRUPTION_ANIMS[0], 950)
            self.send_pose_append(HIGH_INTERRUPTION_ANIMS[1], 350)
            self.send_pose_append(HIGH_INTERRUPTION_ANIMS[0], 500)
            self.send_pose_append(HIGH_INTERRUPTION_ANIMS[1], 350)
            self.send_pose_append(HIGH_INTERRUPTION_ANIMS[0], 500)
            self.send_pose_append(HIGH_INTERRUPTION_ANIMS[1], 350)
            self.send_pose_append(HIGH_INTERRUPTION_ANIMS[1], 500) # hold pose slightly

    def start_animation(self, animation_name: str, loop: bool = False):
        """Start an animation. The animation will be loaded from a JSON file and executed in sequence."""
        if not self._animation_worker.is_alive():
            self._animation_worker.start()
        filepath = os.path.join(POSES_DIR, f"{animation_name}.json")
        self._animation_queue.put((filepath, loop))
        self._animate.set()

    def stop_animation(self):
        """Stop animation."""
        if not self._animation_worker.is_alive() or not self._animate.is_set():
            print("No animation is currently running.")
            return
        self._animate.clear()

    def _animation_worker(self):
        """Worker thread that processes the animation queue and executes animations."""
        while not self._stop_event.is_set():
            if not self._animate.wait(WORKER_TIMEOUT_INTERVAL_S):
                continue
            if self._stop_event.is_set():
                break

            animation, looping = self._animation_queue.get(
                block=True, timeout=WORKER_TIMEOUT_INTERVAL_S
            )
            if not animation:
                print("No animation queued, skipping...")
                continue
            anim: list[tuple[SotaState, int]] = MotionController.load_animation_from_file(animation)
            self._animator(anim=anim, looping=looping)
            self._animate.clear()

    def _animator(self, anim: list[tuple[SotaState, int]], looping: bool = False):
        """Execute the given animation sequence, optionally looping."""
        if looping:
            while not self._stop_event.is_set() and self._animate.is_set():
                if self.current_anim_is_talk:
                    if not self._animate_once_wrapping(anim):
                        break
                else:
                    if not self._animate_once(anim):
                        break
        else:
            self._animate_once(anim)

    def _animate_once(self, anim: list[tuple[SotaState, int]]) -> bool:
        """Execute the given animation sequence once. Returns True if stop events are set while animating, False otherwise."""
        for pose, msec in anim:
            if self._stop_event.is_set() or not self._animate.is_set():
                return False
            self._send_pose_object(pose, msec, command=Command.APPEND)
            # pacing
            if msec > ANIMATOR_SEND_PACER_MS:
                time.sleep((msec - ANIMATOR_SEND_PACER_MS) / 1000.0)
        return True
    
    def _animate_once_wrapping(self, anim: list[tuple[SotaState, int]]) -> bool:
        """Execute a wrapping animation sequence once, starting from the last seen pose."""
        anim = deque(anim)
        anim.rotate(-self.talk_anim_index)
        
        for pose, msec in anim:
            if self._stop_event.is_set() or not self._animate.is_set():
                return False
            self._send_pose_object(pose, msec, command=Command.APPEND)
            self.talk_anim_index = (self.talk_anim_index + 1) % len(anim)
            # pacing
            if msec > ANIMATOR_SEND_PACER_MS:
                time.sleep((msec - ANIMATOR_SEND_PACER_MS) / 1000.0)
        return True

    def finish(self):
        self._stop_event.set()
        if self._animation_worker.is_alive():
            self._animation_worker.join()
        self.sota.pose.disable()
        
    # ==== helpers ====
    
    @staticmethod
    def load_pose_from_file(filepath: str) -> SotaState:
        """Deserialize a pose from a JSON file and return it as a SotaState object."""
        try:
            with open(filepath, "r") as f:
                pose_data = json.load(f)
                pose: SotaState = cattrs.structure(pose_data, SotaState)
                return pose
        except FileNotFoundError:
            print(f"Pose file not found: {filepath}")
            return None
        except json.JSONDecodeError:
            print(f"Invalid JSON in file: {filepath}")
            return None
        except Exception as e:
            print(f"Error while loading pose: {e}")
            return None
    
    @staticmethod
    def load_animation_from_file(filepath: str) -> list[tuple[SotaState, int]]:
        """Deserialize an animation from a JSON file and return it as a list of (SotaState, msec) tuples."""
        try:
            with open(filepath, "r") as f:
                animation_data = json.load(f)
                return [
                    (cattrs.structure(pose, SotaState), int(msec))
                    for pose, msec in animation_data
                ]
        except FileNotFoundError:
            print(f"Animation file not found: {filepath}")
            return []
        except json.JSONDecodeError:
            print(f"Invalid JSON in file: {filepath}")
            return []
        except Exception as e:
            print(f"Error while loading animation: {e}")
            return []
        
    @staticmethod
    def save_json_to_file(data, filepath: str):
        """Serialize data to a JSON file."""
        try:
            unstructured_data = cattrs.unstructure(data)
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, "w") as f:
                json.dump(unstructured_data, f, indent=4)
        except Exception as e:
            print(f"Error while saving to file: {e}")