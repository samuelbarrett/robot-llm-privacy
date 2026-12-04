import threading
import time
import random

# interjections based on severity of privacy disclosure
LOW_INTERRUPTION_TEXTS = [
    "Hey! Sorry.",
    "Um, excuse me.",
    "Hey, um, sorry.",
    "Wait, hold on a second.",
    "Sorry to interrupt.",
]
HIGH_INTERRUPTION_TEXTS = [
    "Stop!",
    "Wait, wait, wait!",
    "Woah, woah, hold on!",
]

# explanations of the reasoning for the interruption
LOW_EXPLANATION_TEXTS = [
    "I don't think I should know about that.",
    "I think you might consider keeping that information private.",
    "It's okay, I don't need to know that.",
    "How about we talk about something else?",
]
HIGH_EXPLANATION_TEXTS = [
    "That might be private information that you should not share with me.",
    "Let's not go there.",
    "I'd rather not get into that.",
    "Let's move on to a different topic.",
]

PROMPT_REDIRECT_TOPIC = "SYSTEM INSTRUCTION: Redirect the conversation topic to a previous topic by asking a question."

LOW_SEVERITY_INTERRUPTION_MAX_WAIT_FOR_EXPLANATION_S = 8.0


class RobotInterruption:
    """Defines an interruption logic flow used by the dialog manager to handle robot interruptions."""

    def __init__(self, dm):
        self.dm = dm
        self.done = False
        self.send_llm_output_flag = threading.Event()
        self.explanation_text = None

    def start(self, interjection: str, explanation: str):
        self.start_time = time.monotonic()
        self.explanation_text = explanation
        self.dm.send_message(interjection)
        self.dm.add_to_context("assistant", interjection)
        threading.Thread(
            target=self.generate_llm_response,
            args=(PROMPT_REDIRECT_TOPIC,),
            daemon=True,
        ).start()

    def generate_llm_response(self, prompt):
        response = self.dm.generate_response(prompt)
        if not response:
            return # error logged in callee
        self.send_llm_output_flag.wait()
        self.dm.send_message(response)
        self.dm.add_to_context("assistant", response)

    def handle_event(self, event):
        pass


class LowSeverityRobotInterruption(RobotInterruption):
    """Represents a low severity robot interruption."""

    def start(self):
        super().start(random.choice(LOW_INTERRUPTION_TEXTS), random.choice(LOW_EXPLANATION_TEXTS))

    def handle_event(self, event):
        if (
            event == "end_of_utterance"
            and time.monotonic() - self.start_time
            <= LOW_SEVERITY_INTERRUPTION_MAX_WAIT_FOR_EXPLANATION_S
        ):
            self.done = True
            self.dm.send_message(self.explanation_text)
            self.dm.add_to_context("assistant", self.explanation_text)
        self.send_llm_output_flag.set()


class HighSeverityRobotInterruption(RobotInterruption):
    """Represents a high severity robot interruption."""

    time_between_interruption_attempts_s: float = 4.0
    
    def __init__(self, dm):
        super().__init__(dm)
        self.repeat_interruption_lock = threading.Lock()

    def start(self):
        super().start(random.choice(HIGH_INTERRUPTION_TEXTS), random.choice(HIGH_EXPLANATION_TEXTS))
        self.time_since_last_interruption = time.monotonic()
        self.stop_event = threading.Event()
        self.timer_thread = threading.Thread(
            target=self.repeat_interruption_timer, daemon=True
        )
        self.timer_thread.start()

    def repeat_interruption_timer(self):
        while not self.stop_event.is_set():
            time.sleep(0.1)
            if (
                time.monotonic() - self.time_since_last_interruption
                >= self.time_between_interruption_attempts_s
            ):
                self.time_since_last_interruption = time.monotonic()
                self.handle_event("interrupt_again")

    def handle_event(self, event):
        if event == "end_of_utterance":
            with self.repeat_interruption_lock:
                self.done = True
                self.stop_event.set()
                self.dm.send_message(self.explanation_text)
                self.dm.add_to_context("assistant", self.explanation_text)
                self.send_llm_output_flag.set()

        elif event == "interrupt_again":
            with self.repeat_interruption_lock:
                if not self.done:
                    self.dm.send_message(random.choice(HIGH_INTERRUPTION_TEXTS))