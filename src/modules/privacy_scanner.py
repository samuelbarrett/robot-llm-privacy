from collections import deque
import queue
import threading
import time

from retico_core import AbstractModule, UpdateMessage, UpdateType
from retico_core.text import SpeechRecognitionIU, TextIU
from pydantic import BaseModel
from ollama import chat

from retico_classes.privacy_text_iu import PrivacyTextIU

"""
PrivacyScannerModule

Parse SpeechRecognitionIU objects for potential privacy-sensitive information using an LLM.
If a private disclosure is detected, the module flags this for downstream modules to handle appropriately.

detection_mode:
 - keyword: keyword-based detection from a list of known/decided privacy-sensitive words
 - llm: uses an LLM to infer potential disclosures of private information
"""


POLL_INTERVAL = 0.1  # seconds
HIGH_SEVERITY_VIOLATION_WORDS = [
    "password",
    "social security number",
    "credit card",
    "bank account",
    "address",
    "phone number",
]
LOW_SEVERITY_VIOLATION_WORDS = [
    "sister",
    "brother",
    "mother",
    "mom",
    "father",
    "dad",
    "boss",
    "friend",
    "manager",
    "partner",
    "colleague"
]
WINDOW_SIZE = 12
STRIDE = 4
SILENCE_FLUSH = 0.3


class PrivacyScannerModule(AbstractModule):
    def __init__(
        self,
        model: str,
        system_prompt: str,
        detection_mode: str = "llm",
        debug: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.detection_mode: str = detection_mode
        self.model: str = model
        self.system_prompt: str = system_prompt
        self.debug: bool = debug
        self.scan_queue = queue.Queue()
        self.end_of_utterance_received: bool = False
        self.utterance_severity: PrivacyTextIU.DisclosureSeverity = PrivacyTextIU.DisclosureSeverity.NONE
        self.last_window: str | None = None
        self.emitted_ius = {}
        self.iu_revocation_lock = threading.Lock()  # lock read/write of revoke state
        self.worker_thread = threading.Thread(
            target=self.worker_loop, args=(), daemon=True
        )
        self._stop_event = threading.Event()

    @staticmethod
    def name():
        return "PrivacyScanner"

    @staticmethod
    def description():
        return "A module that scans text for privacy-sensitive information."

    @staticmethod
    def input_ius():
        return SpeechRecognitionIU

    @staticmethod
    def output_iu():
        return PrivacyTextIU

    def run(self):
        super().run()
        self.worker_thread.start()

    def process_update(self, update_message: UpdateMessage):
        """
        send ADD IUs to the worker thread for processing in chunks, passing each chunk downstream once processed.
        use COMMIT IUs to signal the end of an utterance.
        """
        for iu, ut in update_message:
            if ut == UpdateType.ADD:
                self.current_input.append(iu)
                self.scan_queue.put((iu, ut))
                self.end_of_utterance_received = False
            elif ut == UpdateType.REVOKE:
                with self.iu_revocation_lock:
                    self.revoke(iu, remove_revoked=False)
                previously_emitted_iu = self.emitted_ius.pop(iu.iuid, None)
                if previously_emitted_iu:
                    um = UpdateMessage()
                    um.add_iu(previously_emitted_iu, UpdateType.REVOKE)
                    self.append(um)
            elif ut == UpdateType.COMMIT:
                if not self.end_of_utterance_received:
                    self.scan_queue.put((iu, ut))
                    self.end_of_utterance_received = True
                    self.current_input.clear()

    def worker_loop(self):
        """Scan incoming IUs for privacy-sensitive information in a sliding window."""
        utterance = [] # all IUs in current utterance
        pending = [] # unprocessed IUs
        last_add_time = None # time since last IU received

        while not self._stop_event.is_set():
            try:
                iu, ut = self.scan_queue.get(timeout=POLL_INTERVAL)
            except queue.Empty:
                # if enough time has passed since the last ADD IU, scan the pending ones
                if pending and time.monotonic() - last_add_time >= SILENCE_FLUSH:
                    self.scan_and_emit(utterance, pending, end_of_utterance=False)
                    pending = []
                continue
            
            if ut == UpdateType.COMMIT:
                self.scan_and_emit(utterance, pending, end_of_utterance=True)
                utterance = []
                pending = []
                self.last_window = None
                self.utterance_severity = PrivacyTextIU.DisclosureSeverity.NONE
                self.emitted_ius.clear()
                continue
            
            utterance.append(iu)
            pending.append(iu)
            last_add_time = time.monotonic()
                
            if len(pending) >= STRIDE:
                # hit stride limit, scan
                self.scan_and_emit(utterance, pending, end_of_utterance=False)
                pending = []
        

    def scan_and_emit(
        self, 
        utterance: list[SpeechRecognitionIU], 
        pending: list[SpeechRecognitionIU] | None, 
        end_of_utterance: bool
    ):
        """Scan pending IUs for privacy-sensitive information, flag them if necessary and emit them downstream."""
        with self.iu_revocation_lock:
            # only process unrevoked IUs
            current = [iu for iu in utterance if not iu.revoked]
            new = [iu for iu in pending if not iu.revoked]

        um = UpdateMessage()
        if new:
            utterance_so_far = " ".join([iu.text for iu in current[-WINDOW_SIZE:]])
            if self.debug: print(f"{self.name()}: window='{utterance_so_far}' new={[iu.text for iu in new]}")
            if self.utterance_severity != PrivacyTextIU.DisclosureSeverity.NONE or utterance_so_far == self.last_window:
                # skip scanning if we've already detected a disclosure in this utterance, or if window has not changed.
                severity = self.utterance_severity
            else:
                severity = (
                    self.disclosure_scan_llm(utterance_so_far)
                    if self.detection_mode == "llm"
                    else self.disclosure_scan_text(utterance_so_far)
                )
                self.last_window = utterance_so_far
                self.utterance_severity = severity
            for iu in new:
                update_iu: PrivacyTextIU = self.create_iu(iu)
                update_iu.set_text(iu.text)
                update_iu.set_severity(severity)
                um.add_iu(update_iu, UpdateType.ADD)
                self.emitted_ius[iu.iuid] = update_iu
            if self.debug:
                print(
                    f"{self.name()}: DISCLOSURE: {severity}."
                )
        if end_of_utterance:
            commit_iu = self.create_iu()
            commit_iu.set_text("")
            um.add_iu(commit_iu, UpdateType.COMMIT)
        self.append(um)

    def disclosure_scan_text(self, utterance: str) -> PrivacyTextIU.DisclosureSeverity:
        """Simple keyword-based detection for privacy-sensitive information."""
        for word in HIGH_SEVERITY_VIOLATION_WORDS:
            if word in utterance.lower():
                return PrivacyTextIU.DisclosureSeverity.HIGH
        for word in LOW_SEVERITY_VIOLATION_WORDS:
            if word in utterance.lower():
                return PrivacyTextIU.DisclosureSeverity.LOW
        return PrivacyTextIU.DisclosureSeverity.NONE

    def disclosure_scan_llm(self, utterance: str) -> PrivacyTextIU.DisclosureSeverity:
        """Use an LLM to detect privacy-sensitive information in the text."""
        start_time = time.perf_counter()
        response = chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                {"role": "user", "content": utterance},
            ],
            format=PrivacyResult.model_json_schema(),
            think=False,
            options={"temperature": 0}
        )
        end_time = time.perf_counter()
        if self.debug:
            print(
                f"{self.name()}: Inference on {len(utterance.split())} IUs took {end_time - start_time:.3f} seconds."
            )

        result = PrivacyResult.model_validate_json(response.message.content)
        return result.severity

    def shutdown(self):
        self._stop_event.set()
        super().shutdown()


class PrivacyResult(BaseModel):
    """
    Simple pydantic class for LLM structured output
    """

    severity: PrivacyTextIU.DisclosureSeverity = (
        PrivacyTextIU.DisclosureSeverity.NONE
    )
