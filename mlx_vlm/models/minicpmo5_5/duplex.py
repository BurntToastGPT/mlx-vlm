"""Live conversation with MiniCPM-o 5.5: it listens while it speaks.

The session takes one second of sound at a time, and with it a picture if there is a
camera. After each second the model decides to listen or to speak; when it speaks, it
returns the words and the speech tokens for about one second. Turning speech tokens
into sound is a separate step.
It can call tools while it talks; their results come in with a later second.
"""

import copy
import json
import re
import string
from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx
import numpy as np
from transformers.audio_utils import spectrogram, window_function

from ...sample_utils import apply_top_k, apply_top_p
from ...tools.parsers.minicpm5 import parse_tool_call
from ..cache import KVCache
from ..minicpmo.tts import TTSSamplingParams
from ..minicpmv4_7.rope import CanvasRoPE

SAMPLE_RATE = 16000
FIRST_SAMPLES = 16480  # The first piece is 30 ms longer: the convolutions look ahead.
FIRST_PADDING = 560  # Silence in front of it, so that one second is enough.
SPEECH_TOKENS_PER_SECOND = 25
SAME_CALL_SECONDS = 5  # So long after its answer, a call is not made again.

# The texts that the model was trained with for conversations with tools.
TOOLS_PROMPT = (
    "You are operating in duplex Agent mode. The timeline is organized into units of "
    "approximately one second. In the user_audio_slot, you receive the user's speech "
    "for the current unit. When you need to speak, make a speak decision in the "
    "ai_spoken_slot and generate the text to be spoken during the current unit; "
    "otherwise, make a listen decision. In the ai_non_spoken_slot, you may generate "
    "tool_call content, but you must not generate think content; if no additional "
    "action is needed, generate no_action. In the input_event_slot, you receive tool "
    "results or other independent event information. Unless there are other special "
    "requirements, you must follow these interaction principles: you should not speak "
    "while the user is speaking. You should begin replying to the user in the unit "
    "where the user finishes expressing their intent. If the user's intent can be "
    "answered without any tool call, you should only generate the text to be spoken in "
    "the ai_spoken_slot. If the user's request requires a tool call to fulfill, then "
    "in that same unit you should begin generating a short filler sentence in the "
    "ai_spoken_slot to acknowledge the task, and at the same time begin generating the "
    "tool call content in the ai_non_spoken_slot of that unit."
)
VIDEO_PROMPT = (
    "In the user_video_slot, you receive one frame of the user's video for the current "
    "unit. "
)
VOICE_PROMPT = " Speak using the voice in the following audio."
TOOLS_LIST = (
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n{}\n</tools>\n"
    "\nTool usage guidelines:\n"
    "- You may call zero or more functions. If no function calls are needed, "
    "just answer normally and do not include any <function ... </function>.\n"
    "- When calling a function, return an XML object within <function ... </function> "
    "using:\n"
    '<function name="function-name"><param name="param-name">param-value</param>'
    "</function>\n"
    "- param-value may be multi-line. If it contains <, & or newline characters, "
    'wrap it in a CDATA block: <param name="param-name">'
    "<![CDATA[...multi-line value...]]></param>"
)


@dataclass
class DuplexConfig:
    system_prompt: Optional[str] = None
    # Function definitions in OpenAI format.
    tools: list = field(default_factory=list)
    # Tokens per second for tool calls, which are not spoken.
    tool_tokens_listening: int = 45
    tool_tokens_speaking: int = 25
    # Speak when P(speak | listen or speak) is above this.
    speak_threshold: float = 0.3
    max_tokens_per_second: int = 20
    temperature: float = 0.7
    top_k: int = 100
    top_p: float = 0.8
    repetition_penalty: float = 1.05
    repetition_window: int = 512
    speech: TTSSamplingParams = field(
        default_factory=lambda: TTSSamplingParams(
            top_p=0.7,
            top_k=20,
            repetition_penalty=1.05,
            temperature=0.8,
            min_tokens_to_keep=3,
        )
    )
    # With tools: tell the model that a picture comes with every second. Leave it out if
    # the camera may be off; then the model says that it sees nothing until one comes.
    video: bool = False
    # With more tokens of pictures than this, the oldest quarter goes. A picture has
    # about 66 and as many again for each close-up. 0: all stay.
    picture_tokens: int = 8000


@dataclass
class ToolCall:
    id: str
    name: str = ""
    arguments: dict = field(default_factory=dict)
    error: str = ""  # Not a valid call. The model is told; there is nothing to run.


@dataclass
class DuplexStep:
    """What the model did after one second of sound."""

    speaking: bool
    speak_probability: float
    text: str = ""
    speech_tokens: list = field(default_factory=list)
    turn_start: bool = False
    turn_end: bool = False
    tool_calls: list = field(default_factory=list)


class StreamingMel:
    """Log-mel frames of a live recording, 100 per second plus the overlap."""

    hop, n_fft = 160, 400
    overlap = 2  # Extra frames on each side for the encoder's convolutions.
    window_seconds, slide_seconds = 30, 10

    def __init__(self, feature_extractor):
        self.filters = feature_extractor.mel_filters
        self.window = window_function(self.n_fft, "hann")
        self.reset()

    def reset(self):
        self.pending = np.zeros(FIRST_PADDING, np.float32)
        self.buffer = np.zeros(0, np.float32)
        self.first_frame = 0  # Number of the first frame in the buffer.
        self.emitted = 0

    def __call__(self, second: np.ndarray) -> np.ndarray:
        self.pending = np.concatenate([self.pending, second.astype(np.float32)])
        need = SAMPLE_RATE if self.emitted else FIRST_SAMPLES
        if len(self.pending) < need:
            raise ValueError(f"Live audio needs pieces of {SAMPLE_RATE} samples.")
        self.buffer = np.concatenate([self.buffer, self.pending[:need]])
        self.pending = self.pending[need:]
        if len(self.buffer) >= self.window_seconds * SAMPLE_RATE:
            drop = self.slide_seconds * SAMPLE_RATE
            self.buffer = self.buffer[drop:]
            self.first_frame += drop // self.hop

        mel = spectrogram(
            self.buffer,
            self.window,
            frame_length=self.n_fft,
            hop_length=self.hop,
            power=2.0,
            mel_filters=self.filters,
            log_mel="log10",
        )[:, :-1]
        if len(self.buffer) >= 5 * SAMPLE_RATE:  # Too short before for a peak.
            mel = np.maximum(mel, mel.max() - 8.0)
        mel = (mel + 4.0) / 4.0

        start = max(self.emitted - self.overlap, 0) - self.first_frame
        end = self.emitted + 100 + self.overlap - self.first_frame
        self.emitted += 100
        return mel[:, start:end].astype(np.float32)


class DuplexSession:
    def __init__(self, model, processor, voice=None, config: DuplexConfig = None):
        """voice: 16 kHz mono samples of the voice that the model should speak with."""
        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.config = config or DuplexConfig()
        self.mel = StreamingMel(processor.feature_extractor)

        ids = {
            name: self._id(token)
            for name, token in {
                "unit": "<unit>",
                "unit_end": "</unit>",
                "user": "<user_audio_slot>",
                "user_end": "</user_audio_slot>",
                "reply": "<ai_spoken_slot>",
                "reply_end": "</ai_spoken_slot>",
                "listen": "<|listen|>",
                "speak": "<|speak|>",
                "chunk_eos": "<|chunk_eos|>",
                "chunk_tts_eos": "<|chunk_tts_eos|>",
                "turn_eos": "<|turn_eos|>",
                "tts_pad": "<|tts_pad|>",
            }.items()
        }
        self.ids = ids
        slots = [ids["user"], ids["user_end"], ids["reply"], ids["reply_end"]]
        ids["video"] = self._id("<user_video_slot>")
        ids["video_end"] = self._id("</user_video_slot>")
        slots += [ids["video"], ids["video_end"]]
        # The session places these itself. Inside a reply they are never drawn.
        never_drawn = {ids["listen"], ids["speak"], *slots}
        if self.config.tools:
            never_drawn |= self._prepare_tools()
        self.image_processor = copy.copy(processor.image_processor)
        self.never_drawn = mx.array(sorted(never_drawn))
        self.not_text = mx.array([ids["tts_pad"], ids["chunk_eos"]])
        letters = tuple(string.ascii_letters)
        vocab = self.tokenizer.get_vocab().items()
        self.no_space = mx.array(
            [id for token, id in vocab if token.startswith(letters)]
        )
        self.not_repeated = {
            *ids.values(),
            *slots,
            *(
                self._id(token)
                for token in ("<|tts_bos|>", "<|tts_eos|>", "<|interrupt|>")
            ),
        }
        self.reset(voice)

    def _id(self, token):
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == getattr(
            self.tokenizer, "unk_token_id", None
        ):
            raise ValueError(f"This checkpoint has no {token}: it cannot talk live.")
        return token_id

    def _prepare_tools(self):
        """Returns the control tokens that are never drawn inside a reply."""
        ids = self.ids
        for name, token in {
            "events": "<input_event_slot>",
            "events_end": "</input_event_slot>",
            "event": "<tool_response_event>",
            "event_end": "</tool_response_event>",
            "call_id": "<tool_call_id>",
            "call_id_end": "</tool_call_id>",
            "started": "<|tool_started|>",
            "result": "<tool_response>",
            "result_end": "</tool_response>",
            "silent": "<ai_non_spoken_slot>",
            "silent_end": "</ai_non_spoken_slot>",
            "no_action": "<|no_action|>",
            "silent_eos": "<|non_spoken_eos|>",
            "silent_full": "<|non_spoken_budget_reached|>",
            "call": "<tool_call>",
            "call_end": "</tool_call>",
        }.items():
            ids[name] = self._id(token)
        self.tools = {tool["function"]["name"]: tool for tool in self.config.tools}
        marks = self.tokenizer.get_added_vocab()
        self.marks = re.compile("|".join(map(re.escape, marks)))
        self.not_wire = mx.array(sorted({*marks.values(), *ids.values()}))
        spoken = ("chunk_eos", "chunk_tts_eos", "turn_eos", "tts_pad")
        return {*marks.values(), *ids.values()} - {ids[name] for name in spoken}

    # Language model

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _plain(self, text):
        """Tokens of a text from outside: marks written in it have no effect."""
        text = text.replace("\0", "")
        text = self.marks.sub(lambda mark: f"{mark[0][:-1]}\0{mark[0][-1]}", text)
        return [token for part in text.split("\0") for token in self._encode(part)]

    def _embed(self, token_ids):
        return self.model.language_model.model.embed_tokens(mx.array(token_ids)[None])

    def _feed(self, *parts):
        """Append to the conversation; returns the last hidden state.

        Each part is its embeddings, or those and where they lie, counted from here:
        for a picture. In sound and text the three rotary axes run together.
        """
        embeds, places = [], []
        for part in parts:
            part, where = part if isinstance(part, tuple) else (part, None)
            if where is None:
                where = np.broadcast_to(np.arange(part.shape[1]), (3, part.shape[1]))
            embeds.append(part)
            places.append(where + self.position)
            self.position = int(places[-1].max()) + 1
        # All in one pass: in a long conversation every pass takes its time.
        embeds = mx.concatenate(embeds, axis=1)
        out = self.model.language_model(
            mx.zeros((1, embeds.shape[1]), mx.int32),
            inputs_embeds=embeds,
            position_ids=mx.array(np.concatenate(places, axis=1))[:, None],
            cache=self.cache,
            return_hidden=True,
            skip_logits=True,
        )
        return out.hidden_states[-1][:, -1:]

    def _logits(self, hidden):
        return self.model.language_model.lm_head(hidden)[0, -1].astype(mx.float32)

    def _draw(self, logits, can_wait=False, new_word=False):
        """The next text token. The end of a second is drawn from all tokens first.

        can_wait: a second without words is possible, for example until a tool answers.
        new_word: the second before ended with a whole word. With tools and pictures
        the model sometimes leaves out the space here and then goes on doing so, in
        OpenBMB's own engine too when that has the same opening text.
        """
        settings = self.config
        logits[self.never_drawn] = -mx.inf
        drawn = mx.random.categorical(logits).item()
        if can_wait and drawn in (self.ids["tts_pad"], self.ids["chunk_eos"]):
            return self.ids["tts_pad"]
        if drawn == self.ids["chunk_eos"]:
            return drawn
        logits[self.not_text] = -mx.inf
        if new_word:
            logits[self.no_space] = -mx.inf
        recent = sorted(set(self.said[-settings.repetition_window :]))
        if settings.repetition_penalty != 1 and recent:
            recent = mx.array(recent)
            seen, penalty = logits[recent], settings.repetition_penalty
            logits[recent] = mx.where(seen > 0, seen / penalty, seen * penalty)
        if settings.temperature == 0:
            token = mx.argmax(logits).item()
        else:
            logits = apply_top_k(logits[None] / settings.temperature, settings.top_k)
            logits = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            token = mx.random.categorical(apply_top_p(logits, settings.top_p)).item()
        if token not in self.not_repeated:
            self.said.append(token)
        return token

    # Session

    def reset(self, voice=None):
        self.cache = self.model.language_model.make_cache()
        self.position = 0
        self.pictures = []  # Where they lie in the cache, start and end.
        self.said = []
        self.in_turn = self.cut = self.hushed = self.whole_word = False
        self.speech_cache = None
        self.mel.reset()
        self.hearing_cache = None
        self.calls, self.events = 0, []  # Events: (call, result or None for a start).
        self.running = {}  # Call id: what was called.
        self.seconds, self.answered = 0, {}  # What was called: second of its answer.
        self.wire = None  # The tokens of a tool call that is being written.
        self.silent_open = False

        prompt, end = self.config.system_prompt, self._encode("<|im_end|>")
        if self.config.tools:
            voice_prompt = VOICE_PROMPT + "<|audio_start|>" if voice is not None else ""
            start = TOOLS_PROMPT
            if self.config.video:
                start = start.replace(
                    "In the user_audio", VIDEO_PROMPT + "In the user_audio", 1
                )
            start += voice_prompt
            tools = json.dumps(self.config.tools, ensure_ascii=False)
            prompt = f"{prompt}\n" if prompt else ""
            end = self._plain(prompt + TOOLS_LIST.format(tools)) + end
        else:
            start = prompt or "Streaming Omni Conversation."
            start += "\n<|audio_start|>" if voice is not None else ""
        self._feed(self._embed(self._encode("<|im_start|>system\n" + start)))
        if voice is not None:
            features, lengths, _ = self.processor._audio_inputs([[voice]])
            [parts] = self.model.get_audio_embedding(mx.array(features), lengths)
            self._feed(mx.concatenate(list(parts))[None])
            end = self._encode("<|audio_end|>") + end
        mx.eval(self._feed(self._embed(end)))

    def interrupt(self):
        """End the spoken turn, for example from a stop button. The model is then
        quiet until it hears someone. Cutting in by voice needs no call."""
        self.cut = self.in_turn

    def tool_result(self, call_id: str, result):
        """The answer to a tool call: a text, or anything that JSON can hold."""
        if call_id not in self.running:
            raise ValueError(f"No tool call is waiting for a result: {call_id}")
        self.answered[self.running.pop(call_id)] = self.seconds
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False)
        self.events.append((call_id, result))

    def _take_events(self):
        """The tool calls that started or were answered since the last second."""
        ids, events, self.events = self.ids, self.events, []
        if not events:
            return []
        tokens = [ids["events"]]
        for call_id, result in sorted(events, key=lambda event: event[1] is not None):
            tokens += [ids["event"], ids["call_id"], *self._plain(call_id)]
            tokens.append(ids["call_id_end"])
            if result is None:
                tokens.append(ids["started"])
            else:
                tokens += [ids["result"], *self._plain(result), ids["result_end"]]
            tokens.append(ids["event_end"])
        return [*tokens, ids["events_end"]]

    def _call_tools(self, tokens, step):
        """The silent part of a second. A long call goes on in the next one."""
        ids, settings = self.ids, self.config
        hidden = self._feed(self._embed([*tokens, ids["silent"]]))
        before = None  # The conversation before a call that began in this second.
        limit = settings.tool_tokens_listening
        if step.speaking:
            limit = settings.tool_tokens_speaking
        for used in range(limit):
            logits = self._logits(hidden)
            if self.wire is None:
                done = "silent_eos" if used or self.silent_open else "no_action"
                self.silent_open = False
                if (logits[ids["call"]] <= logits[ids[done]]).item():
                    return [ids[done], ids["silent_end"]]
                token, self.wire = ids["call"], []
                before = done, self._mark()
            else:
                end = logits[ids["call_end"]]
                logits[self.not_wire] = -mx.inf
                if self.wire:  # A call is never empty.
                    logits[ids["call_end"]] = end
                token = mx.argmax(logits).item()
                if token == ids["call_end"]:
                    call, self.wire = self._read_call(self.wire), None
                    if self._made_again(call):
                        # Once the model has written a call twice, it goes on and on.
                        # Take the second one back, so that it never reads it.
                        if before:
                            done, mark = before
                            self._back_to(mark)
                            return [ids[done], ids["silent_end"]]
                        call.error = "The same call was made just now."
                    step.tool_calls.append(self._start_call(call))
                else:
                    self.wire.append(token)
            hidden = self._feed(self._embed([token]))
        self.silent_open = self.wire is None
        return [ids["silent_full"], ids["silent_end"]]

    def _forget_pictures(self):
        """Take the oldest pictures out: every pass reads all that is kept.

        The places of everything else stay as they are, and the linear layers keep what
        they made of the pictures.
        """
        limit = self.config.picture_tokens
        size = sum(end - start for start, end in self.pictures)
        if not limit or size <= limit:
            return
        gone = []
        while size > limit * 3 // 4:  # Several at once, because this takes a moment.
            gone.append(self.pictures.pop(0))
            size -= gone[-1][1] - gone[-1][0]
        starts = [0, *(end for _, end in gone)]
        for layer in self.cache:
            if isinstance(layer, KVCache):
                kept = list(zip(starts, [*(start for start, _ in gone), layer.offset]))
                layer.state = [
                    mx.concatenate([part[..., a:b, :] for a, b in kept], axis=2)
                    for part in layer.state
                ]
                mx.eval(layer.state)
        shift = sum(end - start for start, end in gone)
        self.pictures = [(start - shift, end - shift) for start, end in self.pictures]

    def _mark(self):
        """The place in the conversation, to come back to."""
        states = [
            layer.offset if isinstance(layer, KVCache) else list(layer.cache)
            for layer in self.cache
        ]
        return self.position, states

    def _back_to(self, mark):
        self.position, states = mark
        for layer, state in zip(self.cache, states):
            if isinstance(layer, KVCache):
                layer.trim(layer.offset - state)
            else:
                layer.cache = state

    def _read_call(self, wire):
        call = ToolCall("")
        try:
            parsed = parse_tool_call(self.tokenizer.decode(wire), self.config.tools)
            call.name, call.arguments = parsed["name"], parsed["arguments"]
            if call.name not in self.tools:
                raise ValueError(f"There is no tool {call.name!r}.")
            parameters = self.tools[call.name]["function"].get("parameters") or {}
            missing = set(parameters.get("required") or []) - set(call.arguments)
            if missing:
                raise ValueError(f"Missing: {', '.join(sorted(missing))}.")
        except ValueError as error:
            call.error = str(error)
        return call

    def _made_again(self, call):
        """Whether the same call still runs or was answered a moment ago."""
        same = json.dumps([call.name, call.arguments], sort_keys=True)
        when = self.answered.get(same, -SAME_CALL_SECONDS)
        return same in self.running.values() or self.seconds < when + SAME_CALL_SECONDS

    def _start_call(self, call):
        self.calls += 1
        call.id = f"fc_call_{self.calls:06d}"
        self.events.append((call.id, None))
        same = json.dumps([call.name, call.arguments], sort_keys=True)
        if call.error:
            self.events.append((call.id, f"The call failed. {call.error}"))
            self.answered[same] = self.seconds
        else:
            self.running[call.id] = same
        return call

    def _finish(self, tokens, step):
        """Close the second. Its last token is not needed before the next one."""
        tokens = [*tokens, self.ids["reply_end"]]
        if self.config.tools:
            tokens = self._call_tools(tokens, step)
        mx.async_eval(self._feed(self._embed([*tokens, self.ids["unit_end"]])))
        return step

    def _see(self, picture, max_slices):
        """One picture in its own slot. All of its parts share one place in time."""
        self.image_processor.max_slice_nums = max_slices
        pictures = self.image_processor([[picture]])
        sizes, [grid] = pictures["tgt_sizes"][0], pictures["grids"][0]
        factor = 16 if self.model.config.downsample_mode == "16x" else 4
        tokens = self.processor._build_placeholder_ids_for_image(
            sizes, grid, 0, factor, include_image_id=False
        )
        tokens = np.array([self.ids["video"], *tokens, self.ids["video_end"]])
        seen = tokens == self.model.config.image_token_id
        [parts] = self.model.get_vision_embedding(pictures["pixel_values"], [sizes])
        embeds = self._embed(tokens)
        parts = parts.reshape(-1, parts.shape[-1]).astype(embeds.dtype)
        embeds[0, mx.array(np.flatnonzero(seen))] = parts
        places, _ = CanvasRoPE(self.model.config).get_rope_index(
            tokens[None], mm_token_type_ids=seen[None].astype(int), target_sizes=sizes
        )
        return embeds, places[:, 0]

    def _hear(self, second):
        first = self.mel.emitted == 0
        mel = mx.array(self.mel(second))[None]
        cache, tower = self.hearing_cache, self.model.audio_tower
        room = tower.config.max_source_positions
        if cache is None or cache[0].offset + mel.shape[-1] // 2 >= room:
            cache = self.hearing_cache = [KVCache() for _ in tower.layers]
        dtype = tower.conv1.weight.dtype
        states = tower.stream(mel.astype(dtype), cache, 0 if first else 1, 1)
        states = self.model.audio_projection_layer(states)
        pool = self.model.config.audio_pool_step
        return states.reshape(1, -1, pool, states.shape[-1]).mean(axis=2)

    def step(
        self, second: np.ndarray, on_speech=None, picture=None, max_slices=1
    ) -> DuplexStep:
        """Give the model one second of 16 kHz sound and take its reaction.

        on_speech: called with the words and speech tokens before tool calls are
        written, so that they can be heard without waiting for those.
        picture: what the camera sees in this second, a PIL image or an array.
        max_slices: above 1, the model also gets up to so many close-ups of it, for
        small print.
        """
        ids = self.ids
        self.seconds += 1
        parts = [self._embed([ids["unit"]])]
        if picture is not None:
            self._forget_pictures()
            parts.append(self._see(picture, max_slices))
            full = next(layer for layer in self.cache if isinstance(layer, KVCache))
            seen = full.offset + 1  # After the start of the second.
            seen = seen, seen + parts[-1][0].shape[1]
        parts += [self._embed([ids["user"]]), self._hear(second)]
        start = [ids["user_end"], *self._take_events(), ids["reply"]]
        logits = self._logits(self._feed(*parts, self._embed(start)))
        if picture is not None:
            self.pictures.append(seen)
        pair = mx.softmax(logits[mx.array([ids["listen"], ids["speak"]])])
        probability = pair[1].item()
        if self.cut:
            # The model is told that it finished, or it would pick the turn up again.
            ended = [ids["speak"], ids["turn_eos"], ids["chunk_eos"]]
            self.in_turn = self.cut = False
            self.hushed = True
            self.speech_cache = None
            return self._finish(ended, DuplexStep(False, probability, turn_end=True))

        # Within a turn the model does not go back to listening by itself.
        speaking = self.in_turn or probability > self.config.speak_threshold
        if self.hushed:
            self.hushed = speaking  # Until it wants to listen by itself.
            speaking = False
        result = DuplexStep(speaking, probability, turn_start=not self.in_turn)
        result.turn_start &= speaking

        if not speaking:
            return self._finish([ids["listen"]], result)

        can_wait = bool(self.config.tools) and self.in_turn
        self.whole_word &= self.in_turn
        new_word = self.whole_word
        self.in_turn = True
        hidden = self._feed(self._embed([ids["speak"]]))
        tokens, states = [], []
        last = ids["chunk_eos"]
        for _ in range(self.config.max_tokens_per_second - 2):
            first = not tokens
            token = self._draw(
                self._logits(hidden), can_wait and first, new_word and first
            )
            if token in (ids["chunk_eos"], ids["chunk_tts_eos"]):
                last = token
                break
            hidden = self._feed(self._embed([token]))
            tokens.append(token)
            states.append(hidden)
            result.turn_end = token == ids["turn_eos"]
            if token == ids["tts_pad"]:
                break
        result.text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        if result.text:
            self.whole_word = result.text[-1] in string.ascii_letters + ",.!?;:"
        self.in_turn = not result.turn_end
        if self.model.tts is not None:
            result.speech_tokens = self._speak(tokens, states, result.turn_end)
        if on_speech is not None:
            on_speech(result)
        return self._finish([last], result)

    def _speak(self, tokens, states, turn_end):
        """Speech tokens for these words; the turn's earlier ones are in the cache."""
        tts = self.model.tts
        table = tts.config.num_text_tokens
        marks = [tts.config.text_eos_token_id] if turn_end else []
        embeds = tts.emb_text(mx.array([[*marks, tts.audio_bos_token_id]]))
        if tokens:
            if max(tokens) >= table:
                raise ValueError("A control token reached the speech model.")
            words = tts.projector_semantic(mx.concatenate(states, axis=1))
            norm = mx.linalg.norm(words.astype(mx.float32), axis=-1, keepdims=True)
            words = (words / mx.maximum(norm, 1e-12)).astype(embeds.dtype)
            words = words + tts.emb_text(mx.array([tokens]))
            embeds = mx.concatenate([words, embeds], axis=1)
        first = self.speech_cache is None
        if first:
            self.speech_cache = [KVCache() for _ in tts.model.layers]
        # One more than needed: the last one drawn is not in the cache.
        draws = SPEECH_TOKENS_PER_SECOND + 1
        out = tts.generate(
            embeds,
            min_new_token=0 if first or turn_end else draws,
            max_new_token=draws,
            sampling_params=self.config.speech,
            cache=self.speech_cache,
        )
        if turn_end:
            self.speech_cache = None
        return out.new_ids[0, :SPEECH_TOKENS_PER_SECOND, 0].tolist()
