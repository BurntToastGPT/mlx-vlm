"""Live conversation with MiniCPM-o 5.5: it listens while it speaks.

The session takes one second of sound at a time. After each second the model
decides to listen or to speak; when it speaks, it returns the words and the speech
tokens for about one second. Turning speech tokens into sound is a separate step.
"""

from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np
from transformers.audio_utils import spectrogram, window_function

from ...sample_utils import apply_top_k, apply_top_p
from ..cache import KVCache
from ..minicpmo.tts import TTSSamplingParams

SAMPLE_RATE = 16000
FIRST_SAMPLES = 16480  # The first piece is 30 ms longer: the convolutions look ahead.
FIRST_PADDING = 560  # Silence in front of it, so that one second is enough.
SPEECH_TOKENS_PER_SECOND = 25


@dataclass
class DuplexConfig:
    system_prompt: str = "Streaming Omni Conversation."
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


@dataclass
class DuplexStep:
    """What the model did after one second of sound."""

    speaking: bool
    speak_probability: float
    text: str = ""
    speech_tokens: list = field(default_factory=list)
    turn_start: bool = False
    turn_end: bool = False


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
        slots += [self._id("<user_video_slot>"), self._id("</user_video_slot>")]
        # The session places these itself. Inside a reply they are never drawn.
        self.never_drawn = mx.array([ids["listen"], ids["speak"], *slots])
        self.not_text = mx.array([ids["tts_pad"], ids["chunk_eos"]])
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

    # Language model

    def _embed(self, token_ids):
        return self.model.language_model.model.embed_tokens(mx.array(token_ids)[None])

    def _feed(self, embeds):
        """Append to the conversation; returns the last hidden state."""
        length = embeds.shape[1]
        # Sound and text only: the three rotary axes run together.
        positions = mx.arange(self.position, self.position + length)
        out = self.model.language_model(
            mx.zeros((1, length), mx.int32),
            inputs_embeds=embeds,
            position_ids=mx.broadcast_to(positions, (3, 1, length)),
            cache=self.cache,
            return_hidden=True,
            skip_logits=True,
        )
        self.position += length
        return out.hidden_states[-1][:, -1:]

    def _logits(self, hidden):
        return self.model.language_model.lm_head(hidden)[0, -1].astype(mx.float32)

    def _draw(self, logits):
        """The next text token. The end of a second is drawn from all tokens first."""
        settings = self.config
        logits[self.never_drawn] = -mx.inf
        if mx.random.categorical(logits).item() == self.ids["chunk_eos"]:
            return self.ids["chunk_eos"]
        logits[self.not_text] = -mx.inf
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
        self.said = []
        self.in_turn = self.cut = self.hushed = False
        self.speech_cache = None
        self.mel.reset()
        self.hearing_cache = None

        start = "<|im_start|>system\n" + self.config.system_prompt
        end = "<|im_end|>"
        if voice is not None:
            start, end = start + "\n<|audio_start|>", "<|audio_end|>" + end
        encode = lambda text: self.tokenizer.encode(text, add_special_tokens=False)
        self._feed(self._embed(encode(start)))
        if voice is not None:
            features, lengths, _ = self.processor._audio_inputs([[voice]])
            [parts] = self.model.get_audio_embedding(mx.array(features), lengths)
            self._feed(mx.concatenate(list(parts))[None])
        mx.eval(self._feed(self._embed(encode(end))))

    def interrupt(self):
        """End the spoken turn, for example from a stop button. The model is then
        quiet until it hears someone. Cutting in by voice needs no call."""
        self.cut = self.in_turn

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

    def step(self, second: np.ndarray) -> DuplexStep:
        """Give the model one second of 16 kHz sound and take its reaction."""
        ids = self.ids
        self._feed(self._embed([ids["unit"], ids["user"]]))
        self._feed(self._hear(second))
        logits = self._logits(self._feed(self._embed([ids["user_end"], ids["reply"]])))
        pair = mx.softmax(logits[mx.array([ids["listen"], ids["speak"]])])
        probability = pair[1].item()
        closing = [ids["reply_end"], ids["unit_end"]]
        if self.cut:
            # The model is told that it finished, or it would pick the turn up again.
            ended = [ids["speak"], ids["turn_eos"], ids["chunk_eos"]]
            mx.async_eval(self._feed(self._embed([*ended, *closing])))
            self.in_turn = self.cut = False
            self.hushed = True
            self.speech_cache = None
            return DuplexStep(False, probability, turn_end=True)

        # Within a turn the model does not go back to listening by itself.
        speaking = self.in_turn or probability > self.config.speak_threshold
        if self.hushed:
            self.hushed = speaking  # Until it wants to listen by itself.
            speaking = False
        result = DuplexStep(speaking, probability, turn_start=not self.in_turn)
        result.turn_start &= speaking

        if not speaking:
            mx.async_eval(self._feed(self._embed([ids["listen"], *closing])))
            return result

        self.in_turn = True
        hidden = self._feed(self._embed([ids["speak"]]))
        tokens, states = [], []
        last = ids["chunk_eos"]
        for _ in range(self.config.max_tokens_per_second - 2):
            token = self._draw(self._logits(hidden))
            if token in (ids["chunk_eos"], ids["chunk_tts_eos"]):
                last = token
                break
            hidden = self._feed(self._embed([token]))
            tokens.append(token)
            states.append(hidden)
            result.turn_end = token == ids["turn_eos"]
        mx.async_eval(self._feed(self._embed([last, *closing])))
        result.text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        self.in_turn = not result.turn_end
        if self.model.tts is not None:
            result.speech_tokens = self._speak(tokens, states, result.turn_end)
        return result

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
