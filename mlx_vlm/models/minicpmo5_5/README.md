# MiniCPM-o 5.5

[openbmb/MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) takes text, images and audio, and answers with text or speech. The language model is
a 35B mixture of experts with 3B active (Qwen3.5-MoE family). Vision is that of MiniCPM-V 4.7; audio and speech come from MiniCPM-o 4.5.

The processor is ported in-tree, so `--trust-remote-code` is not required.

It works one turn at a time, or live: it listens while it speaks (see the end). A live conversation can have a camera.

## Convert

```sh
mlx_vlm.convert --hf-path openbmb/MiniCPM-o-5_5 --mlx-path MiniCPM-o-5_5-4bit -q --q-bits 4
```

## Images and audio

```sh
mlx_vlm.generate --model MiniCPM-o-5_5-4bit --image photo.jpg --prompt "What is in this picture?" --max-tokens 200
mlx_vlm.generate --model MiniCPM-o-5_5-4bit --audio question.wav --prompt "Write down exactly what is said." --max-tokens 200
```

## Speech output

Needs `mlx-audio>=0.4.8`. The reference recording sets the voice.

```python
from mlx_vlm import load
from mlx_vlm.generate import generate_audio
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("MiniCPM-o-5_5-4bit")
prompt = apply_chat_template(processor, model.config, "In one sentence: why do cats purr?", use_tts_template=True)
result = generate_audio(model, processor, prompt, ref_audio_path="voice.wav", output_audio_path="answer.wav", max_tokens=200)
print(result.text)
```

## Live conversation

`DuplexSession` takes one second of sound at a time and decides by itself when to speak and when to stop.

```python
from mlx_vlm.models.minicpmo5_5.duplex import DuplexConfig, DuplexSession

session = DuplexSession(model, processor, voice=voice)  # A recording: 16 kHz, mono, float32.
for second in microphone:  # 16,000 samples each.
    step = session.step(second)
    if step.speaking:
        print(step.text, step.speech_tokens)
```

A picture can come with each second, for example the newest frame of a camera. `max_slices` adds close-ups, for small print; each one takes time.

```python
step = session.step(second, picture=picture)  # A PIL image or an array.
step = session.step(second, picture=screenshot, max_slices=4)
```

Every pass reads all that is kept, so the oldest pictures go when they are more than `DuplexConfig.picture_tokens` (8000; a picture has about 66 tokens and as many again for each close-up). Words and sound stay.

The camera can go on and off during the conversation. After the last picture, send a black one: otherwise the model goes on talking about what it saw.

It can call tools while it talks. Give it function definitions in OpenAI format and hand each result back when it is ready; the conversation goes on in the meantime. The same call is not made again while it runs, or in the five seconds after its answer.

```python
session = DuplexSession(model, processor, voice, DuplexConfig(tools=tools))
for second in microphone:
    step = session.step(second)
    for call in step.tool_calls:
        if not call.error:  # Otherwise the model already knows.
            start_tool(call.id, call.name, call.arguments)
    for call_id, result in finished_tools():
        session.tool_result(call_id, result)
```

A second in which it writes a call takes longer. `session.step(second, on_speech=play)` hands over the speech before that.

It returns text and speech tokens. Turning the tokens into sound while it speaks needs a streaming vocoder, which is not part of mlx-vlm.
