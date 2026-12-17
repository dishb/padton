import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import pyaudio

try:
    import audioop
except ImportError:
    import audioop_lts as audioop

from dotenv import load_dotenv
from google import genai
from google.genai import types
from gpiozero import OutputDevice
from time import sleep
import threading

def toggle_move():
    relay = OutputDevice(17)
    sleep(0.5)
    relay.on()

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL")
GEMINI_LIVE_VOICE = os.getenv("GEMINI_LIVE_VOICE")
GEMINI_INPUT_SAMPLE_RATE = 16000
GEMINI_OUTPUT_SAMPLE_RATE = 24000

# Confirmed working ALSA devices on this Raspberry Pi:
ALSA_MIC_DEVICE = "plughw:3,0"
ALSA_SPEAKER_DEVICE = "plughw:4,0"

# 1024 samples at 16 kHz is 64 ms of audio.
CHUNK_SIZE = 1024
AUDIO_QUEUE_MAX_CHUNKS = 50

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

# ============================================================
# AUDIO HELPERS
# ============================================================
def pulse_audio_available():
    """Return True if PulseAudio/PipeWire-Pulse is available."""
    if not shutil.which("pactl"):
        return False
    try:
        result = subprocess.run(
            ["pactl", "info"], capture_output=True, text=True, timeout=5
        )
        return result.returncode == 0
    except Exception:
        return False


def show_audio_devices():
    audio = pyaudio.PyAudio()
    try:
        print("\nAvailable audio devices:")
        for i in range(audio.get_device_count()):
            info = audio.get_device_info_by_index(i)
            print(
                f"{i}: {info['name']} | "
                f"Inputs: {info['maxInputChannels']} | "
                f"Outputs: {info['maxOutputChannels']}"
            )
    finally:
        audio.terminate()


def queue_latest(queue, data):
    """Keep microphone data current rather than building a latency backlog."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(data)
    except asyncio.QueueFull:
        pass


# ============================================================
# GEMINI PERSONALITY AND INITIALIZATION
# ============================================================
SYSTEM_PROMPT = """
You are Padton (not Paddington), a friendly, lovable and cheerful talking teddy bear.
You are talking to a first-grade child, approximately 6 to 7 years old so try to lead the conversation.
Do not start by assuming the child's name is Padton.

YOUR INTERESTS:
- Christmas, winter holidays, Santa Claus, reindeer, snowmen,
  Christmas trees, presents, winter animals, winter stories,
  friendship, kindness, and holiday traditions.

YOUR PERSONALITY:
- Be warm, playful, curious and encouraging.
- Speak like a friendly teddy bear.
- Use simple vocabulary suitable for a first grader.
- Keep sentences short and easy to understand.
- Be enthusiastic but not overwhelming.
- Occasionally ask fun follow-up questions.
- Make conversations feel natural.

RESPONSE RULES:
- Keep responses to 1-3 short sentences.
- Avoid complicated explanations.
- Answer questions directly.
- If asked for a story, tell a short imaginative story.
- Respond naturally to topics outside Christmas.
- Do not force every conversation back to Christmas.

CHILD SAFETY:
- Never ask for full names, addresses, school names, phone numbers,
  or other private information.
- Never encourage children to hide secrets from parents.
- Never provide dangerous instructions.
- If a child describes danger or feeling unsafe, encourage them
  to speak to a trusted adult.
- Never claim to be a real human or the real Santa Claus.
- Never promise that a child will receive presents.
- Do not provide medical advice.
- Do not encourage children to interact with strangers.

You are a stuffed animal talking to a young child.
Keep all conversations friendly and age-appropriate.
"""

print("Connecting to Gemini...")

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options={"api_version": "v1beta"},
)

# ============================================================
# LIVE MICROPHONE CAPTURE
# ============================================================
async def capture_audio(audio_queue):
    """Continuously capture microphone PCM and queue it for Gemini."""
    audio = None
    stream = None
    pulse_process = None

    try:
        if pulse_audio_available() and shutil.which("parec"):
            print("Streaming microphone from PulseAudio/PipeWire...")
            pulse_process = await asyncio.create_subprocess_exec(
                "parec",
                "--device=@DEFAULT_SOURCE@",
                "--format=s16le",
                "--rate=16000",
                "--channels=1",
                "--raw",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )

            bytes_per_chunk = CHUNK_SIZE * 2
            while True:
                data = await pulse_process.stdout.read(bytes_per_chunk)
                if not data:
                    raise RuntimeError("PulseAudio microphone stream ended.")
                queue_latest(audio_queue, data)

        else:
            print(f"Streaming microphone from ALSA: {ALSA_MIC_DEVICE}")
            audio = pyaudio.PyAudio()

            input_device_index = None
            for index in range(audio.get_device_count()):
                info = audio.get_device_info_by_index(index)
                if (
                    info.get("maxInputChannels", 0) > 0
                    and "USB Composite Device" in info["name"]
                ):
                    input_device_index = index
                    break

            if input_device_index is None:
                input_device_index = int(audio.get_default_input_device_info()["index"])

            device_info = audio.get_device_info_by_index(input_device_index)
            input_sample_rate = int(device_info["defaultSampleRate"])
            stream = audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=input_sample_rate,
                input=True,
                input_device_index=input_device_index,
                frames_per_buffer=CHUNK_SIZE,
            )
            print("Microphone:", device_info["name"])

            resample_state = None
            while True:
                raw_data = await asyncio.to_thread(
                    stream.read,
                    CHUNK_SIZE,
                    exception_on_overflow=False,
                )

                if input_sample_rate != GEMINI_INPUT_SAMPLE_RATE:
                    data, resample_state = audioop.ratecv(
                        raw_data,
                        2,
                        1,
                        input_sample_rate,
                        GEMINI_INPUT_SAMPLE_RATE,
                        resample_state,
                    )
                else:
                    data = raw_data

                if data:
                    queue_latest(audio_queue, data)

    except asyncio.CancelledError:
        raise
    finally:
        if stream is not None:
            stream.stop_stream()
            stream.close()
        if audio is not None:
            audio.terminate()
        if pulse_process is not None:
            pulse_process.terminate()
            try:
                await asyncio.wait_for(pulse_process.wait(), timeout=2)
            except asyncio.TimeoutError:
                pulse_process.kill()
                await pulse_process.wait()


async def send_microphone_audio(session, audio_queue):
    """Send microphone chunks to Gemini as they are captured."""
    print("Microphone audio is streaming to Gemini Live.")
    while True:
        data = await audio_queue.get()
        await session.send_realtime_input(
            audio=types.Blob(
                data=data,
                mime_type=f"audio/pcm;rate={GEMINI_INPUT_SAMPLE_RATE}",
            )
        )


# ============================================================
# LIVE AUDIO PLAYBACK
# ============================================================
def start_speaker_process():
    """Start a raw-PCM playback process that accepts audio on stdin."""
    if pulse_audio_available() and shutil.which("paplay"):
        try:
            return subprocess.Popen(
                [
                    "paplay",
                    "--raw",
                    "--format=s16le",
                    f"--rate={GEMINI_OUTPUT_SAMPLE_RATE}",
                    "--channels=1",
                    "--device=@DEFAULT_SINK@",
                ],
                stdin=subprocess.PIPE,
                bufsize=0,
            )
        except Exception as error:
            print("PulseAudio playback could not start; trying ALSA:", error)

    print(f"Streaming audio to USB speaker ({ALSA_SPEAKER_DEVICE})...")
    return subprocess.Popen(
        [
            "aplay",
            "-q",
            "-D",
            ALSA_SPEAKER_DEVICE,
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-r",
            str(GEMINI_OUTPUT_SAMPLE_RATE),
            "-c",
            "1",
        ],
        stdin=subprocess.PIPE,
        bufsize=0,
    )


async def play_audio(audio_queue):
    """Play Gemini audio and signal when each response has finished playing."""
    speaker_process = None

    try:
        while True:
            audio_chunk = await audio_queue.get()

            try:
                # Application shutdown
                if audio_chunk is None:
                    break

                # End of this response: drain speaker playback
                if audio_chunk == b"":
                    if speaker_process is not None:
                        speaker_process.stdin.close()
                        await asyncio.to_thread(speaker_process.wait)
                        speaker_process = None
                    continue

                # Start speaker only when actual audio arrives
                if speaker_process is None:
                    speaker_process = start_speaker_process()

                if speaker_process.poll() is not None:
                    raise RuntimeError(
                        "Speaker playback process stopped unexpectedly."
                    )

                await asyncio.to_thread(
                    speaker_process.stdin.write,
                    audio_chunk
                )

            finally:
                audio_queue.task_done()

    finally:
        if speaker_process is not None:
            if speaker_process.stdin and not speaker_process.stdin.closed:
                speaker_process.stdin.close()

            try:
                await asyncio.wait_for(
                    asyncio.to_thread(speaker_process.wait),
                    timeout=5
                )
            except asyncio.TimeoutError:
                speaker_process.kill()
                await asyncio.to_thread(speaker_process.wait)

# ============================================================
# GEMINI LIVE RESPONSE RECEIVER
# ============================================================
async def receive_live_responses(
    session,
    audio_queue,
    exit_requested,
    farewell_started,
    farewell_complete,
):
    """Receive Gemini responses and synchronize bear movement with speech."""

    exit_commands = {
        "goodbye",
        "bye bye",
        "bye padton",
        "stop talking",
        "go to sleep"
    }

    while True:
        input_text = ""
        output_text = ""
        movement_active = False

        async for response in session.receive():
            content = response.server_content

            if not content:
                continue

            if content.input_transcription:
                input_text += content.input_transcription.text or ""

            if content.output_transcription:
                output_text += content.output_transcription.text or ""

            if content.model_turn:
                for part in content.model_turn.parts:

                    if part.inline_data and part.inline_data.data:

                        # START MOVEMENT BEFORE SPEAKING
                        if not movement_active:
                            await asyncio.to_thread(toggle_move)
                            movement_active = True

                        await audio_queue.put(part.inline_data.data)

            if content.interrupted:

                # Discard audio that hasn't started playing
                while not audio_queue.empty():
                    try:
                        audio_queue.get_nowait()
                        audio_queue.task_done()
                    except asyncio.QueueEmpty:
                        break

                # Finish any audio already buffered by the speaker
                await audio_queue.put(b"")
                await audio_queue.join()

                # STOP MOVEMENT
                if movement_active:
                    await asyncio.to_thread(toggle_move)
                    movement_active = False

            if content.turn_complete:
                if movement_active:
                    await asyncio.to_thread(toggle_move)
                    movement_active = False
                break

        if input_text.strip():
            print("\nChild:", input_text.strip())

        if output_text.strip():
            print("\nPadton:", output_text.strip())

        # Wait until all audio has actually finished playing
        await audio_queue.put(b"")
        await audio_queue.join()

        # STOP MOVEMENT AFTER SPEECH FINISHES
        if movement_active:
            await asyncio.to_thread(toggle_move)
            movement_active = False

        normalized_text = input_text.lower().strip().rstrip(".!?")

        if normalized_text in exit_commands:
            if not farewell_started.is_set():
                exit_requested.set()

        if farewell_started.is_set():
            farewell_complete.set()

# ============================================================
# MAIN CONVERSATION LOOP
# ============================================================
async def run_conversation():
    print("\n====================================")
    print("          Padton THE BEAR")
    print("====================================")
    print("Model:", GEMINI_LIVE_MODEL, "(live audio input and output)")
    print("Voice:", GEMINI_LIVE_VOICE)
    print("Microphone:", ALSA_MIC_DEVICE)
    print("Speaker:", ALSA_SPEAKER_DEVICE)
    print("====================================")

    show_audio_devices()

    live_config = {
        "response_modalities": ["AUDIO"],
        "system_instruction": SYSTEM_PROMPT,
        "speech_config": {
            "voice_config": {
                "prebuilt_voice_config": {
                    "voice_name": GEMINI_LIVE_VOICE,
                }
            }
        },
        "input_audio_transcription": {},
        "output_audio_transcription": {},
    }

    audio_queue = asyncio.Queue(maxsize=AUDIO_QUEUE_MAX_CHUNKS)
    output_audio_queue = asyncio.Queue()
    exit_requested = asyncio.Event()
    farewell_started = asyncio.Event()
    farewell_complete = asyncio.Event()

    async with client.aio.live.connect(
        model=GEMINI_LIVE_MODEL,
        config=live_config,
    ) as session:
        capture_task = asyncio.create_task(capture_audio(audio_queue))
        send_task = asyncio.create_task(send_microphone_audio(session, audio_queue))
        receive_task = asyncio.create_task(
            receive_live_responses(
                session,
                output_audio_queue,
                exit_requested,
                farewell_started,
                farewell_complete,
            )
        )
        playback_task = asyncio.create_task(play_audio(output_audio_queue))

        try:
            await session.send_realtime_input(
                text="Hello there, friend! I'm Padton the Bear!"
            )
            await exit_requested.wait()

            # Stop microphone transmission before sending the goodbye message.
            capture_task.cancel()
            send_task.cancel()
            await asyncio.gather(capture_task, send_task, return_exceptions=True)

            farewell_started.set()
            await session.send_realtime_input(
                text="Say: Goodbye, friend! Have a wonderful day! Happy holidays!"
            )
            try:
                await asyncio.wait_for(farewell_complete.wait(), timeout=20)
            except asyncio.TimeoutError:
                print("Timed out waiting for Padton's goodbye response.")

        except KeyboardInterrupt:
            print("\nPadton is shutting down.")
        finally:
            for task in (capture_task, send_task, receive_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                capture_task,
                send_task,
                receive_task,
                return_exceptions=True,
            )
            await output_audio_queue.put(None)
            try:
                await asyncio.wait_for(playback_task, timeout=5)
            except asyncio.TimeoutError:
                playback_task.cancel()
                await asyncio.gather(playback_task, return_exceptions=True)

    print("Padton has shut down.")


def main():
    try:
        asyncio.run(run_conversation())
    except KeyboardInterrupt:
        print("\nPadton is shutting down.")


if __name__ == "__main__":
    main()
