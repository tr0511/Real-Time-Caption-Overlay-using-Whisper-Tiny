import subprocess
import threading
import queue
import numpy as np
import whisper
import keyboard
import tkinter as tk

# ========= CONFIG =========
SAMPLE_RATE = 16000
CHUNK_SIZE = SAMPLE_RATE * 2      # 2 seconds → better captions
HOTKEY = "ctrl+shift+h"
FFMPEG_PATH = r"C:\Users\himan\OneDrive\Desktop\ffmpeg\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe"
DEVICE_NAME = "audio=Stereo Mix (Realtek(R) Audio)"
# ==========================

# Load Whisper tiny model once
model = whisper.load_model("tiny")

audio_queue = queue.Queue()
text_queue = queue.Queue()
running = False
ffmpeg_process = None
overlay = None   # will hold CaptionOverlay instance


# ---------------------------
#  FFmpeg SYSTEM AUDIO CAPTURE
# ---------------------------
def capture_system_audio():
    global running, ffmpeg_process
    running = True

    print("System audio capture started (FFmpeg)...")

    ffmpeg_cmd = [
        FFMPEG_PATH,
        "-f", "dshow",
        "-i", DEVICE_NAME,
        "-ac", "1",                     # mono for Whisper
        "-ar", str(SAMPLE_RATE),
        "-f", "s16le",
        "-"
    ]

    ffmpeg_process = subprocess.Popen(
        ffmpeg_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10**7
    )

    buffer = b""

    while running:
        data = ffmpeg_process.stdout.read(4096)
        if not data:
            break

        buffer += data

        if len(buffer) >= CHUNK_SIZE * 2:  # 2 bytes per sample (mono 16-bit)
            chunk = buffer[:CHUNK_SIZE * 2]
            buffer = buffer[CHUNK_SIZE * 2:]
            audio_queue.put(chunk)

    print("System audio capture stopped.")


# ---------------------------
#  WHISPER TRANSCRIPTION LOOP
# ---------------------------
def transcribe_loop():
    global running

    while running:
        try:
            audio_bytes = audio_queue.get(timeout=1)
        except queue.Empty:
            continue

        # Convert raw PCM bytes → float32 numpy array
        audio_np = np.frombuffer(audio_bytes, np.int16).astype(np.float32) / 32768.0

        # Whisper expects 16k mono float32
        result = model.transcribe(audio_np, fp16=False, language="en")

        text = result.get("text", "").strip()
        if text:
            text_queue.put(text)


# ---------------------------
#  SIMPLE OVERLAY WINDOW (Default Skin)
# ---------------------------
class CaptionOverlay:
    def __init__(self, root):
        self.root = root
        self.root.attributes("-topmost", True)
        self.root.overrideredirect(True)
        self.root.attributes("-alpha", 0.85)

        # Start hidden; we show it when captioning starts
        self.root.withdraw()
        self.root.geometry("500x50+200+600")

        self.root.update_idletasks()
        w = 500 
        h = 50 
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight() 
        x = (sw - w) // 2 
        y = int(sh * 0.75) # 75% down the screen 
        self.root.geometry(f"{w}x{h}+{x}+{y}")


        self.frame = tk.Frame(self.root, bg="#000000")
        self.frame.pack(fill="both", expand=True)

        self.label = tk.Label(
            self.frame,
            text="",
            font=("Segoe UI", 18),
            fg="#FFFFFF",
            bg="#000000",
            wraplength=780,
            justify="center"
        )
        self.label.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Dragging
        self.frame.bind("<ButtonPress-1>", self.start_move)
        self.frame.bind("<B1-Motion>", self.do_move)

        self.update_caption()

    def show(self):
        self.root.deiconify()

    def hide(self):
        self.root.withdraw()
        self.label.config(text="")  # clear last caption

    def start_move(self, event):
        self._offset_x = event.x
        self._offset_y = event.y

    def do_move(self, event):
        x = event.x_root - self._offset_x
        y = event.y_root - self._offset_y
        self.root.geometry(f"+{x}+{y}")

    def update_caption(self):
        try:
            text = None
            while True:
                text = text_queue.get_nowait()
        except queue.Empty:
            pass

        if text:
            self.label.config(text=text)

        self.root.after(100, self.update_caption)


# ---------------------------
#  START / STOP TOGGLE
# ---------------------------
def toggle_captioning():
    global running, ffmpeg_process, overlay

    if not running:
        print("Starting captioning...")
        running = True
        if overlay:
            overlay.show()
        # clear any old audio/text
        with audio_queue.mutex:
            audio_queue.queue.clear()
        with text_queue.mutex:
            text_queue.queue.clear()
        threading.Thread(target=capture_system_audio, daemon=True).start()
        threading.Thread(target=transcribe_loop, daemon=True).start()
    else:
        print("Stopping captioning...")
        running = False
        if ffmpeg_process:
            ffmpeg_process.terminate()
            ffmpeg_process = None
        if overlay:
            overlay.hide()


# ---------------------------
#  MAIN
# ---------------------------
def main():
    global overlay

    keyboard.add_hotkey(HOTKEY, toggle_captioning)

    print("Hotkey:")
    print(f"  {HOTKEY} → Show/Hide + Start/Stop captions")
    print("Tip: If hotkey doesn't work globally, run this script as Administrator.")

    root = tk.Tk()
    overlay = CaptionOverlay(root)
    root.mainloop()


if __name__ == "__main__":
    main()
