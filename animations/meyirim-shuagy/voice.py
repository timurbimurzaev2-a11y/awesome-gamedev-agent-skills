#!/usr/bin/env python3
"""Қазақша эмоциялы дауыстарды жасау (Microsoft Edge TTS: Aigul, Daulet).

Әр реплика жеке жасалып, балаға ұқсас болу үшін дауыс биіктігі көтеріледі.
Нәтижесі: voice/<n>.wav және voice/lines.json (уақыты, кейіпкер, ұзақтығы).

Usage:  python3 voice.py            (edge-tts қажет: pip install edge-tts)
"""
import json
import os
import subprocess
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "voice")

# who: girl | boy | cat ;  rate/pitch shape the emotion, shift makes a child's voice
VOICES = {
    "girl": dict(voice="kk-KZ-AigulNeural", shift=1.14),
    "boy": dict(voice="kk-KZ-DauletNeural", shift=1.32),
    "cat": dict(voice="kk-KZ-AigulNeural", shift=1.55),
}

LINES = [
    # video time (s), who, text, rate, pitch   (emotion)
    (1.2, "boy", "Менің көк шарым! Қандай әдемі!", "+10%", "+10Hz"),            # joy
    (7.5, "boy", "Ой! Шарым! Тоқта, тоқта!", "+20%", "+18Hz"),                  # fright
    (11.6, "boy", "Шарым... ұшып кетті...", "-25%", "-8Hz"),                    # sadness
    (14.6, "boy", "Енді менде шар жоқ...", "-30%", "-10Hz"),                    # crying
    (19.4, "girl", "Ла-ла-ла! Қандай тамаша күн!", "+12%", "+14Hz"),            # carefree
    (26.4, "girl", "О... Ол неге жылап отыр?", "-10%", "+4Hz"),                 # concern
    (28.9, "girl", "Байғұс бала... Шары ұшып кетіпті.", "-20%", "-4Hz"),        # compassion
    (32.4, "girl", "Менің шарым... Бірақ...", "-22%", "-2Hz"),                  # hesitation
    (35.2, "girl", "Иә! Сыйлаймын!", "+10%", "+16Hz"),                          # decision
    (42.6, "girl", "Жылама, досым. Мә, бұл шар енді сенікі!", "-8%", "+6Hz"),   # comfort
    (47.0, "boy", "Шынымен бе? Рақмет саған!", "+12%", "+16Hz"),                # delight
    (49.4, "boy", "Сен нағыз доссың!", "+8%", "+14Hz"),
    (53.6, "girl", "Жақсылық жасау қандай керемет!", "+10%", "+14Hz"),
    (56.4, "boy", "Иә! Жүрегім қуанышқа толды!", "+10%", "+16Hz"),
    (60.4, "cat", "Мияу... мияу...", "-25%", "-6Hz"),                           # lonely kitten
    (62.8, "girl", "Қара, кішкентай мысық! Ол жалғыз ғой.", "-6%", "+6Hz"),
    (66.2, "boy", "Келші, мысықжан, қорықпа.", "-15%", "+2Hz"),
    (68.3, "cat", "Мырр... мияу!", "+5%", "+12Hz"),                             # happy purr
    (70.1, "boy", "Енді сен де жалғыз емессің!", "+6%", "+12Hz"),
    (73.1, "girl", "Қараңдар, кемпірқосақ!", "+12%", "+18Hz"),
    (75.2, "boy", "Мейірімділік — бақыттың кілті!", "+0%", "+12Hz"),
    (78.0, "girl", "Бәріміз доспыз!", "+10%", "+16Hz"),
]


def wav_duration(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def main():
    os.makedirs(OUT, exist_ok=True)
    proxy = os.environ.get("HTTPS_PROXY")
    meta = []
    for i, (t, who, text, rate, pitch) in enumerate(LINES):
        v = VOICES[who]
        mp3 = os.path.join(OUT, f"{i:02d}.mp3")
        wav = os.path.join(OUT, f"{i:02d}.wav")
        cmd = ["edge-tts", "--voice", v["voice"], f"--rate={rate}", f"--pitch={pitch}",
               "--text", text, "--write-media", mp3]
        if proxy:
            cmd[1:1] = ["--proxy", proxy]
        subprocess.run(cmd, check=True, capture_output=True)
        s = v["shift"]
        # raise pitch (child-like) while keeping the tempo, trim silence, light warmth
        af = (f"asetrate={int(24000 * s)},aresample=44100,atempo={1 / s:.4f},"
              "silenceremove=start_periods=1:start_threshold=-45dB,"
              "areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
              "highpass=f=90,equalizer=f=3000:t=q:w=1:g=2")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp3, "-af", af, "-ac", "1", "-ar", "44100", wav],
                       check=True)
        os.remove(mp3)
        d = wav_duration(wav)
        meta.append(dict(t=t, who=who, text=text, file=os.path.basename(wav), dur=round(d, 3)))
        print(f"{t:5.1f}–{t + d:5.1f}  {who:4s}  {text}")
    for a, b in zip(meta, meta[1:]):
        if a["t"] + a["dur"] > b["t"] - 0.1:
            print(f"  ! overlap: '{a['text']}' ends {a['t'] + a['dur']:.2f} > next {b['t']:.2f}")
    with open(os.path.join(OUT, "lines.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
