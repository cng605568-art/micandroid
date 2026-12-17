# Phone Mic

Use an Android phone as a low-latency PC microphone, over Wi-Fi or USB, with live voice effects and a soundboard you control from the phone.

- `android/`: the phone app (Kotlin)
- `pc/`: the Windows app (Python)
- `.github/workflows/build.yml`: builds `app-debug.apk` and `PhoneMicPC.exe` on every push

## Get the apps

1. Open the **Actions** tab and click the newest run with a green tick.
2. Under **Artifacts**, download `app-debug-apk` and `PhoneMicPC-exe`. You must be signed in to GitHub. Each one is a zip.
3. Unzip both. Put `PhoneMicPC.exe` in a folder of its own, because it keeps its sounds and settings beside it.
4. Copy `app-debug.apk` to the phone, open it, and allow the install.

## Set up the PC, once

1. Install [VB-Cable](https://vb-audio.com/Cable/) and restart the PC.
2. Open `PhoneMicPC.exe`. If SmartScreen appears, choose **More info**, then **Run anyway** (the app is not signed).
3. When Windows Firewall asks, tick **Private networks** and allow it. If your Wi-Fi is set to Public in Windows, change it to Private.
4. **Send audio to** should already say **CABLE Input**.
5. In Discord, OBS or the game, choose **CABLE Output** as the microphone. In Discord, turn off Krisp noise suppression, or it will remove the effects.

**Cut the delay:** VB-Cable itself is usually the slowest part. Run `VBCABLE_ControlPanel.exe` (in the VB-Cable download) as administrator and set the max latency in its Options menu from 7168 to 2048 samples. If you hear crackling, go up to 4096.

Windows may make VB-Cable the default speaker when you install it. If your PC goes quiet, set your own speakers as default again in Sound settings.

## Connect the phone

**Wi-Fi:** put both on the same network, type the address from the top of the PC window, and tap **Connect**.

**USB (lowest delay, no Wi-Fi problems):**

1. Download [Android platform-tools](https://developer.android.com/tools/releases/platform-tools) and unzip the `platform-tools` folder next to `PhoneMicPC.exe`.
2. On the phone, turn on **USB debugging** in Developer options and plug in the cable.
3. On the PC, press **Set up USB cable mode**. On the phone, tap **USB**, then **Connect**.

Press the PC button again after unplugging the cable. It runs these two commands, which you can also type yourself:

```
adb reverse tcp:50005 tcp:50005
adb reverse tcp:50006 tcp:50006
```

**Screen lock:** after connecting, tap **Let the mic run while the screen is locked** and allow it. On vivo phones (Funtouch OS), also allow high background power use for Phone Mic in the battery settings.

## Sounds

Press **Open sounds folder** on the PC and drop in `.wav` files. They appear on both apps within two seconds.

- Start a name with 1 to 6 to choose its button: `3 - Bruh.wav` goes on button 3.
- Other files fill the free buttons in alphabetical order.
- Any sample rate works, mono or stereo. MP3 does not; convert it to WAV first.
- Two generated sounds are added on the first launch. Delete them if you like.

## Controls

| Control | What it does |
| --- | --- |
| Clean mic | Removes background noise and evens out your voice. Stays on until you switch it off |
| Xbox 2009 | Distortion, 8 kHz, very few bits |
| Demon | Two pitched-down copies of your voice, live |
| Wi-Fi lag | Random dropouts and stutters |
| Walkie-talkie | 300 to 3000 Hz radio while held, squelch when released |
| Mute | Kill switch: silences the mic and the soundboard |
| Sound buttons | Tap to play or restart, hold to stop everything |

### Loud background?

Turn on **Clean mic** on either app. The PC removes the noise with [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), an AI trained to tell voices from noise, and the phone switches to its own noise reduction for calls. It adds about 20 ms of delay on the PC, plus whatever the phone's processing takes.

- Fans, air conditioning, typing, rattling and clicks nearly disappear, also while you talk.
- A TV or people talking are removed between your words if they are clearly quieter than you. They are voices too, so some of it stays while you talk.
- The button on the PC says **Clean mic with DeepFilterNet** while the AI is working. If the PC is too busy, a simpler built-in method takes over until it catches up.
- It uses about 200 MB of memory, only once Clean mic has been switched on.
- Distance matters most. Hold or stand the phone 10 to 20 cm from your mouth, with its bottom edge towards you.
- Use headphones, or the mic picks up your speakers.

**Hear it yourself** on the PC plays the sounds in your headphones too. Other people hear the same thing either way.

## If it does not connect

- **"The PC is not answering":** allow `PhoneMicPC.exe` in Windows Firewall for your network type. Guest Wi-Fi often blocks devices from seeing each other.
- **Connected, but no audio arrives:** the firewall is blocking UDP port 50005.
- **Crackling on Wi-Fi:** use 5 GHz, or USB.
- **"Port 50005 is already in use":** the app is open twice, or another program has the port for a moment. It retries by itself.
- **"Windows has reserved port 50005":** this happens with Hyper-V, WSL or Docker installed. Restarting the PC usually clears it. To stop it for good, open Command Prompt as administrator and run:

  ```
  net stop winnat
  netsh int ipv4 add excludedportrange protocol=tcp startport=50005 numberofports=2 store=persistent
  netsh int ipv4 add excludedportrange protocol=udp startport=50005 numberofports=2 store=persistent
  net start winnat
  ```

`phonemic.log` next to the EXE has the details.

## How it works

| Channel | Port | Content |
| --- | --- | --- |
| Audio, Wi-Fi | UDP 50005 | 12-byte header, then 480 samples (10 ms) of 16-bit mono PCM at 48 kHz |
| Audio, USB | TCP 50005, this PC only | The same packets, each with a 2-byte length in front, because `adb reverse` cannot carry UDP |
| Control | TCP 50006 | One JSON object per line |

The header is `PM`, version, flags, session id and sequence number, big-endian. The PC hands out the session id when the phone connects and ignores audio without it. Audio is not encrypted, so use it on a network you trust.

The PC keeps about 30 ms of audio buffered. It follows the phone's clock by stretching reads by 0.4 % at most, and drops the oldest audio if more than 75 ms piles up.

## Build it yourself

```
cd android && ./gradlew assembleDebug

cd pc
pip install -r requirements-build.txt
python get_deepfilter.py                # the AI noise remover, 50 MB
python main.py                          # run from source
python -m pytest                        # tests
python tests/fake_phone.py 127.0.0.1    # pretend to be a phone
pyinstaller PhoneMicPC.spec             # dist/PhoneMicPC.exe
```

DeepFilterNet is by Hendrik Schröter, used under the MIT licence (`pc/licenses/`). `get_deepfilter.py` downloads version 0.5.6 from its GitHub release and checks it against a fixed SHA-256.

`android/app/debug.keystore` is the ordinary public Android debug key (password `android`). It is in the repo so that each new APK installs over the last one.
