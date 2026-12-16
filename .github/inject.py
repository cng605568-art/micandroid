import sys, time
sys.path.insert(0, "/tmp/g")
import grpc, numpy as np
import emulator_controller_pb2 as pb, emulator_controller_pb2_grpc as rpc
SR = 44100; N = SR // 50
def tone():
    n = 0; fmt = pb.AudioFormat(samplingRate=SR, channels=pb.AudioFormat.Mono, format=pb.AudioFormat.AUD_FMT_S16)
    while True:
        t = (np.arange(N) + n) / SR; n += N
        yield pb.AudioPacket(format=fmt, timestamp=int(time.time() * 1e6), audio=(0.3 * 32767 * np.sin(2 * np.pi * 600 * t)).astype("<i2").tobytes())
while True:
    try:
        rpc.EmulatorControllerStub(grpc.insecure_channel("localhost:8554")).injectAudio(tone())
    except Exception as e:
        print(type(e), str(e)[:600], flush=True); time.sleep(1)
