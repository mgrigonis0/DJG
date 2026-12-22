import numpy as np, subprocess, json, librosa
t = json.load(open('/home/user/fmatest/raw/28.json')); bars = np.array(t['bars']); ibi = 60 / t['bpm']
y = np.frombuffer(subprocess.run(['ffmpeg','-v','quiet','-i','/mnt/project-files/energy/test_tracks_fma/Pierlo - BMX Hero [39804].mp3','-f','f32le','-ac','1','-ar','11025','-'],capture_output=True).stdout, np.float32); sr = 11025
S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))**2; f = librosa.fft_frequencies(sr=sr, n_fft=1024); ft = np.arange(S.shape[1])*256/sr
full = 10*np.log10(S.sum(0)+1e-9); lo = 10*np.log10(S[f<150].sum(0)+1e-9); med, medlo = np.median(full), np.median(lo)
def beats(b0, b1):
    for b in range(b0, b1):
        row = []
        for j in range(4):
            t0 = bars[b] + j*ibi; m = (ft >= t0) & (ft < t0 + ibi)
            row.append(f"{full[m].mean()-med:+5.1f}/{lo[m].mean()-medlo:+5.1f}")
        print(b, f"{int(bars[b]//60)}:{bars[b]%60:05.2f}", ' '.join(row))
print('per beat: full dB / bass dB, relative to track median'); beats(22, 28); print(); beats(35, 41); print(); beats(47, 53)
