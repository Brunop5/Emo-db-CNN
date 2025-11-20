from math import log
from scipy.io import wavfile
import librosa
import numpy as np
import os

n_mels = 128
hop_length = 512
n_mfcc = 64
n_shift=hop_length//2  

emotions = {
    "W" : "anger",
    "L" : "boredom",
    "E" : "disgust",
    "A" : "fear",
    "F" : "happy",
    "T" : "sadness",
    "N" : "neutral"
}

speaker_gnd_age = {
    "03" : {"age": 31, "gnd":"m"},
    "08" : {"age": 34, "gnd":"f"},
    "09" : {"age": 21, "gnd":"f"},
    "10" : {"age": 32, "gnd":"m"},
    "11" : {"age": 26, "gnd":"m"},
    "12" : {"age": 30, "gnd":"m"},
    "13" : {"age": 32, "gnd":"f"},
    "14" : {"age": 35, "gnd":"f"},
    "15" : {"age": 25, "gnd":"m"},
    "16" : {"age": 31, "gnd":"f"}
}




def get_audio(wav_path):
    sample_rate, audio = wavfile.read(wav_path)
    audio_array, sampling_rate = librosa.load(wav_path, sr=None)


    mel_spec = librosa.feature.melspectrogram(
        y=audio.astype(float),
        sr=sample_rate,
                        n_mels=n_mels,
                        hop_length=hop_length,

                    )
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    delta_log_S = librosa.feature.delta(log_mel_spec)

    mfcc = librosa.feature.mfcc(
        y=audio.astype(float),
        sr=sample_rate,
        n_mfcc=n_mfcc,
        hop_length=hop_length
    )

    #max_len = int(np.ceil(max_duration * sample_rate / hop_length))

    #if log_mel_spec.shape[1] < max_len:
    #    pad_width = max_len - log_mel_spec.shape[1]
    #    log_mel_spec = np.pad(log_mel_spec, pad_width=((0, 0), (0, pad_width)), mode='constant')
    #else:
    #    log_mel_spec = log_mel_spec[:, :max_len]
    #

    return sample_rate, audio, log_mel_spec, mfcc, delta_log_S, audio_array

def create_npz(filename, out_dir):
    out_data = {}
    sample_rate, audio_segment, log_mel_spec, mfcc, delta_log_s, audio_array = get_audio(f"emo-db/EMO-DB/wav/{filename}")

    spk = filename[:2]
    gnd = speaker_gnd_age[spk]["gnd"]
    age = speaker_gnd_age[spk]["age"]

    spk = f"EMO-DB-{filename[:2]}"

    text = filename[2:5]
    emotion = emotions[filename[5]]

    filename = filename.removesuffix('.wav')
    
    out_data["AUDIO_ARRAY"] = audio_array
    out_data["AUDIO_SAMPLE_RATE"] = sample_rate
    out_data["AUDIO_DATA"] = audio_segment
    out_data["LOG_MEL_IMAGE"] = log_mel_spec
    out_data["MEDC"] = delta_log_s
    out_data["MFCC"] = mfcc

    out_data["filename"] = filename
    out_data["speaker"] = spk
    out_data["gnd"] = gnd
    out_data["age"] = age
    out_data["emo"] = emotion
    out_data["text_code"] = text

    out_path = f"{out_dir}/{emotion}/{spk}/{filename}.npz"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, **out_data)
    print(f"{filename} done")

def fetch_spk_counts(in_dir):
    files = os.listdir(in_dir)
    spk_counts = {}

    for speaker, _ in speaker_gnd_age.items():
        spk_counts[speaker] = 0

    for filename in files:
        spk = filename[:2]
        spk_counts[spk] += 1

    sorted_dict = dict(sorted(spk_counts.items(), key=lambda x : x[1]))
    print(sorted_dict)


    testval_speakers = {"12", "10", "09", "08"}
    test_val_len = 0
    for spk in testval_speakers:
        test_val_len += sorted_dict[spk]

    print(test_val_len)
    train_speakers = sorted_dict.keys() - testval_speakers

    train_len = 0
    for spk in train_speakers:
        train_len += sorted_dict[spk]

    print(train_len)




if __name__ == "__main__":
    out_dir = "emo-db/data-new"
    in_dir = "emo-db/EMO-DB/wav"

    #fetch_spk_counts(in_dir)
    files = os.listdir(in_dir)
    for filename in files:
        create_npz(filename, out_dir)