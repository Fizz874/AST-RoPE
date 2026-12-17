import os
import fractions
import torch
import torchaudio
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import ASTFeatureExtractor
from sklearn.model_selection import train_test_split

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "nsynth_6class_splits.pt")
DEFAULT_SPECS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "nsynth_6class_specs.pt")
DEFAULT_AUG_MMAP_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "nsynth_6class_train_aug_fp16.npy")
DEFAULT_NATURAL_OOD_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "nsynth_6class_natural_ood.pt")
MAX_LENGTH = 398 # 4.0s audio @ 16kHz = dokładnie 398 klatek Kaldi fbank (zero sztucznego paddingu)

CLASS_NAMES = ["Bass", "Keyboard", "Mallet", "Organ", "Reed", "String"]

# Cache obiektów Resample dla augmentacji w locie
_RESAMPLER_CACHE = {}


def get_resampler(orig_freq: int, new_freq: int, device: torch.device):
    """
    Zwraca zbuforowany obiekt torchaudio.transforms.Resample z filtrem Kaisera.
    Zapobiega ponownemu przeliczaniu jądra filtru przy każdym samplu w epoce.
    """
    key = (orig_freq, new_freq, device.type, device.index)
    if key not in _RESAMPLER_CACHE:
        _RESAMPLER_CACHE[key] = torchaudio.transforms.Resample(
            orig_freq=orig_freq,
            new_freq=new_freq,
            lowpass_filter_width=16,
            rolloff=0.92,
            resampling_method="sinc_interp_kaiser",
            beta=8.5,
        ).to(device)
    return _RESAMPLER_CACHE[key]


def pitch_shift(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    n_steps: int = 0,
    bins_per_octave: int = 12,
    n_fft: int = 512,
) -> torch.Tensor:
    """
    Czysta i zoptymalizowana transpozycja (PitchShift) z filtrem Kaisera.
    - Eliminuje artefakt dzwonienia filtru (Gibbs ringing) w pobliżu krawędzi odcięcia.
    - Korzysta z cache prekomputowanych jąderek Resample dla zerowego narzutu w locie.
    - Ułamek o małym mianowniku (limit_denominator=150) zapobiega wielotysięcznym fazom filtru.
    """
    if n_steps == 0:
        return waveform

    rate = 2.0 ** (-float(n_steps) / bins_per_octave)
    frac = fractions.Fraction.from_float(rate).limit_denominator(150)
    orig_freq, new_freq = frac.denominator, frac.numerator

    stretch = torchaudio.functional.functional._stretch_waveform(
        waveform, n_steps, bins_per_octave, n_fft, None, None, None
    )
    resampler = get_resampler(orig_freq, new_freq, stretch.device)
    shifted = resampler(stretch)
    return torchaudio.functional.functional._fix_waveform_shape(shifted, waveform.size())


class NSynthDataset(Dataset):
    """
    Dataset dla podzbioru NSynth:
    - 4 klasy: Bass, Brass, Guitar, Keyboard
    - Próbkowanie: 16 kHz, 4.0 sekundy (64 000 próbek)
    - Opcjonalna augmentacja PitchShift w locie (dla Modelu B)
    """
    def __init__(
        self, 
        waveforms, 
        labels, 
        feature_extractor=None, 
        augment_pitch=False, 
        pitch_range=(-6, 6),
        sample_rate=16000
    ):
        self.waveforms = waveforms
        self.labels = labels
        self.sample_rate = sample_rate
        self.augment_pitch = augment_pitch
        self.pitch_range = pitch_range
        
        if feature_extractor is None:
            self.feature_extractor = ASTFeatureExtractor.from_pretrained(
                MODEL_NAME, 
                max_length=MAX_LENGTH
            )
        else:
            self.feature_extractor = feature_extractor

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        waveform = self.waveforms[idx] # numpy array (64000,)
        label = self.labels[idx]

        # Augmentacja PitchShift w trakcie treningu (Model B)
        if self.augment_pitch:
            steps = int(np.random.randint(self.pitch_range[0], self.pitch_range[1] + 1))
            if steps != 0:
                with torch.no_grad():
                    wf_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)
                    waveform = pitch_shift(
                        wf_tensor, 
                        sample_rate=self.sample_rate, 
                        n_steps=steps
                    ).squeeze(0).detach().cpu().numpy()

        # Ekstrakcja Mel-spektrogramu (398x128 dla 4.0s @ 16kHz)
        inputs = self.feature_extractor(
            waveform, 
            sampling_rate=self.sample_rate, 
            return_tensors="pt"
        )
        input_values = inputs["input_values"].squeeze(0) # (398, 128)
        
        return input_values, torch.tensor(label, dtype=torch.long)


class PrecomputedSpecDataset(Dataset):
    """Dataset dla gotowych Mel-spektrogramów float16 (N, 398, 128) — zero FFT w pętli treningowej."""
    def __init__(self, specs: torch.Tensor, labels):
        self.specs = specs
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.specs[idx].float(), torch.tensor(self.labels[idx], dtype=torch.long)


class PrecomputedAugSpecDataset(Dataset):
    """Dataset dla Modelu B: w każdej epoce losuje 1 z 13 gotowych wariantów PitchShift (-6..+6 st) z pliku memmap."""
    def __init__(self, mmap_path: str, labels):
        self.mmap = np.load(mmap_path, mmap_mode="r")  # (N, num_shifts, 398, 128), float16
        self.num_shifts = self.mmap.shape[1]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        shift_idx = int(np.random.randint(0, self.num_shifts))
        spec = torch.from_numpy(np.array(self.mmap[idx, shift_idx], dtype=np.float32))
        return spec, torch.tensor(self.labels[idx], dtype=torch.long)


def load_nsynth_data(data_path=DEFAULT_DATA_PATH):
    resolved_path = os.path.abspath(data_path)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Nie znaleziono pliku danych: {resolved_path}")
    data = torch.load(resolved_path, weights_only=False)
    return data


def load_natural_ood_data(data_path=DEFAULT_NATURAL_OOD_PATH):
    """
    Ładuje zbiory Natural OOD (nagrania z oktawy niżej MIDI 36-47 i wyżej MIDI 60-71).
    Umożliwia czysty test uogólniania wysokości bez użycia jakichkolwiek algorytmów DSP.
    """
    resolved_path = os.path.abspath(data_path)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Nie znaleziono pliku Natural OOD: {resolved_path}")
    data = torch.load(resolved_path, weights_only=False)
    return data


def get_dataloaders(
    data_path=None,
    batch_size=32,
    augment_train_pitch=False,
    pitch_range=(-6, 6),
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
    num_workers=0,
    use_precomputed=True,
    specs_path=None,
    aug_mmap_path=None,
):
    """
    Tworzy DataLoadery dla zbiorów: treningowego, walidacyjnego i testowego.
    Automatycznie wykorzystuje prekomputowane Mel-spektrogramy float16 (jeśli istnieją),
    a w przeciwnym razie wraca do surowych waveformów (NSynthDataset).
    """
    if data_path is None:
        data_path = DEFAULT_DATA_PATH
    if specs_path is None:
        specs_path = DEFAULT_SPECS_PATH
    if aug_mmap_path is None:
        aug_mmap_path = DEFAULT_AUG_MMAP_PATH

    feature_extractor = ASTFeatureExtractor.from_pretrained(
        MODEL_NAME,
        max_length=MAX_LENGTH
    )

    using_specs = (
        use_precomputed
        and os.path.abspath(data_path) == os.path.abspath(DEFAULT_DATA_PATH)
        and os.path.exists(specs_path)
    )

    if using_specs:
        specs_data = torch.load(specs_path, weights_only=False)
        val_ds = PrecomputedSpecDataset(specs_data["valid"]["specs"], specs_data["valid"]["labels"])
        test_ds = PrecomputedSpecDataset(specs_data["test"]["specs"], specs_data["test"]["labels"])

        if not augment_train_pitch:
            train_ds = PrecomputedSpecDataset(specs_data["train"]["specs"], specs_data["train"]["labels"])
            print(f"  [Data] Używam prekomputowanych spektrogramów float16: {specs_path}")
        elif os.path.exists(aug_mmap_path):
            train_ds = PrecomputedAugSpecDataset(aug_mmap_path, specs_data["train"]["labels"])
            print(f"  [Data] Model B: używam prekomputowanych augmentacji memmap: {aug_mmap_path}")
        else:
            raw_data = load_nsynth_data(data_path)
            train_ds = NSynthDataset(
                raw_data["train"]["waveforms"],
                raw_data["train"]["labels"],
                feature_extractor=feature_extractor,
                augment_pitch=True,
                pitch_range=pitch_range,
            )
            print("  [Data] Model B: brak pliku memmap augmentacji — liczę PitchShift w locie.")
    else:
        data = load_nsynth_data(data_path)
        if "train" in data and "valid" in data and "test" in data:
            train_wf, train_lbl = data["train"]["waveforms"], data["train"]["labels"]
            val_wf, val_lbl = data["valid"]["waveforms"], data["valid"]["labels"]
            test_wf, test_lbl = data["test"]["waveforms"], data["test"]["labels"]
        else:
            waveforms = data["waveforms"]
            labels = data["labels"]
            indices = np.arange(len(labels))
            train_val_idx, test_idx = train_test_split(
                indices, test_size=test_ratio, stratify=labels, random_state=seed
            )
            val_rel_size = val_ratio / (1.0 - test_ratio)
            train_idx, val_idx = train_test_split(
                train_val_idx, test_size=val_rel_size, stratify=[labels[i] for i in train_val_idx], random_state=seed
            )
            train_wf, train_lbl = [waveforms[i] for i in train_idx], [labels[i] for i in train_idx]
            val_wf, val_lbl = [waveforms[i] for i in val_idx], [labels[i] for i in val_idx]
            test_wf, test_lbl = [waveforms[i] for i in test_idx], [labels[i] for i in test_idx]

        train_ds = NSynthDataset(
            train_wf, train_lbl,
            feature_extractor=feature_extractor,
            augment_pitch=augment_train_pitch,
            pitch_range=pitch_range,
        )
        val_ds = NSynthDataset(val_wf, val_lbl, feature_extractor=feature_extractor, augment_pitch=False)
        test_ds = NSynthDataset(test_wf, test_lbl, feature_extractor=feature_extractor, augment_pitch=False)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    return train_loader, val_loader, test_loader, feature_extractor
