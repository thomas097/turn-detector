import io
import math
import numpy as np
import soundfile
import matplotlib.pyplot as plt

from tqdm import tqdm
from typing import Callable
from datasets import Audio, load_dataset


_LABELS: dict[str, int] = {
    "silence": 0,
    "speaking": 1,
    "hold": 2,
    "eot": 3
}


def discretize(value: float, step: float, aggr_func: Callable[[float], int] = math.ceil) -> int:
    """Maps a value to a discrete index in the range `[0, n_frames - 1]`.
    
    Args:
        value (float): The value to discretize.
        step (float): Size of a single step.

    Return:
        int: Index of value.
    """
    if value < 0:
        return 0

    return aggr_func(value / step)

def prepend_silence(
    audio: np.ndarray,
    sr: int,
    min_silence: float,
    max_silence: float
) -> tuple[float, np.ndarray]:
    """Prepends a random duration of zero-amplitude silence to an audio array.

    Samples a silence duration uniformly between `min_silence` and `max_silence`,
    generates a zero array of matching sample count and dtype, and concatenates it
    ahead of `audio` along axis `0`.

    Args:
        audio (np.ndarray): Input audio array to prepend silence to.
        sr (int): Audio sampling rate in hertz.
        min_silence (float): Minimum silence duration in seconds.
        max_silence (float): Maximum silence duration in seconds.

    Returns:
        tuple[float, np.ndarray]: A tuple containing the sampled silence duration in
            seconds and the silence-prefixed audio array.
    """
    silence_dur = np.random.uniform(min_silence, max_silence)
    silence = np.zeros(int(silence_dur * sr), dtype=audio.dtype) 
    audio = np.concatenate([silence, audio], axis=0)
    return silence_dur, audio

def pad_to_chunk_size(audio: np.ndarray, sr: int, mult_of_ms: int, axis: int = -1) -> np.ndarray:
    """Zero-pads an audio array along a given axis to a multiple of a duration block.

    Computes the sample count for `mult_of_ms` at sample rate `sr`, selects at least
    one full block (or the smallest multiple greater than or equal to the current
    length along `axis`), and appends constant zero samples at the end if needed.

    Args:
        audio (np.ndarray): Input audio array of any dimensionality.
        sr (int): Audio sampling rate in hertz.
        mult_of_ms (int): Target block duration in milliseconds that the padded
            axis length will be a multiple of.
        axis (int): Axis along which to pad audio samples. Defaults to `-1`.

    Returns:
        np.ndarray: Padded audio array (or the original `audio` array if no
            padding is required).
    """
    block_samples = round(sr * mult_of_ms / 1000)
    current_samples = audio.shape[axis]

    # At least 1 block (120 ms), or next multiple >= current_samples
    num_blocks = max(1, math.ceil(current_samples / block_samples))
    target_samples = num_blocks * block_samples
    pad_amount = target_samples - current_samples

    if pad_amount == 0:
        return audio

    pad_width = [(0, 0)] * audio.ndim
    pad_width[axis] = (0, pad_amount)  # pad at the end
    return np.pad(audio, pad_width, mode="constant", constant_values=0)


def generate_labels(
    audio: np.ndarray,
    sr: int,
    stepsize_ms: int,
    silence_dur: float, 
    silence_spans: list[dict],
    eot_delay_ms: int
) -> np.ndarray:
    """Generates per-frame turn-taking labels for an audio sample.

    Initializes all frames to `'silence'`, estimates active speech boundaries from
    signal amplitude above `2.5%` of peak to mark `'speaking'` frames, overlays
    `'hold'` spans shifted by `silence_dur`, and marks frames after the speech
    turn plus `eot_delay_ms` as `'eot'`.

    Args:
        audio (np.ndarray): One-dimensional audio waveform array.
        sr (int): Audio sampling rate in hertz.
        stepsize_ms (int): Frame step size in milliseconds used to discretize
            timestamps into frame indices.
        silence_dur (float): Silence offset in seconds added to `silence_spans`
            boundaries to align with padded audio.
        silence_spans (list[dict]): Annotator span dictionaries containing
            `'label'`, `'start'`, and `'end'` (in seconds) keys.
        eot_delay_ms (int): Hangover delay in milliseconds added after the last
            detected speech sample before marking `'eot'`.

    Returns:
        np.ndarray: One-dimensional `uint8` array of frame-level label indices
            defined in `_LABELS`.
    """
    # Calculate EOT delay and stepsize in seconds
    eot_delay_s = eot_delay_ms / 1000.0
    stepsize_sec = stepsize_ms / 1000.0

    # Init labels as all 'silence' for every frame of `step_ms`
    duration = audio.shape[0] / sr
    n_frames = discretize(duration, step=stepsize_sec, aggr_func=math.ceil)
    labels = np.full(n_frames, fill_value=_LABELS['silence'], dtype=np.uint8)

    # Label speech 'start' and 'stop' spans using audio's energy
    abs_signal = np.absolute(audio)
    speech_idx = np.argwhere(abs_signal > np.max(abs_signal) * 0.025)
    speech_times = speech_idx.astype(np.float32)[:, 0] / sr

    turn_start_idx = discretize(speech_times[0], step=stepsize_sec, aggr_func=math.floor)
    turn_end_idx = discretize(speech_times[-1] + eot_delay_s, step=stepsize_sec, aggr_func=math.ceil)
    labels[turn_start_idx: turn_end_idx] = _LABELS['speaking']

    # Label 'hold' spans
    for span in silence_spans:
        if span['label'] == 'hold':
            start_idx = discretize(span['start'] + silence_dur, step=stepsize_sec, aggr_func=math.floor)
            end_idx = discretize(span['end'] + silence_dur, step=stepsize_sec, aggr_func=math.ceil)
            labels[start_idx: end_idx] = _LABELS[span['label'].lower()]

    # Insert 'eot' span
    labels[turn_end_idx:] = _LABELS['eot']

    return labels


def plot_labels(
    id: str,
    audio: np.ndarray,
    sr: int,
    labels: np.ndarray,
    stepsize_ms: int = 80,
) -> None:
    """Plots an audio waveform alongside frame-aligned label markers.

    Downmixes multi-channel audio to the first channel, computes sample timestamps
    from the sample rate, places discrete label markers at the center of each
    frame interval according to `_LABELS`, and renders the plot with `matplotlib`.

    Args:
        id (str): Sample identifier used as the plot title.
        audio (np.ndarray): Audio waveform array with shape `(samples,)` or
            `(samples, channels)`.
        sr (int): Audio sampling rate in hertz.
        labels (np.ndarray): One-dimensional array of integer label indices mapped
            by `_LABELS`.
        stepsize_ms (int): Frame duration in milliseconds used to compute label
            timestamps.
    """
    if audio.ndim > 1:
        audio = audio[:, 0]

    duration = audio.shape[0] / sr
    audio_timestamps = np.arange(audio.shape[0]) / sr
    plt.plot(audio_timestamps, audio)

    stepsize_sec = stepsize_ms / 1000.0
    label_timestamps = np.arange(labels.shape[0]) * stepsize_sec + (0.5 * stepsize_sec)
    for label, idx in _LABELS.items():
        mask = np.flatnonzero(labels == idx)
        plt.plot(
            label_timestamps[mask],
            np.ones_like(labels)[mask],
            c=f"C{idx + 1}",
            marker="o",
            linestyle="",
            label=label,
        )

    plt.xlim(0, max(duration, float(label_timestamps[-1]) if label_timestamps.size else duration))
    plt.title(id)
    plt.legend()
    plt.show()


def main(
    repo_id: str = "livekit/eot-bench-data",
    subset: str = "all",
    split: str = "validation",
    chunk_size_ms: int = 80,
    eot_delay_ms: int = 120,
    min_silence: float = 0.0,
    max_silence: float = 4.0,
    audio_length_factor: int = 10,
    verbose: bool = True
) -> None:
    """Loads an end-of-turn (EOT) audio dataset, pads samples, and generates frame labels.

    Fetches a HuggingFace dataset with raw audio bytes (avoiding TorchCodec decoding),
    decodes each sample via `soundfile`, appends random silence within configured bounds,
    pads total duration to a multiple of `chunk_size_ms * audio_length_factor`, and
    computes per-frame end-of-turn labels. Rows that raise `IndexError` during label
    generation are skipped.

    Args:
        repo_id (str): HuggingFace Hub repository ID for the dataset.
        subset (str): Dataset configuration or subset name to load.
        split (str): Dataset split to process (e.g., `"train"`, `"validation"`, `"test"`).
        chunk_size_ms (int): Frame step size in milliseconds used for label generation and
            duration alignment.
        eot_delay_ms (int): Delay threshold in milliseconds used when deriving end-of-turn
            labels from silence spans.
        min_silence (float): Minimum silence duration in seconds to append during padding.
        max_silence (float): Maximum silence duration in seconds to append during padding.
        audio_length_factor (int): Multiplier applied to `chunk_size_ms` to set the target
            padded audio duration multiple.
        verbose (bool): If `True`, plots audio waveforms and generated labels for each
    """
    # Load dataset from HuggingFace Hub without decoding
    # audio with pesky TorchCodec!
    ds = load_dataset(repo_id, subset, split=split)
    ds = ds.cast_column("audio", Audio(decode=False))

    for row in tqdm(ds):
        # Decode audio from blob using soundfile
        file = io.BytesIO(row['audio']['bytes']) # type:ignore
        audio, sr = soundfile.read(file, dtype='float32')

        # Pad with some silence to make it a multiple 
        # of `chunk_size_ms * audio_length_factor`.
        silence_dur, audio = prepend_silence(
            audio=audio,
            sr=sr,
            min_silence=min_silence,
            max_silence=max_silence
        )

        audio = pad_to_chunk_size(
            audio=audio, 
            sr=sr, 
            mult_of_ms=chunk_size_ms * audio_length_factor
            )
        
        # Generate labels for every frame of `chunk_size_ms`
        # given labels in dataset.
        try:
            labels = generate_labels(
                audio=audio,
                sr=sr,
                stepsize_ms=chunk_size_ms,
                silence_dur=silence_dur,
                silence_spans=row['silence_spans'], # type:ignore
                eot_delay_ms=eot_delay_ms
            )
        except IndexError:
            continue

        if verbose:
            plot_labels(
                id=row['id'], # type:ignore
                audio=audio,
                sr=sr,
                labels=labels
            )
        

if __name__ == '__main__':
    main()