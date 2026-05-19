import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

import os
import json
import pywt
import mne
import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import zoom
from mne.preprocessing import ICA
from datetime import datetime

# =====================================
# CONFIGURATION
# =====================================

# True  -> apply preprocessing
# False -> skip preprocessing
apply_personal_preprocessing = True

# Save plots/images
save_debug_plots = True

# =====================================
# INPUT EDF FOLDER
# =====================================
folder_path = "/Users/bhavychawla/Downloads/2547147/"

# =====================================
# OUTPUT FOLDER (SAVED IN DOWNLOADS)
# =====================================
downloads_folder = os.path.expanduser(
    "~/Downloads"
)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

output_folder = os.path.join(
    downloads_folder,
    f"EEG_OUTPUT_{timestamp}"
)

os.makedirs(output_folder, exist_ok=True)

print("\n===================================")
print("OUTPUT FOLDER")
print(output_folder)
print("===================================")

# =====================================
# GLOBAL STORAGE
# =====================================
all_scalograms = []

# =====================================
# EDF -> DATA MAPPING
# =====================================
file_mapping = {}

global_scalogram_index = 0

# =====================================
# LOOP THROUGH EDF FILES
# =====================================
for f in sorted(os.listdir(folder_path)):

    if f.endswith(".edf"):

        print("\n===================================")
        print(f"Processing: {f}")
        print("===================================")

        # =====================================
        # FILE NAMES / PATHS
        # =====================================
        file_stem = os.path.splitext(f)[0]

        # ---------------------------------
        # EXTRACT ANNOTATION COLUMN NUMBER
        # eeg1.edf -> 1
        # eeg2.edf -> 2
        # ---------------------------------
        annotation_column = ''.join(
            filter(str.isdigit, file_stem)
        )

        print("\nAnnotation Column:")
        print(annotation_column)

        # =====================================
        # PER-FILE OUTPUT FOLDER
        # =====================================
        file_output = os.path.join(
            output_folder,
            file_stem
        )

        os.makedirs(file_output, exist_ok=True)

        # =====================================
        # LOAD EDF
        # =====================================
        raw = mne.io.read_raw_edf(
            os.path.join(folder_path, f),
            preload=True
        )

        print(raw.info)

        # =====================================
        # RENAME CHANNELS
        # =====================================
        raw.rename_channels(
            lambda x: x.replace("EEG ", "")
                       .replace("-REF", "")
                       .replace("-Ref", "")
                       .replace("-ref", "")
        )

        # =====================================
        # IDENTIFY AUX CHANNELS
        # =====================================
        aux_channels = [
            ch for ch in raw.ch_names
            if any(
                x in ch.lower()
                for x in ["ecg", "ekg", "resp"]
            )
        ]

        eeg_channels = [
            ch for ch in raw.ch_names
            if ch not in aux_channels
        ]

        print("\nAux Channels:")
        print(aux_channels)

        print("\nEEG Channels:")
        print(eeg_channels)

        # =====================================
        # APPLY PREPROCESSING
        # =====================================
        if apply_personal_preprocessing:

            print("\nApplying preprocessing...")

            # ---------------------------------
            # MONTAGE
            # ---------------------------------
            montage = mne.channels.make_standard_montage(
                'standard_1020'
            )

            raw.set_montage(
                montage,
                on_missing='ignore'
            )

            # ---------------------------------
            # RAW EEG PLOT
            # ---------------------------------
            if save_debug_plots:

                fig = raw.plot(
                    duration=10,
                    n_channels=len(raw.ch_names),
                    scalings='auto',
                    title=f"Raw EEG - {f}",
                    show=False,
                    block=False
                )

                fig.savefig(
                    os.path.join(
                        file_output,
                        "01_raw_eeg.png"
                    ),
                    dpi=150
                )

                plt.close(fig)

            # ---------------------------------
            # PSD BEFORE FILTERING
            # ---------------------------------
            if save_debug_plots:

                fig = raw.compute_psd(
                    fmin=0.5,
                    fmax=80
                ).plot(
                    average=True,
                    show=False
                )

                fig.savefig(
                    os.path.join(
                        file_output,
                        "02_psd_before_filter.png"
                    ),
                    dpi=150
                )

                plt.close(fig)

            # ---------------------------------
            # NOTCH FILTER
            # ---------------------------------
            raw.notch_filter(
                freqs=50
            )

            # ---------------------------------
            # BANDPASS FILTER
            # ---------------------------------
            raw.filter(
                l_freq=0.5,
                h_freq=40
            )

            # ---------------------------------
            # PSD AFTER FILTERING
            # ---------------------------------
            if save_debug_plots:

                fig = raw.compute_psd(
                    fmin=0.5,
                    fmax=50
                ).plot(
                    average=True,
                    show=False
                )

                fig.savefig(
                    os.path.join(
                        file_output,
                        "03_psd_after_filter.png"
                    ),
                    dpi=150
                )

                plt.close(fig)

            # ---------------------------------
            # DOWNSAMPLE
            # ---------------------------------
            raw.resample(128)

            print("\nNew Sampling Frequency:")
            print(raw.info['sfreq'])

            # ---------------------------------
            # RE-REFERENCE
            # ---------------------------------
            raw.set_eeg_reference(
                'average'
            )

            # ---------------------------------
            # ICA
            # ---------------------------------
            print("\nRunning ICA...")

            n_components = min(
                15,
                len(eeg_channels) - 1
            )

            n_components = max(
                2,
                n_components
            )

            print(
                f"Using {n_components} ICA components"
            )

            ica = ICA(
                n_components=n_components,
                random_state=97,
                method="fastica",
                max_iter="auto"
            )

            ica.fit(
                raw,
                picks=eeg_channels
            )

            # ---------------------------------
            # ICA COMPONENT PLOTS
            # ---------------------------------
            if save_debug_plots:

                figs = ica.plot_components(
                    show=False
                )

                if not isinstance(figs, list):
                    figs = [figs]

                for i, fig in enumerate(figs):

                    fig.savefig(
                        os.path.join(
                            file_output,
                            f"04_ica_components_{i+1}.png"
                        ),
                        dpi=150
                    )

                    plt.close(fig)

            # ---------------------------------
            # ARTIFACT DETECTION
            # ---------------------------------
            exclude = []

            # ---------------------------------
            # EOG
            # ---------------------------------
            try:

                eog_indices, eog_scores = ica.find_bads_eog(
                    raw,
                    ch_name=['Fp1', 'Fp2'],
                    threshold=3.0
                )

                exclude.extend(eog_indices)

                print("\nEOG Components:")
                print(eog_indices)

                if save_debug_plots:

                    fig = ica.plot_scores(
                        eog_scores,
                        show=False
                    )

                    fig.savefig(
                        os.path.join(
                            file_output,
                            "05_eog_scores.png"
                        ),
                        dpi=150
                    )

                    plt.close(fig)

            except Exception as e:

                print("\nEOG detection failed:")
                print(e)

            # ---------------------------------
            # ECG
            # ---------------------------------
            ecg_ch = next(
                (
                    ch for ch in raw.ch_names
                    if "ecg" in ch.lower()
                    or "ekg" in ch.lower()
                ),
                None
            )

            if ecg_ch:

                try:

                    ecg_indices, ecg_scores = ica.find_bads_ecg(
                        raw,
                        ch_name=ecg_ch,
                        method='correlation'
                    )

                    exclude.extend(ecg_indices)

                    print("\nECG Components:")
                    print(ecg_indices)

                    if save_debug_plots:

                        fig = ica.plot_scores(
                            ecg_scores,
                            show=False
                        )

                        fig.savefig(
                            os.path.join(
                                file_output,
                                "06_ecg_scores.png"
                            ),
                            dpi=150
                        )

                        plt.close(fig)

                except Exception as e:

                    print("\nECG detection failed:")
                    print(e)

            else:
                print("\nNo ECG channel found.")

            # ---------------------------------
            # APPLY ICA
            # ---------------------------------
            ica.exclude = list(
                set(exclude)
            )

            print("\nFinal ICA exclusions:")
            print(ica.exclude)

            cleaned_raw = ica.apply(
                raw.copy()
            )

            # ---------------------------------
            # DROP AUX CHANNELS
            # ---------------------------------
            aux_to_drop = [
                ch for ch in aux_channels
                if ch in cleaned_raw.ch_names
            ]

            if aux_to_drop:

                cleaned_raw.drop_channels(
                    aux_to_drop
                )

                print("\nDropped aux channels:")
                print(aux_to_drop)

            # ---------------------------------
            # CLEANED EEG PLOT
            # ---------------------------------
            if save_debug_plots:

                fig = cleaned_raw.plot(
                    duration=10,
                    n_channels=len(
                        cleaned_raw.ch_names
                    ),
                    scalings='auto',
                    title=f"Cleaned EEG - {f}",
                    show=False,
                    block=False
                )

                fig.savefig(
                    os.path.join(
                        file_output,
                        "07_cleaned_eeg.png"
                    ),
                    dpi=150
                )

                plt.close(fig)

        # =====================================
        # NO PREPROCESSING
        # =====================================
        else:

            print("\nSkipping preprocessing...")

            aux_to_drop = [
                ch for ch in aux_channels
                if ch in raw.ch_names
            ]

            if aux_to_drop:
                raw.drop_channels(aux_to_drop)

            cleaned_raw = raw

        # =====================================
        # GET SIGNAL DATA
        # =====================================
        data = cleaned_raw.get_data()

        # =====================================
        # SAVE PREPROCESSED SIGNAL
        # =====================================
        preprocessed_signal_path = os.path.join(
            file_output,
            f"{file_stem}_preprocessed_signal.npy"
        )

        np.save(
            preprocessed_signal_path,
            data
        )

        print("\nSaved preprocessed signal:")
        print(preprocessed_signal_path)

        # =====================================
        # NORMALIZATION
        # =====================================
        data = (
            data - data.mean(
                axis=1,
                keepdims=True
            )
        ) / (
            data.std(
                axis=1,
                keepdims=True
            ) + 1e-8
        )

        # =====================================
        # WINDOWING
        # =====================================
        sfreq = int(
            cleaned_raw.info['sfreq']
        )

        window_size = 4 * sfreq
        stride = 2 * sfreq

        windows = []

        for start in range(
            0,
            data.shape[1] - window_size,
            stride
        ):

            end = start + window_size

            windows.append(
                data[:, start:end]
            )

        windows = np.array(windows)

        print("\nWindows Shape:")
        print(windows.shape)

        # =====================================
        # SAVE WINDOW DATA
        # =====================================
        window_save_path = os.path.join(
            file_output,
            f"{file_stem}_windows.npy"
        )

        np.save(
            window_save_path,
            windows
        )

        print("\nSaved windows:")
        print(window_save_path)

        # =====================================
        # GENERATE CWT SCALOGRAMS
        # =====================================
        print("\nGenerating CWT scalograms...")

        scalograms = []

        wavelet = 'morl'

        scales = np.arange(1, 33)

        current_scalogram_indices = []

        for window in windows:

            channel_scalograms = []

            for channel_signal in window:

                # ---------------------------------
                # CWT
                # ---------------------------------
                coefficients, frequencies = pywt.cwt(
                    channel_signal,
                    scales,
                    wavelet,
                    sampling_period=1/sfreq
                )

                # ---------------------------------
                # SCALOGRAM
                # ---------------------------------
                scalogram = np.abs(
                    coefficients
                )

                # ---------------------------------
                # NORMALIZE
                # ---------------------------------
                scalogram = (
                    scalogram - scalogram.min()
                ) / (
                    scalogram.max()
                    - scalogram.min()
                    + 1e-8
                )

                # ---------------------------------
                # RESIZE TO 32x32
                # ---------------------------------
                zoom_factors = (
                    32 / scalogram.shape[0],
                    32 / scalogram.shape[1]
                )

                scalogram_resized = zoom(
                    scalogram,
                    zoom_factors
                )

                channel_scalograms.append(
                    scalogram_resized
                )

            channel_scalograms = np.array(
                channel_scalograms
            )

            scalograms.append(
                channel_scalograms
            )

            current_scalogram_indices.append(
                global_scalogram_index
            )

            global_scalogram_index += 1

        scalograms = np.array(
            scalograms
        )

        print("\nScalograms Shape:")
        print(scalograms.shape)

        # =====================================
        # SAVE SCALOGRAMS
        # =====================================
        scalogram_save_path = os.path.join(
            file_output,
            f"{file_stem}_scalograms.npy"
        )

        np.save(
            scalogram_save_path,
            scalograms
        )

        print("\nSaved scalograms:")
        print(scalogram_save_path)

        # =====================================
        # SAVE SAMPLE SCALOGRAM IMAGE
        # =====================================
        if save_debug_plots and len(scalograms) > 0:

            plt.figure(figsize=(6, 6))

            plt.imshow(
                scalograms[0][0],
                aspect='auto',
                origin='lower',
                cmap='jet'
            )

            plt.title(
                f"Sample Scalogram - {f}"
            )

            plt.colorbar()

            plt.savefig(
                os.path.join(
                    file_output,
                    "08_sample_scalogram.png"
                ),
                dpi=150
            )

            plt.close()

        # =====================================
        # STORE ALL SCALOGRAMS
        # =====================================
        all_scalograms.append(
            scalograms
        )

        # =====================================
        # SAVE EDF -> DATA MAPPING
        # =====================================
        file_mapping[f] = {

            # EDF FILE
            "edf_file": f,

            # Annotation Column
            "annotation_column": annotation_column,

            # Saved Outputs
            "preprocessed_signal_file":
                preprocessed_signal_path,

            "window_file":
                window_save_path,

            "scalogram_file":
                scalogram_save_path,

            # Combined Dataset Indices
            "scalogram_indices":
                current_scalogram_indices,

            # Metadata
            "num_windows":
                len(windows),

            "sampling_frequency":
                sfreq,

            "num_channels":
                len(cleaned_raw.ch_names),

            "preprocessing_applied":
                apply_personal_preprocessing
        }

        print(f"\nFinished processing {f}")

# =====================================
# COMBINE ALL SCALOGRAMS
# =====================================
all_scalograms = np.concatenate(
    all_scalograms,
    axis=0
)

print("\nFinal Dataset Shape:")
print(all_scalograms.shape)

# =====================================
# SAVE COMBINED DATASET
# =====================================
combined_scalogram_path = os.path.join(
    output_folder,
    "all_cwt_scalograms.npy"
)

np.save(
    combined_scalogram_path,
    all_scalograms
)

print("\nSaved combined dataset:")
print(combined_scalogram_path)

# =====================================
# SAVE EDF -> DATA MAPPING JSON
# =====================================
mapping_path = os.path.join(
    output_folder,
    "edf_to_preprocessed_mapping.json"
)

with open(mapping_path, "w") as fp:

    json.dump(
        file_mapping,
        fp,
        indent=4
    )

print("\nSaved EDF mapping:")
print(mapping_path)

# =====================================
# FINISHED
# =====================================
print("\n===================================")
print("PROCESSING COMPLETE")
print("===================================")

print("\nOutput Folder:")
print(output_folder)