# Training Parameters

The `train_cofig.yml` file allows you to specify a wide-range of configuration and
hyperparameters used in the `train.py` script. 

The file contains six main sections:
- The `data_args` section: containing information about the dataset used for training,
  as well as some data processing specification for preprocessing the data when training. 
- The `inout` section: containing specification on where the script will find configuration
  for the model to train, as well as the location to where the script will output the model's
  weights.
- The `feature_args` section: containing feature-engineering specification, such as the type
  of spectrogram to use, the parameters used for building said spectrogram, etc. 
- The `training_args` section: containign specification of the training environment configuration.
  This section does **not** contain hyperparameters.
- The `optimizer` section: containing the specification of the optimizer used for training and
  its corresponding hyperparameters.
- The `lr_schedulers` section: containing specification of the learning rate schedulers used
  during training. 

## The `data_args` Section

Schema:
- `type`: The type of dataset to use for training. Choose between: `fma` and `gtzan`.
  `fma` refers to the Free Music Archive dataset, `gtzan` refers to the GTZAN dataset.
- `root`: Path(s) to the data. If the GTZAN dataset is used, only the audio root is needed.
  If the FMA dataset is used, an additional metadata path is needed, specify as
  `[metadata_root, audio_root]`. The audio root is the top level path where all the audio
  files are store. The metadata root contains all of the metadata files for the dataset.
- `sampling_rate`: The sampling rate to normalize all audios to. This will ensure
  the spectrograms will come out correct. If you do not want any resampling
  done, leave empty.
- `subset_ratio`: The ratio of the dataset to use for training. This can be useful
  if the dataset is too large and you want to work with only a portion of the
  dataset. The subset will be sampled in a **stratified** manner. If you want to
  include all audio files, leave empty.
- `seed`: The seed for splitting data. You can leave empty to not use any seeding.
- `train_ratio`: The train-test split ratio. You may leave this empty if dataset type
  is `fma`. In such case, the original split made by the authors will be used.
- `first_n_secs`: Whether to use only the `first_n_secs` seconds of audio. Sepcify `-1` to
  use all of the audio. You must make sure all audio have the same amount of samples
- `random_crops`: The number of random crops to create from one audio file in the
  dataset. This acts as an augmentation of the dataset, where each crop is a
  `first_n_secs`-second long segment of the original audio, starting at a random position.
  This will only take effect if `first_n_secs` != -1.

## The `inout` Section

Schema:
- `model_path`: The path to model configuration file. See `model.yml` for an example.
- `logdir`: A directory with this name will be created in `ckpt_dir`
- `ckpt_dir`: The location where the models should be checkpointed.
- `checkpoint`: The previous checkpoint of the model. Leave empty if you want to train
  from scratch. You can also specify as `latest` to load latest checkpoint found in `ckpt_dir`.

## The `feature_args` Section

Schema:
- `feature_type`: Type of feature for spectrogram, choose between `chroma`, `midi`,
  `mel`, and `mfcc`.
- `n_mels`: The number of mel filterbanks. This is only use when feature_type is
  `mel` or `mfcc`.
- `n_mfcc`: The number of mel-frequency cepstrum coefficients. This is only use when
  `feature_type` is `mfcc`.
- `n_fft`: The number of samples used for the FFT in the STFT.
- `window_type`: The type of window used in STFT. Currently, only the `hann` window is
  available
- `freq_as_channel`: Whether to treat the frequency axis as the channel dimension for
  convolutions.

## The `training_args` Section

Schema:
- `distributed_training`: Whether or not to run distributed training. Only available
   if multiple GPUs are present.
- `mixed_precision`: Whether or not to run mixed precision training with `fp16`.
- `epochs`: Total number of training epochs.
- `batch_size`: Pretty much what the name says. 

## The `optimizer` Section

Schema:
- `type`: Choose between `sgd`, `adam`, and `adamw`.
- `use_8bit_optimizer`: Whether or not to use 8bit-optimization.
- `kwargs`: Other arguments for the optimizers, make sure that your optimizer support
  these arguments. **All optimizers must have the `lr` field specified.**

For example, this is the configuration for an AdamW optimier:
```yaml
optimizer:
  type: adamw
  use_8bit_optimizer: false
  kwargs:
    lr: 1.0e-4
    betas: [.9, .999]
    weight_decay: .01
```

## The `lr_schedulers` Section

Schema:
  - warmup: Configuration for warmup schedulers.
    - total_steps: The total number of warmup steps (in epochs). If not used, you can set
      to 0.
    - start_factor: The starting factor of the initial learning rate to warmup from.
      For example, an initial learning rate of `1e-4` with a `start_factor` of `1e-3`
      will have the effective learning rate start at `1e-7`.
  - decay:
    - type: The type of schedule to use for learning rate decay. If not used, leave empty.
      Current, there are four types of schedules available `linear`, `cosine`, `exponential`
      `cosine_w_restarts` (cosine with warm restarts), and `plateau`
      (PyTorch's `ReduceLROnPlateau`).
    - kwargs: Other arguments to pass to the scheduler class, make sure that it supports
      these arguments
