<h1 align="center">African Whisper: ASR for African Languages</h1>

<p align="center">
  <a href="https://twitter.com/AfriWhisper">
    <img src="https://img.shields.io/twitter/follow/AfriWhisper?style=social" alt="Twitter">
  </a>
  <a href="https://github.com/KevKibe/African-Whisper/commits/">
    <img src="https://img.shields.io/github/last-commit/KevKibe/African-Whisper?" alt="Last commit">
  </a>
  <a href="https://github.com/KevKibe/African-Whisper/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/KevKibe/African-Whisper?" alt="License">
  </a>

</p>

<p align="center">
    <img src= "logo_image.png" width="100">
</p>


*Framework for seamless fine-tuning and deploying Whisper Model developed to advance Automatic Speech Recognition (ASR): translation and transcription capabilities for African languages*.


## Features
  
- 🔧 **Fine-Tuning**: Fine-tune the [Whisper](https://huggingface.co/collections/openai/whisper-release-6501bba2cf999715fd953013) model on any audio dataset from Huggingface, e.g., [Mozilla's](https://huggingface.co/mozilla-foundation) Common Voice, [Fleurs](https://huggingface.co/datasets/google/fleurs), [LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech), or your own custom private/public dataset etc

- 📊 **Metrics Monitoring**: View training run metrics on [Wandb](https://wandb.ai/).

- 🐳 **Production Deployment**: Seamlessly containerize and deploy the model inference endpoint for real-world applications.

- 🚀 **Model Optimization**: Utilize CTranslate2 for efficient model optimization, ensuring faster inference times.

- 📝 **Word-Level Transcriptions**: Produce detailed word-level transcriptions and translations, complete with timestamps.

- 🎙️ **Multi-Speaker Diarization**: Perform speaker identification and separation in multi-speaker audio using diarization techniques.

- 🔍 **Alignment Precision**: Improve transcription and translation accuracy by aligning outputs with Wav2vec models.

- 🛡️ **Reduced Hallucination**: Leverage Voice Activity Detection (VAD) to minimize hallucination and improve transcription clarity.
<br>
The framework implements the following papers:
<br>

1. [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) : Speech processing systems trained to predict large amounts of transcripts of audio on the internet scaled to 680,000 hours of multilingual and multitask supervision.

2. [WhisperX](https://arxiv.org/abs/2303.00747): Time-Accurate Speech Transcription of Long-Form Audio for time-accurate speech recognition with word-level timestamps. 

3. [Pyannote.audio](https://arxiv.org/abs/1911.01255): Neural building blocks for speaker diarization for advanced speaker diarization capabilities. 

4. [Efficient and High-Quality Neural Machine Translation with OpenNMT](https://arxiv.org/abs/1701.02810): Efficient neural machine translation and model acceleration.  

For more details, you can refer to the [Whisper ASR model paper](https://cdn.openai.com/papers/whisper.pdf).<br>

## Documentation
Refer to the [Documentation](https://kevkibe.github.io/African-Whisper/gettingstarted/) to get started

## Zindi Google WAXAL ASR Challenge

This repository includes a local-only training and test pipeline for the
[Zindi Google WAXAL ASR Challenge](https://zindi.africa/competitions/google-waxal-asr-challenge/data).
It uses the official [google/WaxalNLP](https://huggingface.co/datasets/google/WaxalNLP)
audio dataset on Hugging Face, reads the challenge `Train.csv` and `Test.csv`,
and writes a submission CSV. It does not deploy an API and does not push a model
to the Hugging Face Hub.

Place `Train.csv` and `Test.csv` in the repository root, then install the
training dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For a quick smoke test, run only a few samples and steps:

```bash
python3 -m src.training.zindi_waxal train \
  --train_csv Train.csv \
  --output_dir outputs/waxal-whisper-small \
  --max_train_samples 32 \
  --max_eval_samples 16 \
  --max_steps 2
```

For a normal local run:

```bash
python3 -m src.training.zindi_waxal train \
  --train_csv Train.csv \
  --model_id openai/whisper-small \
  --output_dir outputs/waxal-whisper-small \
  --max_steps 1000 \
  --train_batch_size 4 \
  --eval_batch_size 4 \
  --gradient_accumulation_steps 2
```

To avoid mid-training network timeouts, pre-download/cache only the WAXAL ASR
languages present in `Train.csv`, then train from the local cache:

```bash
python3 -m src.training.zindi_waxal cache \
  --train_csv Train.csv \
  --splits train,validation

python3 -m src.training.zindi_waxal train \
  --train_csv Train.csv \
  --model_id openai/whisper-small \
  --output_dir outputs/waxal-whisper-small \
  --streaming false \
  --max_steps 1000 \
  --train_batch_size 4 \
  --eval_batch_size 1 \
  --gradient_accumulation_steps 1
```

To log training metrics to Weights & Biases, set your API key outside git and
add `--report_to wandb`:

```bash
export WANDB_API_KEY="<your-wandb-api-key>"

python3 -m src.training.zindi_waxal train \
  --train_csv Train.csv \
  --model_id openai/whisper-small \
  --output_dir outputs/waxal-whisper-small \
  --max_steps 1000 \
  --report_to wandb \
  --wandb_project hack_waxal
```

By default, periodic evaluation logs validation loss only. For generated WER
and CER during training, use batch size 1 because the validation split is
multilingual:

```bash
python3 -m src.training.zindi_waxal train \
  --train_csv Train.csv \
  --output_dir outputs/waxal-whisper-small \
  --predict_with_generate true \
  --eval_batch_size 1
```

If the cluster network times out while streaming validation files from Hugging
Face, disable periodic evaluation and keep training:

```bash
python3 -m src.training.zindi_waxal train \
  --train_csv Train.csv \
  --output_dir outputs/waxal-whisper-small \
  --evaluation_strategy no \
  --load_best_model_at_end false
```

After training, generate the Zindi submission file from `Test.csv`:

```bash
python3 -m src.training.zindi_waxal predict \
  --test_csv Test.csv \
  --model_dir outputs/waxal-whisper-small \
  --submission_path outputs/submission.csv
```

The submission file contains the columns `ID` and `transcription`.


## Contributing 
Contributions are welcome and encouraged.

Before contributing, please take a moment to review our [Contribution Guidelines](https://github.com/KevKibe/African-Whisper/blob/master/DOCS/CONTRIBUTING.md) for important information on how to contribute to this project.

If you're unsure about anything or need assistance, don't hesitate to reach out to us or open an issue to discuss your ideas.

We look forward to your contributions!


## License
This project is licensed under the MIT License - see the [LICENSE](https://github.com/KevKibe/African-Whisper/blob/main/LICENSE) file for details.

## Contact
For any enquiries, please reach out to me through keviinkibe@gmail.com

# hack_waxal
