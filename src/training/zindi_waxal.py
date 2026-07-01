import argparse
import csv
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set


DEFAULT_DATASET_NAME = "google/WaxalNLP"
DEFAULT_MODEL_ID = "openai/whisper-small"
DEFAULT_OUTPUT_DIR = "outputs/waxal-whisper-small"
DEFAULT_SUBMISSION_PATH = "outputs/submission.csv"

ZINDI_TO_WHISPER_LANGUAGE = {
    "lin": "lingala",
    "lug": None,
    "sna": "shona",
}


@dataclass(frozen=True)
class TrainRow:
    id: str
    transcription: str
    language: str
    original_split: str


def parse_bool(value):
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def split_csv_arg(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def normalize_report_to(value: Optional[str]) -> List[str]:
    if value is None:
        return []
    value = value.strip()
    if value.lower() in {"", "none", "null", "false", "off"}:
        return []
    return split_csv_arg(value)


def load_local_env():
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def configure_huggingface_timeouts():
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")


def whisper_language_for(language: str) -> Optional[str]:
    return ZINDI_TO_WHISPER_LANGUAGE.get(language, language)


def read_train_rows(path: Path) -> List[TrainRow]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, escapechar="\\")
        required = {"id", "transcription", "language", "original_split"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path} is missing required column(s): {', '.join(sorted(missing))}"
            )
        rows = [
            TrainRow(
                id=row["id"].strip(),
                transcription=row["transcription"].strip(),
                language=row["language"].strip(),
                original_split=row["original_split"].strip(),
            )
            for row in reader
        ]
    if not rows:
        raise ValueError(f"{path} does not contain any training rows.")
    return rows


def read_test_ids(path: Path) -> List[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, escapechar="\\")
        id_column = "ID" if "ID" in (reader.fieldnames or []) else "id"
        if id_column not in (reader.fieldnames or []):
            raise ValueError(f"{path} must contain an ID column.")
        ids = [row[id_column].strip() for row in reader]
    if not ids:
        raise ValueError(f"{path} does not contain any test IDs.")
    return ids


def language_from_id(sample_id: str) -> str:
    if "_" not in sample_id:
        raise ValueError(f"Cannot infer language from ID '{sample_id}'.")
    return sample_id.split("_", 1)[0]


def group_ids_by_language(ids: Iterable[str]) -> Dict[str, Set[str]]:
    grouped = defaultdict(set)
    for sample_id in ids:
        grouped[language_from_id(sample_id)].add(sample_id)
    return dict(grouped)


def group_train_rows(
    rows: Sequence[TrainRow],
    split_name: str,
    max_samples: Optional[int] = None,
) -> Dict[str, Dict[str, TrainRow]]:
    grouped = defaultdict(dict)
    selected = 0
    for row in rows:
        if row.original_split != split_name:
            continue
        grouped[row.language][row.id] = row
        selected += 1
        if max_samples is not None and selected >= max_samples:
            break
    return {language: rows_by_id for language, rows_by_id in grouped.items()}


def load_hf_split(dataset_name, config_name, split_name, streaming):
    from datasets import load_dataset

    return load_dataset(
        dataset_name,
        config_name,
        split=split_name,
        streaming=streaming,
        trust_remote_code=True,
    )


def cache_dataset(args):
    rows = read_train_rows(Path(args.train_csv))
    languages = sorted({row.language for row in rows})
    splits = args.splits

    print(
        "Caching WAXAL ASR data for languages "
        f"{', '.join(languages)} and splits {', '.join(splits)}."
    )
    for language in languages:
        for split_name in splits:
            print(f"Downloading/cache-loading {language}_asr/{split_name}...")
            dataset = load_hf_split(
                dataset_name=args.dataset_name,
                config_name=f"{language}_asr",
                split_name=split_name,
                streaming=False,
            )
            print(f"Cached {language}_asr/{split_name}: {len(dataset)} rows")

    print("Done. You can now train with --streaming false.")


def combine_datasets(datasets_by_language, streaming: bool):
    if not datasets_by_language:
        raise ValueError("No Hugging Face datasets matched the requested IDs.")
    if len(datasets_by_language) == 1:
        return datasets_by_language[0]
    if streaming:
        from datasets import interleave_datasets

        return interleave_datasets(
            datasets_by_language,
            stopping_strategy="all_exhausted",
        )
    from datasets import concatenate_datasets

    return concatenate_datasets(datasets_by_language)


def build_labeled_dataset(
    dataset_name: str,
    rows_by_language: Dict[str, Dict[str, TrainRow]],
    streaming: bool,
):
    datasets_by_language = []
    for language, rows_by_id in sorted(rows_by_language.items()):
        ids = set(rows_by_id)
        split_names = sorted({row.original_split for row in rows_by_id.values()})
        if len(split_names) != 1:
            raise ValueError(
                f"Expected one original split for language {language}, got {split_names}"
            )
        dataset = load_hf_split(
            dataset_name=dataset_name,
            config_name=f"{language}_asr",
            split_name=split_names[0],
            streaming=streaming,
        )
        dataset = dataset.filter(lambda sample, ids=ids: sample["id"] in ids)

        def attach_label(sample, lookup=rows_by_id):
            row = lookup[sample["id"]]
            sample["transcription"] = row.transcription
            sample["language"] = row.language
            return sample

        dataset = dataset.map(attach_label)
        if not streaming:
            from datasets import Audio

            dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        datasets_by_language.append(dataset)

    return combine_datasets(datasets_by_language, streaming=streaming)


def build_unlabeled_split(
    dataset_name: str,
    language: str,
    ids: Set[str],
    split_name: str,
    streaming: bool,
):
    dataset = load_hf_split(
        dataset_name=dataset_name,
        config_name=f"{language}_asr",
        split_name=split_name,
        streaming=streaming,
    )
    dataset = dataset.filter(lambda sample, ids=ids: sample["id"] in ids)

    def attach_language(sample):
        sample["language"] = language
        return sample

    dataset = dataset.map(attach_language)
    if not streaming:
        from datasets import Audio

        dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    return dataset


def make_tokenizers(model_id: str, languages: Iterable[str], task: str):
    from transformers import WhisperTokenizer

    tokenizers = {}
    fallback = WhisperTokenizer.from_pretrained(model_id, task=task)
    for language in sorted(set(languages)):
        whisper_language = whisper_language_for(language)
        if whisper_language is None:
            print(
                f"Warning: Whisper does not support a language prompt for '{language}'. "
                "Using the model default tokenizer for this language."
            )
            tokenizers[language] = fallback
            continue
        try:
            tokenizer = WhisperTokenizer.from_pretrained(
                model_id,
                language=whisper_language,
                task=task,
            )
            # Whisper validates some language names lazily when prefix tokens are read.
            _ = tokenizer.prefix_tokens
            tokenizers[language] = tokenizer
        except ValueError:
            print(
                f"Warning: Whisper tokenizer does not know language '{whisper_language}'. "
                "Using the model default tokenizer for this language."
            )
            tokenizers[language] = fallback
    return tokenizers, fallback


def extract_input_features(audio, feature_extractor):
    audio_array = audio.get("array")
    sampling_rate = audio.get("sampling_rate")
    target_sampling_rate = feature_extractor.sampling_rate

    if audio_array is None:
        raise ValueError("Audio sample is missing the decoded 'array' field.")
    if sampling_rate is None:
        raise ValueError("Audio sample is missing the 'sampling_rate' field.")
    if sampling_rate != target_sampling_rate:
        import librosa
        import numpy as np

        audio_array = librosa.resample(
            np.asarray(audio_array),
            orig_sr=sampling_rate,
            target_sr=target_sampling_rate,
        )
        sampling_rate = target_sampling_rate

    return feature_extractor(
        audio_array,
        sampling_rate=sampling_rate,
    ).input_features[0]


def preprocess_labeled_dataset(dataset, feature_extractor, tokenizers):
    column_names = dataset.column_names

    def prepare_sample(sample):
        audio = sample["audio"]
        tokenizer = tokenizers[sample["language"]]
        sample["input_features"] = extract_input_features(audio, feature_extractor)
        sample["labels"] = tokenizer(sample["transcription"]).input_ids
        return sample

    return dataset.map(
        prepare_sample,
        remove_columns=column_names if column_names else None,
    )


def preprocess_unlabeled_dataset(dataset, feature_extractor):
    column_names = dataset.column_names
    remove_columns = (
        [name for name in column_names if name not in {"id", "language"}]
        if column_names
        else None
    )

    def prepare_sample(sample):
        audio = sample["audio"]
        return {
            "id": sample["id"],
            "language": sample["language"],
            "input_features": extract_input_features(audio, feature_extractor),
        }

    return dataset.map(
        prepare_sample,
        remove_columns=remove_columns,
    )


def prepare_model(model_id: str, use_peft: bool, load_in_8bit: bool):
    import torch
    from transformers import BitsAndBytesConfig, WhisperForConditionalGeneration

    kwargs = {}
    if load_in_8bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = "auto"

    model = WhisperForConditionalGeneration.from_pretrained(model_id, **kwargs)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []

    if use_peft:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if load_in_8bit:
            model = prepare_model_for_kbit_training(model)
        peft_config = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
    elif torch.cuda.is_available():
        model = model.to("cuda")

    return model


def make_compute_metrics(tokenizer):
    import evaluate

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str = tokenizer.batch_decode(
            pred_ids,
            skip_special_tokens=True,
            normalize=True,
        )
        label_str = tokenizer.batch_decode(
            label_ids,
            skip_special_tokens=True,
            normalize=True,
        )
        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        cer = 100 * cer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer, "cer": cer}

    return compute_metrics


def train(args):
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperFeatureExtractor,
        WhisperProcessor,
    )

    from .collator import DataCollatorSpeechSeq2SeqWithPadding

    train_csv = Path(args.train_csv)
    rows = read_train_rows(train_csv)
    train_rows = group_train_rows(rows, "train", max_samples=args.max_train_samples)
    eval_rows = group_train_rows(rows, "validation", max_samples=args.max_eval_samples)
    languages = sorted({row.language for row in rows})

    if not train_rows:
        raise ValueError(f"No rows with original_split='train' found in {train_csv}.")
    if not eval_rows:
        raise ValueError(
            f"No rows with original_split='validation' found in {train_csv}."
        )

    print(f"Loading WAXAL training audio for languages: {', '.join(languages)}")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model_id)
    processor = WhisperProcessor.from_pretrained(args.model_id, task=args.task)
    tokenizers, metric_tokenizer = make_tokenizers(args.model_id, languages, args.task)
    model = prepare_model(args.model_id, args.use_peft, args.load_in_8bit)
    do_eval = args.evaluation_strategy != "no"

    train_dataset = build_labeled_dataset(
        dataset_name=args.dataset_name,
        rows_by_language=train_rows,
        streaming=args.streaming,
    )
    train_dataset = preprocess_labeled_dataset(
        train_dataset,
        feature_extractor,
        tokenizers,
    )
    eval_dataset = None
    if do_eval:
        eval_dataset = build_labeled_dataset(
            dataset_name=args.dataset_name,
            rows_by_language=eval_rows,
            streaming=args.streaming,
        )
        eval_dataset = preprocess_labeled_dataset(
            eval_dataset,
            feature_extractor,
            tokenizers,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(output_dir)
    metric_tokenizer.save_pretrained(output_dir)

    report_to = normalize_report_to(args.report_to)
    if report_to:
        os.environ.pop("WANDB_DISABLED", None)
    else:
        os.environ.setdefault("WANDB_DISABLED", "true")
    if "wandb" in report_to:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        if args.wandb_run_name:
            os.environ["WANDB_NAME"] = args.wandb_run_name
        if not os.getenv("WANDB_API_KEY"):
            print(
                "Warning: --report_to includes wandb, but WANDB_API_KEY is not set."
            )

    eval_batch_size = args.eval_batch_size
    if args.predict_with_generate and eval_batch_size != 1:
        print(
            "Warning: --predict_with_generate true requires eval batch size 1 "
            "for multilingual Whisper evaluation. Overriding "
            f"--eval_batch_size {eval_batch_size} to 1."
        )
        eval_batch_size = 1

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        fp16=args.fp16,
        optim=args.optim,
        evaluation_strategy=args.evaluation_strategy,
        predict_with_generate=args.predict_with_generate,
        generation_max_length=args.generation_max_length,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        load_best_model_at_end=args.load_best_model_at_end and do_eval,
        metric_for_best_model=(
            "wer" if args.predict_with_generate else "eval_loss"
        ) if do_eval else None,
        greater_is_better=False,
        push_to_hub=False,
        report_to=report_to,
        remove_unused_columns=False,
        ignore_data_skip=True,
        save_safetensors=True,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
        compute_metrics=(
            make_compute_metrics(metric_tokenizer)
            if do_eval and args.predict_with_generate
            else None
        ),
        tokenizer=processor.feature_extractor,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Saved local model to {output_dir}")


@dataclass
class PredictionCollator:
    feature_extractor: object

    def __call__(self, features):
        batch = self.feature_extractor.pad(
            [{"input_features": feature["input_features"]} for feature in features],
            return_tensors="pt",
        )
        batch["ids"] = [feature["id"] for feature in features]
        batch["languages"] = [feature["language"] for feature in features]
        return batch


def decoder_prompt_ids(processor, language: str, task: str):
    whisper_language = whisper_language_for(language)
    if whisper_language is None:
        return None
    try:
        return processor.get_decoder_prompt_ids(language=whisper_language, task=task)
    except ValueError:
        print(
            f"Warning: Whisper processor does not know language '{whisper_language}'. "
            "Generating without a forced language prompt."
        )
        return None


def load_prediction_model(model_dir: Path):
    from transformers import WhisperForConditionalGeneration

    adapter_config = model_dir / "adapter_config.json"
    if adapter_config.exists():
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(model_dir)
        base_model = WhisperForConditionalGeneration.from_pretrained(
            peft_config.base_model_name_or_path
        )
        return PeftModel.from_pretrained(base_model, model_dir)

    return WhisperForConditionalGeneration.from_pretrained(model_dir)


def iter_batches_by_language(dataset, batch_size: int, feature_extractor):
    collator = PredictionCollator(feature_extractor=feature_extractor)
    current_language = None
    current_features = []

    for sample in dataset:
        if current_language is None:
            current_language = sample["language"]
        if (
            sample["language"] != current_language
            or len(current_features) >= batch_size
        ):
            yield current_language, collator(current_features)
            current_language = sample["language"]
            current_features = []
        current_features.append(sample)

    if current_features:
        yield current_language, collator(current_features)


def predict(args):
    import torch
    from tqdm import tqdm
    from transformers import WhisperProcessor

    model_dir = Path(args.model_dir)
    test_ids = read_test_ids(Path(args.test_csv))
    ids_by_language = group_ids_by_language(test_ids)

    processor = WhisperProcessor.from_pretrained(model_dir)
    model = load_prediction_model(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    predictions = {}
    with torch.no_grad():
        for language, ids in sorted(ids_by_language.items()):
            remaining_ids = set(ids)
            for split_name in args.lookup_splits:
                if not remaining_ids:
                    break
                dataset = build_unlabeled_split(
                    dataset_name=args.dataset_name,
                    language=language,
                    ids=remaining_ids,
                    split_name=split_name,
                    streaming=args.streaming,
                )
                dataset = preprocess_unlabeled_dataset(
                    dataset,
                    processor.feature_extractor,
                )
                description = f"Transcribing {language}/{split_name}"
                for _, batch in tqdm(
                    iter_batches_by_language(
                        dataset,
                        args.eval_batch_size,
                        processor.feature_extractor,
                    ),
                    desc=description,
                ):
                    input_features = batch["input_features"].to(device)
                    prompt_ids = decoder_prompt_ids(processor, language, args.task)
                    generation_kwargs = {
                        "max_new_tokens": args.max_new_tokens,
                    }
                    if prompt_ids is not None:
                        generation_kwargs["forced_decoder_ids"] = prompt_ids
                    generated_ids = model.generate(input_features, **generation_kwargs)
                    texts = processor.batch_decode(
                        generated_ids,
                        skip_special_tokens=True,
                    )
                    predictions.update(dict(zip(batch["ids"], texts)))
                    remaining_ids.difference_update(batch["ids"])
                    if not remaining_ids:
                        break

    missing_ids = [sample_id for sample_id in test_ids if sample_id not in predictions]
    if missing_ids:
        missing_preview = ", ".join(missing_ids[:10])
        raise RuntimeError(
            f"Could not find audio for {len(missing_ids)} test IDs. "
            f"First missing IDs: {missing_preview}. "
            "Try adding more --lookup_splits."
        )

    output_path = Path(args.submission_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "transcription"])
        writer.writeheader()
        for sample_id in test_ids:
            writer.writerow({"ID": sample_id, "transcription": predictions[sample_id]})

    print(f"Wrote submission file to {output_path}")


def add_shared_args(parser):
    parser.add_argument("--dataset_name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--streaming", type=parse_bool, default=True)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train and test Whisper locally for the Zindi Google WAXAL ASR challenge."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    cache_parser = subparsers.add_parser(
        "cache",
        help="Download/cache only the WAXAL ASR languages present in Train.csv.",
    )
    add_shared_args(cache_parser)
    cache_parser.add_argument("--train_csv", default="Train.csv")
    cache_parser.add_argument(
        "--splits",
        type=split_csv_arg,
        default=["train", "validation"],
        help="Comma-separated WAXAL splits to cache.",
    )
    cache_parser.set_defaults(func=cache_dataset)

    train_parser = subparsers.add_parser("train", help="Fine-tune locally on Train.csv.")
    add_shared_args(train_parser)
    train_parser.add_argument("--train_csv", default="Train.csv")
    train_parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    train_parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    train_parser.add_argument("--max_steps", type=int, default=1000)
    train_parser.add_argument("--max_train_samples", type=int, default=None)
    train_parser.add_argument("--max_eval_samples", type=int, default=None)
    train_parser.add_argument("--train_batch_size", type=int, default=4)
    train_parser.add_argument("--eval_batch_size", type=int, default=4)
    train_parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    train_parser.add_argument("--learning_rate", type=float, default=1e-5)
    train_parser.add_argument("--warmup_steps", type=int, default=50)
    train_parser.add_argument("--save_steps", type=int, default=250)
    train_parser.add_argument(
        "--evaluation_strategy",
        choices=["no", "steps", "epoch"],
        default="steps",
    )
    train_parser.add_argument("--eval_steps", type=int, default=250)
    train_parser.add_argument("--logging_steps", type=int, default=25)
    train_parser.add_argument("--predict_with_generate", type=parse_bool, default=False)
    train_parser.add_argument("--generation_max_length", type=int, default=225)
    train_parser.add_argument("--optim", default="adamw_torch")
    train_parser.add_argument("--fp16", type=parse_bool, default=False)
    train_parser.add_argument("--gradient_checkpointing", type=parse_bool, default=True)
    train_parser.add_argument("--use_peft", type=parse_bool, default=False)
    train_parser.add_argument("--load_in_8bit", type=parse_bool, default=False)
    train_parser.add_argument("--report_to", default="none")
    train_parser.add_argument("--wandb_project", default="hack_waxal")
    train_parser.add_argument("--wandb_run_name", default=None)
    train_parser.add_argument("--load_best_model_at_end", type=parse_bool, default=True)
    train_parser.add_argument("--resume_from_checkpoint", default=None)
    train_parser.set_defaults(func=train)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Generate a local Zindi submission CSV from Test.csv.",
    )
    add_shared_args(predict_parser)
    predict_parser.add_argument("--test_csv", default="Test.csv")
    predict_parser.add_argument("--model_dir", default=DEFAULT_OUTPUT_DIR)
    predict_parser.add_argument("--submission_path", default=DEFAULT_SUBMISSION_PATH)
    predict_parser.add_argument(
        "--lookup_splits",
        type=split_csv_arg,
        default=["test", "unlabeled", "validation", "train"],
        help="Comma-separated WAXAL splits to search for Test.csv IDs.",
    )
    predict_parser.add_argument("--eval_batch_size", type=int, default=4)
    predict_parser.add_argument("--max_new_tokens", type=int, default=225)
    predict_parser.set_defaults(func=predict)

    return parser


def main():
    load_local_env()
    configure_huggingface_timeouts()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
