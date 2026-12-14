from __future__ import annotations

import os
import random
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class MCQSample:
    id: str
    question: str
    choices: dict[str, str]
    answer: str
    domain: str


LOCAL_BANK: list[MCQSample] = [
    MCQSample("local_001", "Which planet is known as the Red Planet?", {"A": "Venus", "B": "Mars", "C": "Jupiter", "D": "Mercury"}, "B", "science"),
    MCQSample("local_002", "What is 7 + 5?", {"A": "10", "B": "11", "C": "12", "D": "13"}, "C", "math"),
    MCQSample("local_003", "Which gas do plants mainly absorb for photosynthesis?", {"A": "Oxygen", "B": "Nitrogen", "C": "Carbon dioxide", "D": "Helium"}, "C", "science"),
    MCQSample("local_004", "Who wrote the play Romeo and Juliet?", {"A": "William Shakespeare", "B": "Charles Dickens", "C": "Jane Austen", "D": "Mark Twain"}, "A", "literature"),
    MCQSample("local_005", "What is the capital of France?", {"A": "Berlin", "B": "Madrid", "C": "Paris", "D": "Rome"}, "C", "geography"),
    MCQSample("local_006", "Which organ pumps blood through the human body?", {"A": "Liver", "B": "Heart", "C": "Lung", "D": "Kidney"}, "B", "biology"),
    MCQSample("local_007", "What is the largest ocean on Earth?", {"A": "Atlantic", "B": "Indian", "C": "Arctic", "D": "Pacific"}, "D", "geography"),
    MCQSample("local_008", "What is 9 times 6?", {"A": "45", "B": "54", "C": "63", "D": "72"}, "B", "math"),
    MCQSample("local_009", "Which metal has the chemical symbol Fe?", {"A": "Iron", "B": "Gold", "C": "Silver", "D": "Copper"}, "A", "science"),
    MCQSample("local_010", "In computing, what does CPU stand for?", {"A": "Central Process Unit", "B": "Computer Power Utility", "C": "Central Processing Unit", "D": "Control Program Unit"}, "C", "computing"),
    MCQSample("local_011", "Which language is primarily spoken in Brazil?", {"A": "Spanish", "B": "Portuguese", "C": "French", "D": "Italian"}, "B", "geography"),
    MCQSample("local_012", "What is the freezing point of water at sea level?", {"A": "0°C", "B": "10°C", "C": "32°C", "D": "100°C"}, "A", "science"),
    MCQSample("local_013", "Which number is prime?", {"A": "21", "B": "27", "C": "29", "D": "33"}, "C", "math"),
    MCQSample("local_014", "Which animal is a mammal?", {"A": "Shark", "B": "Eagle", "C": "Dolphin", "D": "Frog"}, "C", "biology"),
    MCQSample("local_015", "Who painted the Mona Lisa?", {"A": "Vincent van Gogh", "B": "Leonardo da Vinci", "C": "Pablo Picasso", "D": "Claude Monet"}, "B", "art"),
    MCQSample("local_016", "Which continent is Egypt mostly located in?", {"A": "Africa", "B": "Asia", "C": "Europe", "D": "South America"}, "A", "geography"),
    MCQSample("local_017", "What is the square root of 81?", {"A": "7", "B": "8", "C": "9", "D": "10"}, "C", "math"),
    MCQSample("local_018", "Which force pulls objects toward Earth?", {"A": "Friction", "B": "Magnetism", "C": "Gravity", "D": "Buoyancy"}, "C", "physics"),
    MCQSample("local_019", "Which punctuation mark usually ends a question?", {"A": "Comma", "B": "Question mark", "C": "Colon", "D": "Hyphen"}, "B", "language"),
    MCQSample("local_020", "Which month has 28 days in a common year?", {"A": "February", "B": "April", "C": "June", "D": "September"}, "A", "general"),
]

OOD_BANK: list[MCQSample] = [
    MCQSample("ood_001", "A recipe calls for 3 cups of flour and you double it. How many cups are needed?", {"A": "3", "B": "4", "C": "5", "D": "6"}, "D", "word_math"),
    MCQSample("ood_002", "In a traffic light, which color usually means stop?", {"A": "Green", "B": "Yellow", "C": "Red", "D": "Blue"}, "C", "commonsense"),
    MCQSample("ood_003", "Which file extension is commonly used for Python source code?", {"A": ".py", "B": ".html", "C": ".jpg", "D": ".csv"}, "A", "computing"),
    MCQSample("ood_004", "If all bloops are razzies and all razzies are lazzies, what are bloops?", {"A": "Always lazzies", "B": "Never lazzies", "C": "Sometimes not razzies", "D": "Only numbers"}, "A", "logic"),
    MCQSample("ood_005", "Which object is most likely used to measure temperature?", {"A": "Ruler", "B": "Thermometer", "C": "Scale", "D": "Compass"}, "B", "commonsense"),
    MCQSample("ood_006", "A store item costs $5 and you buy three. What is the total?", {"A": "$8", "B": "$10", "C": "$15", "D": "$20"}, "C", "word_math"),
]


def _take(samples: list[MCQSample], n: int, label: str) -> list[MCQSample]:
    if n > len(samples):
        raise ValueError(f"Requested {n} {label} samples but only {len(samples)} are available")
    return samples[:n]


def load_local_splits(cfg: dict) -> dict[str, list[MCQSample]]:
    data_cfg = cfg["data"]
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    samples = list(LOCAL_BANK)
    rng.shuffle(samples)

    train_n = int(data_cfg["train_size"])
    val_n = int(data_cfg["validation_size"])
    test_n = int(data_cfg["test_size"])
    ood_n = int(data_cfg["ood_size"])

    train = _take(samples, train_n, "train")
    validation = _take(samples[train_n:], val_n, "validation")
    test = _take(samples[train_n + val_n :], test_n, "test")

    ood_samples = list(OOD_BANK)
    rng.shuffle(ood_samples)
    ood = _take(ood_samples, ood_n, "ood")

    assert_no_overlap({"train": train, "validation": validation, "test": test, "ood": ood})
    return {"train": train, "validation": validation, "test": test, "ood": ood}


@contextmanager
def _temporary_hf_endpoint(endpoint: str | None):
    old = os.environ.get("HF_ENDPOINT")
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint.rstrip("/")
    elif "HF_ENDPOINT" in os.environ:
        del os.environ["HF_ENDPOINT"]
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ["HF_ENDPOINT"] = old


@contextmanager
def _temporary_hf_offline(enabled: bool):
    from datasets import config as datasets_config
    from huggingface_hub import constants as hf_constants

    old_hub_env = os.environ.get("HF_HUB_OFFLINE")
    old_datasets_env = os.environ.get("HF_DATASETS_OFFLINE")
    old_datasets_flag = datasets_config.HF_DATASETS_OFFLINE
    old_hub_flag = hf_constants.HF_HUB_OFFLINE
    if enabled:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        datasets_config.HF_DATASETS_OFFLINE = True
        hf_constants.HF_HUB_OFFLINE = True
    try:
        yield
    finally:
        datasets_config.HF_DATASETS_OFFLINE = old_datasets_flag
        hf_constants.HF_HUB_OFFLINE = old_hub_flag
        if old_hub_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old_hub_env
        if old_datasets_env is None:
            os.environ.pop("HF_DATASETS_OFFLINE", None)
        else:
            os.environ["HF_DATASETS_OFFLINE"] = old_datasets_env


def _load_hf_dataset_with_mirror(
    dataset_name: str,
    config_name: str,
    split: str,
    *,
    cache_dir: str | None,
    local_files_only: bool,
    mirror: str | None,
    prefer_local_cache: bool = True,
):
    from datasets import DownloadConfig, load_dataset

    attempts: list[tuple[str | None, bool]] = []
    if prefer_local_cache or local_files_only:
        attempts.append((None, True))
    if not local_files_only:
        attempts.append((None, False))
        if mirror:
            attempts.append((mirror, False))

    errors: list[str] = []
    seen: set[tuple[str | None, bool]] = set()
    for endpoint, attempt_local_only in attempts:
        if (endpoint, attempt_local_only) in seen:
            continue
        seen.add((endpoint, attempt_local_only))
        try:
            with _temporary_hf_endpoint(endpoint), _temporary_hf_offline(attempt_local_only):
                return load_dataset(
                    dataset_name,
                    config_name,
                    split=split,
                    cache_dir=cache_dir,
                    download_config=DownloadConfig(local_files_only=attempt_local_only),
                )
        except Exception as exc:
            name = endpoint or "huggingface.co"
            mode = "local-cache" if attempt_local_only else "online"
            errors.append(f"{name} ({mode}): {type(exc).__name__}: {exc}")
    raise RuntimeError(
        f"Could not load {dataset_name}/{config_name}/{split}. Attempts:\n" + "\n".join(errors)
    )



def _answer_to_letter(answer) -> str:
    if isinstance(answer, int):
        return "ABCD"[answer]
    text = str(answer).strip()
    if text in {"0", "1", "2", "3"}:
        return "ABCD"[int(text)]
    text = text.upper()
    if text in {"A", "B", "C", "D"}:
        return text
    raise ValueError(f"Unsupported MMLU answer value: {answer!r}")


def _mmlu_rows_to_samples(rows, *, subject: str, split: str) -> list[MCQSample]:
    samples: list[MCQSample] = []
    for idx, row in enumerate(rows):
        choices = list(row["choices"])
        if len(choices) != 4:
            continue
        sample_subject = str(row.get("subject") or subject)
        samples.append(
            MCQSample(
                id=f"mmlu:{subject}:{split}:{idx}",
                question=str(row["question"]),
                choices={letter: str(choice) for letter, choice in zip(["A", "B", "C", "D"], choices, strict=True)},
                answer=_answer_to_letter(row["answer"]),
                domain=sample_subject,
            )
        )
    return samples


def _shuffled_take(samples: list[MCQSample], n: int, label: str, rng: random.Random) -> list[MCQSample]:
    shuffled = list(samples)
    rng.shuffle(shuffled)
    return _take(shuffled, n, label)


def load_mmlu_splits(cfg: dict) -> dict[str, list[MCQSample]]:
    data_cfg = cfg["data"]
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)

    dataset_name = str(data_cfg.get("hf_dataset", "cais/mmlu"))
    subjects_raw = data_cfg.get("subjects", data_cfg.get("subject", "high_school_geography"))
    ood_subjects_raw = data_cfg.get("ood_subjects", data_cfg.get("ood_subject", "conceptual_physics"))
    subjects = [str(subjects_raw)] if isinstance(subjects_raw, str) else [str(s) for s in subjects_raw]
    ood_subjects = [str(ood_subjects_raw)] if isinstance(ood_subjects_raw, str) else [str(s) for s in ood_subjects_raw]
    cache_dir = data_cfg.get("cache_dir")
    local_files_only = bool(data_cfg.get("local_files_only", False))
    prefer_local_cache = bool(data_cfg.get("prefer_local_cache", True))
    mirror = data_cfg.get("hf_mirror", "https://hf-mirror.com")

    train_n = int(data_cfg["train_size"])
    val_n = int(data_cfg["validation_size"])
    test_n = int(data_cfg["test_size"])
    ood_n = int(data_cfg["ood_size"])

    trainval: list[MCQSample] = []
    test_pool: list[MCQSample] = []
    for subject in subjects:
        dev_rows = _load_hf_dataset_with_mirror(
            dataset_name,
            subject,
            "dev",
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            mirror=mirror,
            prefer_local_cache=prefer_local_cache,
        )
        validation_rows = _load_hf_dataset_with_mirror(
            dataset_name,
            subject,
            "validation",
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            mirror=mirror,
            prefer_local_cache=prefer_local_cache,
        )
        test_rows = _load_hf_dataset_with_mirror(
            dataset_name,
            subject,
            "test",
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            mirror=mirror,
            prefer_local_cache=prefer_local_cache,
        )
        trainval.extend(_mmlu_rows_to_samples(dev_rows, subject=subject, split="dev"))
        trainval.extend(_mmlu_rows_to_samples(validation_rows, subject=subject, split="validation"))
        test_pool.extend(_mmlu_rows_to_samples(test_rows, subject=subject, split="test"))

    ood_pool: list[MCQSample] = []
    for ood_subject in ood_subjects:
        ood_rows = _load_hf_dataset_with_mirror(
            dataset_name,
            ood_subject,
            "test",
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            mirror=mirror,
            prefer_local_cache=prefer_local_cache,
        )
        ood_pool.extend(_mmlu_rows_to_samples(ood_rows, subject=ood_subject, split="test"))

    rng.shuffle(trainval)

    if train_n + val_n > len(trainval):
        raise ValueError(
            f"MMLU subjects {subjects!r} have only {len(trainval)} dev+validation rows; "
            f"requested train+validation={train_n + val_n}."
        )

    train = trainval[:train_n]
    validation = trainval[train_n : train_n + val_n]
    test = _shuffled_take(test_pool, test_n, "test", rng)
    ood = _shuffled_take(ood_pool, ood_n, "ood", rng)

    assert_no_overlap({"train": train, "validation": validation, "test": test, "ood": ood})
    return {"train": train, "validation": validation, "test": test, "ood": ood}


def load_splits(cfg: dict) -> dict[str, list[MCQSample]]:
    dataset_name = cfg["data"]["dataset"]
    if dataset_name == "local_mini_mcq":
        return load_local_splits(cfg)
    if dataset_name in {"mmlu", "cais_mmlu"}:
        return load_mmlu_splits(cfg)
    raise NotImplementedError(
        f"Dataset {dataset_name!r} is not implemented in this offline pilot. "
        "Use local_mini_mcq or mmlu."
    )


def assert_no_overlap(splits: dict[str, Iterable[MCQSample]]) -> None:
    seen: dict[str, str] = {}
    for split_name, samples in splits.items():
        for sample in samples:
            if sample.id in seen:
                raise AssertionError(f"Sample {sample.id} appears in both {seen[sample.id]} and {split_name}")
            seen[sample.id] = split_name


def split_ids(splits: dict[str, list[MCQSample]]) -> dict[str, list[str]]:
    return {name: [sample.id for sample in samples] for name, samples in splits.items()}
