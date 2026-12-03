#!/usr/bin/env python3
"""Reproducible APE/OPRO prompt-optimization study runner.

This script:
- downloads and loads LMentry, BIG-Bench Hard (BBH), and BIG-Bench Extra Hard (BBEH)
- creates fixed development/test splits
- evaluates original, human, one-shot AI, APE-style, and OPRO-style prompts
- optimizes separately for every task x target-model pair
- checkpoints prompts, responses, scores, retries, usage, and latency to SQLite
- resumes safely and exports analysis-ready CSV/JSONL files

Python 3.11+ is recommended.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import shutil
import sqlite3
import sys
import textwrap
import time
import traceback
import urllib.request
import uuid
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

try:
    from openai import AsyncOpenAI
except ImportError:  # pragma: no cover - handled by validate command
    AsyncOpenAI = None  # type: ignore[assignment]

try:
    from anthropic import AsyncAnthropic
except ImportError:  # pragma: no cover
    AsyncAnthropic = None  # type: ignore[assignment]

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]


SCRIPT_VERSION = "1.2.0"
UTC = timezone.utc
LOCAL_HOME_PATH_RE = re.compile(
    r"(?i)(?:[A-Z]:\\Users\\[^\\/\s]+(?:\\[^\\/\s]+)*|/(?:home|Users)/[^/\s]+(?:/[^/\s]+)*)"
)
PRIVATE_ORGANIZATION_ID_RE = re.compile(r"(?i)\borg-[A-Za-z0-9_-]{16,}\b")
PRIVATE_PROJECT_ID_RE = re.compile(r"(?i)\bproj_[A-Za-z0-9_-]{16,}\b")

REPOSITORIES = {
    "lmentry": {
        "url": "https://codeload.github.com/aviaefrat/lmentry/zip/refs/heads/main",
        "root_hint": "lmentry-main",
    },
    "bbh": {
        "url": "https://codeload.github.com/suzgunmirac/BIG-Bench-Hard/zip/refs/heads/main",
        "root_hint": "BIG-Bench-Hard-main",
    },
    "bbeh": {
        "url": "https://codeload.github.com/google-deepmind/bbeh/zip/refs/heads/main",
        "root_hint": "bbeh-main",
    },
}

METHODS = ("original", "human", "one_shot", "ape", "opro")

# Official BBEH evaluation suffix from Appendix B/C of Kazemi et al. (2025).
# The released task JSON files do not include this suffix, but the benchmark
# authors appended it to every question before calling the evaluated model.
BBEH_OFFICIAL_EVALUATION_SUFFIX = textwrap.dedent(
    """
    Think step by step, and when you provide the final answer, please use the
    prefix "The answer is:" without any modification, and provide the answer
    directly, with no formatting, no bolding, and no markup. For instance:
    "The answer is: 42" or "The answer is: yes". If the question is multiple
    choice with a single correct answer, the final answer must only be the letter
    corresponding to the correct answer. For example, "The answer is: (a)".
    """
).strip()


class StudyError(RuntimeError):
    """Base exception for study runner errors."""


class ValidationError(StudyError):
    """Raised when the protocol or local benchmark files are invalid."""


class ModelCallFailed(StudyError):
    """Raised after all retries for a model request fail."""

    def __init__(self, message: str, *, last_call_id: str | None = None):
        super().__init__(message)
        self.last_call_id = last_call_id


class StudyBudgetReached(StudyError):
    """Raised when the per-invocation API call safety limit is reached."""


@dataclass(frozen=True)
class Example:
    benchmark: str
    task: str
    example_id: str
    input_text: str
    target: str
    raw: dict[str, Any]
    stratum: str | None = None

    @property
    def key(self) -> str:
        return f"{self.benchmark}:{self.task}:{self.example_id}"


@dataclass
class ApiUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass
class ApiResult:
    text: str
    provider: str
    requested_model: str
    actual_model: str | None
    response_id: str | None
    finish_reason: str | None
    usage: ApiUsage
    raw_response: dict[str, Any]


@dataclass
class ScoreResult:
    correct: bool
    normalized_prediction: str
    normalized_reference: str
    scorer_name: str
    certainty: int | None = None


@dataclass
class PromptRecord:
    prompt_id: str
    run_id: str
    benchmark: str
    task: str
    target_key: str
    target_provider: str
    target_model: str
    method: str
    candidate_index: int
    prompt_text: str
    optimizer_call_id: str | None = None
    duplicate_of_prompt_id: str | None = None
    selected: bool = False
    dev_correct: int | None = None
    dev_total: int | None = None
    dev_excluded: int | None = None
    dev_accuracy: float | None = None
    eligible: bool | None = None


@dataclass
class RunFilters:
    targets: set[str] | None = None
    task_keys: set[str] | None = None
    allow_missing_human: bool = False
    max_new_api_calls: int | None = None


@dataclass
class InvocationBudget:
    maximum: int | None
    used: int = 0

    def consume(self) -> None:
        if self.maximum is not None and self.used >= self.maximum:
            raise StudyBudgetReached(
                f"This invocation reached its safety limit of {self.maximum} new API calls. "
                "Run the same command again to resume."
            )
        self.used += 1


def utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_private_metadata(text: str) -> str:
    text = LOCAL_HOME_PATH_RE.sub("<LOCAL_PATH>", text)
    text = PRIVATE_ORGANIZATION_ID_RE.sub("<ORGANIZATION_ID>", text)
    return PRIVATE_PROJECT_ID_RE.sub("<PROJECT_ID>", text)


def portable_relative_path(value: str | Path, base: Path) -> str:
    path = Path(value)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return Path(os.path.relpath(path, start=base)).as_posix()
    except ValueError:
        return path.name


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def stable_int_seed(*parts: str | int) -> int:
    payload = "\x1f".join(str(part) for part in parts)
    return int(sha256_text(payload)[:16], 16)


def to_jsonable(value: Any) -> Any:
    """Best-effort conversion of SDK response objects to JSON-safe data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return to_jsonable(value.model_dump(mode="json"))
        except TypeError:
            return to_jsonable(value.model_dump())
    if hasattr(value, "to_dict"):
        try:
            return to_jsonable(value.to_dict())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return {
            str(k): to_jsonable(v)
            for k, v in vars(value).items()
            if not str(k).startswith("_")
        }
    return str(value)


def get_nested(obj: Any, *names: str, default: Any = None) -> Any:
    current = obj
    for name in names:
        if current is None:
            return default
        if isinstance(current, Mapping):
            current = current.get(name, default)
        else:
            current = getattr(current, name, default)
    return current


def truncate_middle(text: str, maximum: int) -> str:
    if len(text) <= maximum:
        return text
    if maximum < 40:
        return text[:maximum]
    left = maximum // 2 - 10
    right = maximum - left - 22
    return text[:left] + "\n...[TRUNCATED]...\n" + text[-right:]


def clean_generated_prompt(text: str) -> str:
    value = text.strip()
    fenced = re.fullmatch(r"```(?:text|markdown|md)?\s*(.*?)\s*```", value, flags=re.S | re.I)
    if fenced:
        value = fenced.group(1).strip()
    tagged = re.search(r"<PROMPT>\s*(.*?)\s*</PROMPT>", value, flags=re.S | re.I)
    if tagged:
        value = tagged.group(1).strip()
    prefixes = (
        "candidate prompt:",
        "optimized prompt:",
        "system prompt:",
        "prompt:",
    )
    lowered = value.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            value = value[len(prefix):].strip()
            break
    return value.strip()


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValidationError(f"Missing YAML file: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise ValidationError(f"Could not read valid YAML from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"Expected a YAML mapping in {path}")
    return data


def resolve_path(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def configured_dataset_files(config: dict[str, Any]) -> dict[str, Path]:
    """Return the selected task files keyed by benchmark:task."""
    try:
        root = Path(config["paths"]["benchmark_root"])
        tasks = config.get("tasks", [])
    except (KeyError, TypeError):
        return {}
    files: dict[str, Path] = {}
    for entry in tasks:
        if not isinstance(entry, Mapping):
            continue
        benchmark = str(entry.get("benchmark", "")).lower().strip()
        task = str(entry.get("name", "")).strip()
        if not benchmark or not task:
            continue
        if benchmark == "lmentry":
            file_path = root / "lmentry" / "data" / f"{task}.json"
        elif benchmark == "bbh":
            file_path = root / "bbh" / "bbh" / f"{task}.json"
        elif benchmark == "bbeh":
            folder = task if task.startswith("bbeh_") else f"bbeh_{task}"
            file_path = root / "bbeh" / "bbeh" / "benchmark_tasks" / folder / "task.json"
        else:
            continue
        files[f"{benchmark}:{task}"] = file_path
    return files


def compute_dataset_file_hashes(config: dict[str, Any]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for key, file_path in configured_dataset_files(config).items():
        try:
            hashes[key] = sha256_file(file_path) if file_path.exists() else "missing"
        except OSError as exc:
            hashes[key] = f"unreadable:{type(exc).__name__}"
    return hashes


def freeze_provenance(config: dict[str, Any]) -> None:
    """Capture mutable external inputs so a run cannot silently mix versions."""
    human_path = Path(config["paths"]["human_prompts"])
    config["_human_prompts_sha256"] = (
        sha256_file(human_path) if human_path.exists() else "missing"
    )
    config["_dataset_files_sha256"] = compute_dataset_file_hashes(config)


def assert_frozen_provenance(config: dict[str, Any]) -> None:
    expected_human = config.get("_human_prompts_sha256")
    if expected_human is not None:
        human_path = Path(config["paths"]["human_prompts"])
        current_human = sha256_file(human_path) if human_path.exists() else "missing"
        if current_human != expected_human:
            raise ValidationError(
                "human_prompts.yaml changed after the protocol was loaded. Restart the command "
                "so a new run ID is created."
            )
    expected_datasets = config.get("_dataset_files_sha256")
    if expected_datasets is not None:
        current_datasets = compute_dataset_file_hashes(config)
        if current_datasets != expected_datasets:
            raise ValidationError(
                "One or more benchmark task files changed after the protocol was loaded. "
                "Restart the command so a new run ID is created."
            )


def load_config(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    if load_dotenv is not None:
        load_dotenv(config_path.parent / ".env", override=False)
    config = load_yaml(config_path)
    config["_config_path"] = str(config_path)
    config["_config_dir"] = str(config_path.parent)

    required_top = ["study_id", "seed", "paths", "models", "protocol", "tasks"]
    for key in required_top:
        if key not in config:
            raise ValidationError(f"Missing top-level config key: {key}")

    base = config_path.parent
    paths = config["paths"]
    for key in ("benchmark_root", "output_root", "human_prompts"):
        if key not in paths:
            raise ValidationError(f"Missing paths.{key}")
        paths[key] = str(resolve_path(base, paths[key]))

    tasks = config["tasks"]
    if not isinstance(tasks, list) or not tasks:
        raise ValidationError("tasks must be a non-empty YAML list")
    normalized_tasks: list[dict[str, str]] = []
    for entry in tasks:
        if not isinstance(entry, dict) or "benchmark" not in entry or "name" not in entry:
            raise ValidationError("Each task must have benchmark and name fields")
        benchmark = str(entry["benchmark"]).lower().strip()
        name = str(entry["name"]).strip()
        if benchmark not in {"lmentry", "bbh", "bbeh"}:
            raise ValidationError(f"Unsupported benchmark: {benchmark}")
        normalized_tasks.append({"benchmark": benchmark, "name": name})
    config["tasks"] = normalized_tasks

    protocol = config["protocol"]
    for key in ("development_examples", "test_examples", "ape_candidates", "opro_candidates"):
        if int(protocol.get(key, 0)) <= 0:
            raise ValidationError(f"protocol.{key} must be a positive integer")
        protocol[key] = int(protocol[key])

    # The official BBEH results append a fixed answer-format suffix to every
    # question. Default this to true so older config files remain correct.
    protocol["bbeh_official_suffix"] = bool(protocol.get("bbeh_official_suffix", True))
    if any(task["benchmark"] == "bbeh" for task in normalized_tasks):
        if not protocol["bbeh_official_suffix"]:
            raise ValidationError(
                "protocol.bbeh_official_suffix must be true when BBEH tasks are enabled; "
                "otherwise the run is not comparable to the official BBEH evaluation."
            )

    freeze_provenance(config)
    return config


def config_for_hash(config: dict[str, Any]) -> dict[str, Any]:
    cleaned = {k: v for k, v in config.items() if not k.startswith("_")}
    config_dir = Path(config.get("_config_dir", Path.cwd()))
    paths = cleaned.get("paths")
    if isinstance(paths, dict):
        for key, value in paths.items():
            if isinstance(value, (str, Path)):
                paths[key] = portable_relative_path(value, config_dir)
    provenance = dict(cleaned.get("provenance", {}))
    human_hash = config.get("_human_prompts_sha256")
    if human_hash is None:
        try:
            human_path = Path(config["paths"]["human_prompts"])
            human_hash = sha256_file(human_path) if human_path.exists() else "missing"
        except (KeyError, TypeError, OSError):
            human_hash = "unavailable"
    dataset_hashes = config.get("_dataset_files_sha256")
    if dataset_hashes is None:
        dataset_hashes = compute_dataset_file_hashes(config)
    provenance.update(
        {
            "runner_version": SCRIPT_VERSION,
            "human_prompts_sha256": str(human_hash),
            "dataset_files_sha256": dict(dataset_hashes),
        }
    )
    cleaned["provenance"] = provenance
    return cleaned


def make_run_id(config: dict[str, Any]) -> str:
    digest = sha256_text(canonical_json(config_for_hash(config)))[:12]
    study_id = re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(config["study_id"])).strip("-")
    return f"{study_id}-{digest}"


class StudyDB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path, timeout=60, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._create_schema()

    def close(self) -> None:
        self.conn.close()

    def _create_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                study_id TEXT NOT NULL,
                config_json TEXT NOT NULL,
                config_sha256 TEXT NOT NULL,
                script_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS examples (
                run_id TEXT NOT NULL,
                benchmark TEXT NOT NULL,
                task TEXT NOT NULL,
                example_id TEXT NOT NULL,
                example_key TEXT NOT NULL,
                split TEXT NOT NULL,
                input_text TEXT NOT NULL,
                target TEXT NOT NULL,
                raw_json TEXT NOT NULL,
                stratum TEXT,
                PRIMARY KEY (run_id, example_key),
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS api_calls (
                call_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                role TEXT NOT NULL,
                provider TEXT NOT NULL,
                requested_model TEXT NOT NULL,
                actual_model TEXT,
                response_id TEXT,
                benchmark TEXT,
                task TEXT,
                target_key TEXT,
                method TEXT,
                candidate_index INTEGER,
                split TEXT,
                example_key TEXT,
                attempt INTEGER NOT NULL,
                purpose TEXT NOT NULL,
                requested_at TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                success INTEGER NOT NULL,
                request_json TEXT NOT NULL,
                response_text TEXT,
                raw_response_json TEXT,
                finish_reason TEXT,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                cached_input_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                error_type TEXT,
                error_message TEXT,
                traceback_text TEXT,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );

            CREATE INDEX IF NOT EXISTS idx_api_calls_context
            ON api_calls(run_id, benchmark, task, target_key, method, candidate_index);

            CREATE TABLE IF NOT EXISTS prompts (
                prompt_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                benchmark TEXT NOT NULL,
                task TEXT NOT NULL,
                target_key TEXT NOT NULL,
                target_provider TEXT NOT NULL,
                target_model TEXT NOT NULL,
                method TEXT NOT NULL,
                candidate_index INTEGER NOT NULL,
                prompt_text TEXT NOT NULL,
                prompt_sha256 TEXT NOT NULL,
                prompt_chars INTEGER NOT NULL,
                optimizer_call_id TEXT,
                duplicate_of_prompt_id TEXT,
                generation_status TEXT NOT NULL DEFAULT 'complete',
                dev_correct INTEGER,
                dev_total INTEGER,
                dev_excluded INTEGER,
                dev_accuracy REAL,
                eligible INTEGER,
                selected INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(run_id, benchmark, task, target_key, method, candidate_index),
                FOREIGN KEY (run_id) REFERENCES runs(run_id),
                FOREIGN KEY (optimizer_call_id) REFERENCES api_calls(call_id)
            );

            CREATE INDEX IF NOT EXISTS idx_prompts_selection
            ON prompts(run_id, benchmark, task, target_key, method, selected);

            CREATE TABLE IF NOT EXISTS evaluations (
                evaluation_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                prompt_id TEXT NOT NULL,
                benchmark TEXT NOT NULL,
                task TEXT NOT NULL,
                target_key TEXT NOT NULL,
                method TEXT NOT NULL,
                candidate_index INTEGER NOT NULL,
                split TEXT NOT NULL,
                example_key TEXT NOT NULL,
                api_call_id TEXT,
                system_prompt TEXT NOT NULL,
                user_input TEXT NOT NULL,
                response_text TEXT,
                reference_text TEXT NOT NULL,
                normalized_prediction TEXT,
                normalized_reference TEXT,
                scorer_name TEXT,
                correct INTEGER,
                certainty INTEGER,
                excluded INTEGER NOT NULL DEFAULT 0,
                exclusion_reason TEXT,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                cached_input_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, prompt_id, split, example_key),
                FOREIGN KEY (run_id) REFERENCES runs(run_id),
                FOREIGN KEY (prompt_id) REFERENCES prompts(prompt_id),
                FOREIGN KEY (api_call_id) REFERENCES api_calls(call_id)
            );

            CREATE INDEX IF NOT EXISTS idx_evaluations_analysis
            ON evaluations(run_id, benchmark, task, target_key, method, split);
            """
        )
        self.conn.commit()

    def register_run(self, run_id: str, config: dict[str, Any]) -> None:
        now = utc_now()
        clean_config = config_for_hash(config)
        config_json = canonical_json(clean_config)
        config_hash = sha256_text(config_json)
        existing = self.conn.execute(
            "SELECT config_sha256 FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if existing and existing["config_sha256"] != config_hash:
            raise ValidationError(
                "The run ID exists with a different protocol. Change study_id or restore the original config."
            )
        self.conn.execute(
            """
            INSERT INTO runs(run_id, study_id, config_json, config_sha256, script_version, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET updated_at=excluded.updated_at
            """,
            (
                run_id,
                str(config["study_id"]),
                config_json,
                config_hash,
                SCRIPT_VERSION,
                now,
                now,
            ),
        )
        self.conn.commit()

    def upsert_example(self, run_id: str, example: Example, split: str) -> None:
        self.conn.execute(
            """
            INSERT INTO examples(
                run_id, benchmark, task, example_id, example_key, split,
                input_text, target, raw_json, stratum
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, example_key) DO UPDATE SET
                split=excluded.split,
                input_text=excluded.input_text,
                target=excluded.target,
                raw_json=excluded.raw_json,
                stratum=excluded.stratum
            """,
            (
                run_id,
                example.benchmark,
                example.task,
                example.example_id,
                example.key,
                split,
                example.input_text,
                example.target,
                canonical_json(example.raw),
                example.stratum,
            ),
        )
        self.conn.commit()

    def get_saved_splits(self, run_id: str, benchmark: str, task: str) -> dict[str, list[str]]:
        rows = self.conn.execute(
            """
            SELECT example_key, split FROM examples
            WHERE run_id=? AND benchmark=? AND task=?
            ORDER BY example_key
            """,
            (run_id, benchmark, task),
        ).fetchall()
        result: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            result[row["split"]].append(row["example_key"])
        return dict(result)

    def get_cached_successful_api_call(
        self,
        *,
        run_id: str,
        role: str,
        provider: str,
        requested_model: str,
        context: dict[str, Any],
        purpose: str,
        request_data: dict[str, Any],
    ) -> tuple[ApiResult, str, float] | None:
        """Return an identical successful call, if one was checkpointed already.

        This protects expensive target evaluations from the narrow crash window between
        saving the provider response and saving the downstream score row.
        """
        row = self.conn.execute(
            """
            SELECT * FROM api_calls
            WHERE run_id=? AND role=? AND provider=? AND requested_model=?
              AND purpose=? AND request_json=? AND success=1
              AND benchmark IS ? AND task IS ? AND target_key IS ? AND method IS ?
              AND candidate_index IS ? AND split IS ? AND example_key IS ?
            ORDER BY requested_at DESC, call_id DESC
            LIMIT 1
            """,
            (
                run_id,
                role,
                provider,
                requested_model,
                purpose,
                canonical_json(request_data),
                context.get("benchmark"),
                context.get("task"),
                context.get("target_key"),
                context.get("method"),
                context.get("candidate_index"),
                context.get("split"),
                context.get("example_key"),
            ),
        ).fetchone()
        if row is None:
            return None
        raw_response: dict[str, Any] = {}
        if row["raw_response_json"]:
            try:
                parsed = json.loads(row["raw_response_json"])
                if isinstance(parsed, dict):
                    raw_response = parsed
                else:
                    raw_response = {"value": parsed}
            except json.JSONDecodeError:
                raw_response = {"unparsed": row["raw_response_json"]}
        result = ApiResult(
            text=str(row["response_text"] or ""),
            provider=str(row["provider"]),
            requested_model=str(row["requested_model"]),
            actual_model=row["actual_model"],
            response_id=row["response_id"],
            finish_reason=row["finish_reason"],
            usage=ApiUsage(
                input_tokens=int(row["input_tokens"] or 0),
                output_tokens=int(row["output_tokens"] or 0),
                total_tokens=int(row["total_tokens"] or 0),
                cached_input_tokens=int(row["cached_input_tokens"] or 0),
                reasoning_tokens=int(row["reasoning_tokens"] or 0),
            ),
            raw_response=raw_response,
        )
        return result, str(row["call_id"]), float(row["latency_ms"] or 0.0)

    def insert_api_call(
        self,
        *,
        call_id: str,
        run_id: str,
        role: str,
        provider: str,
        requested_model: str,
        actual_model: str | None,
        response_id: str | None,
        context: dict[str, Any],
        attempt: int,
        purpose: str,
        requested_at: str,
        latency_ms: float,
        success: bool,
        request_data: dict[str, Any],
        result: ApiResult | None,
        error: BaseException | None,
    ) -> None:
        usage = result.usage if result else ApiUsage()
        traceback_text = None
        if error is not None:
            traceback_text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        self.conn.execute(
            """
            INSERT INTO api_calls(
                call_id, run_id, role, provider, requested_model, actual_model, response_id,
                benchmark, task, target_key, method, candidate_index, split, example_key,
                attempt, purpose, requested_at, latency_ms, success, request_json,
                response_text, raw_response_json, finish_reason,
                input_tokens, output_tokens, total_tokens, cached_input_tokens, reasoning_tokens,
                error_type, error_message, traceback_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                call_id,
                run_id,
                role,
                provider,
                requested_model,
                actual_model,
                response_id,
                context.get("benchmark"),
                context.get("task"),
                context.get("target_key"),
                context.get("method"),
                context.get("candidate_index"),
                context.get("split"),
                context.get("example_key"),
                attempt,
                purpose,
                requested_at,
                latency_ms,
                1 if success else 0,
                canonical_json(request_data),
                result.text if result else None,
                canonical_json(result.raw_response) if result else None,
                result.finish_reason if result else None,
                usage.input_tokens,
                usage.output_tokens,
                usage.total_tokens,
                usage.cached_input_tokens,
                usage.reasoning_tokens,
                type(error).__name__ if error else None,
                sanitize_private_metadata(str(error)) if error else None,
                sanitize_private_metadata(traceback_text) if traceback_text else None,
            ),
        )
        self.conn.commit()

    def get_prompt(
        self,
        run_id: str,
        benchmark: str,
        task: str,
        target_key: str,
        method: str,
        candidate_index: int,
    ) -> PromptRecord | None:
        row = self.conn.execute(
            """
            SELECT * FROM prompts
            WHERE run_id=? AND benchmark=? AND task=? AND target_key=? AND method=? AND candidate_index=?
            """,
            (run_id, benchmark, task, target_key, method, candidate_index),
        ).fetchone()
        return self._row_to_prompt(row) if row else None

    def list_prompts(
        self,
        run_id: str,
        benchmark: str,
        task: str,
        target_key: str,
        method: str,
    ) -> list[PromptRecord]:
        rows = self.conn.execute(
            """
            SELECT * FROM prompts
            WHERE run_id=? AND benchmark=? AND task=? AND target_key=? AND method=?
            ORDER BY candidate_index
            """,
            (run_id, benchmark, task, target_key, method),
        ).fetchall()
        return [self._row_to_prompt(row) for row in rows]

    def _row_to_prompt(self, row: sqlite3.Row) -> PromptRecord:
        return PromptRecord(
            prompt_id=row["prompt_id"],
            run_id=row["run_id"],
            benchmark=row["benchmark"],
            task=row["task"],
            target_key=row["target_key"],
            target_provider=row["target_provider"],
            target_model=row["target_model"],
            method=row["method"],
            candidate_index=int(row["candidate_index"]),
            prompt_text=row["prompt_text"],
            optimizer_call_id=row["optimizer_call_id"],
            duplicate_of_prompt_id=row["duplicate_of_prompt_id"],
            selected=bool(row["selected"]),
            dev_correct=row["dev_correct"],
            dev_total=row["dev_total"],
            dev_excluded=row["dev_excluded"],
            dev_accuracy=row["dev_accuracy"],
            eligible=None if row["eligible"] is None else bool(row["eligible"]),
        )

    def upsert_prompt(self, record: PromptRecord) -> None:
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO prompts(
                prompt_id, run_id, benchmark, task, target_key, target_provider, target_model,
                method, candidate_index, prompt_text, prompt_sha256, prompt_chars,
                optimizer_call_id, duplicate_of_prompt_id, generation_status,
                dev_correct, dev_total, dev_excluded, dev_accuracy, eligible, selected,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'complete', ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, benchmark, task, target_key, method, candidate_index) DO UPDATE SET
                prompt_text=excluded.prompt_text,
                prompt_sha256=excluded.prompt_sha256,
                prompt_chars=excluded.prompt_chars,
                optimizer_call_id=COALESCE(prompts.optimizer_call_id, excluded.optimizer_call_id),
                duplicate_of_prompt_id=excluded.duplicate_of_prompt_id,
                dev_correct=COALESCE(excluded.dev_correct, prompts.dev_correct),
                dev_total=COALESCE(excluded.dev_total, prompts.dev_total),
                dev_excluded=COALESCE(excluded.dev_excluded, prompts.dev_excluded),
                dev_accuracy=COALESCE(excluded.dev_accuracy, prompts.dev_accuracy),
                eligible=COALESCE(excluded.eligible, prompts.eligible),
                selected=MAX(prompts.selected, excluded.selected),
                updated_at=excluded.updated_at
            """,
            (
                record.prompt_id,
                record.run_id,
                record.benchmark,
                record.task,
                record.target_key,
                record.target_provider,
                record.target_model,
                record.method,
                record.candidate_index,
                record.prompt_text,
                sha256_text(record.prompt_text),
                len(record.prompt_text.strip()),
                record.optimizer_call_id,
                record.duplicate_of_prompt_id,
                record.dev_correct,
                record.dev_total,
                record.dev_excluded,
                record.dev_accuracy,
                None if record.eligible is None else (1 if record.eligible else 0),
                1 if record.selected else 0,
                now,
                now,
            ),
        )
        self.conn.commit()

    def update_prompt_dev_stats(
        self,
        prompt_id: str,
        *,
        correct: int,
        total: int,
        excluded: int,
        accuracy: float | None,
        eligible: bool,
    ) -> None:
        self.conn.execute(
            """
            UPDATE prompts SET dev_correct=?, dev_total=?, dev_excluded=?, dev_accuracy=?, eligible=?, updated_at=?
            WHERE prompt_id=?
            """,
            (correct, total, excluded, accuracy, 1 if eligible else 0, utc_now(), prompt_id),
        )
        self.conn.commit()

    def select_prompt(
        self,
        run_id: str,
        benchmark: str,
        task: str,
        target_key: str,
        method: str,
        prompt_id: str,
    ) -> None:
        self.conn.execute(
            """
            UPDATE prompts SET selected=0, updated_at=?
            WHERE run_id=? AND benchmark=? AND task=? AND target_key=? AND method=?
            """,
            (utc_now(), run_id, benchmark, task, target_key, method),
        )
        self.conn.execute(
            "UPDATE prompts SET selected=1, updated_at=? WHERE prompt_id=?",
            (utc_now(), prompt_id),
        )
        self.conn.commit()

    def get_selected_prompt(
        self,
        run_id: str,
        benchmark: str,
        task: str,
        target_key: str,
        method: str,
    ) -> PromptRecord | None:
        row = self.conn.execute(
            """
            SELECT * FROM prompts
            WHERE run_id=? AND benchmark=? AND task=? AND target_key=? AND method=? AND selected=1
            LIMIT 1
            """,
            (run_id, benchmark, task, target_key, method),
        ).fetchone()
        return self._row_to_prompt(row) if row else None

    def evaluation_exists(self, run_id: str, prompt_id: str, split: str, example_key: str) -> bool:
        row = self.conn.execute(
            """
            SELECT 1 FROM evaluations
            WHERE run_id=? AND prompt_id=? AND split=? AND example_key=?
            """,
            (run_id, prompt_id, split, example_key),
        ).fetchone()
        return row is not None

    def insert_evaluation(
        self,
        *,
        run_id: str,
        prompt: PromptRecord,
        split: str,
        example: Example,
        api_call_id: str | None,
        system_prompt: str,
        user_input: str,
        result: ApiResult | None,
        score: ScoreResult | None,
        excluded: bool,
        exclusion_reason: str | None,
        latency_ms: float | None,
    ) -> None:
        evaluation_id = sha256_text(
            f"{run_id}\x1f{prompt.prompt_id}\x1f{split}\x1f{example.key}"
        )[:32]
        usage = result.usage if result else ApiUsage()
        self.conn.execute(
            """
            INSERT OR IGNORE INTO evaluations(
                evaluation_id, run_id, prompt_id, benchmark, task, target_key,
                method, candidate_index, split, example_key, api_call_id,
                system_prompt, user_input, response_text, reference_text,
                normalized_prediction, normalized_reference, scorer_name,
                correct, certainty, excluded, exclusion_reason,
                input_tokens, output_tokens, total_tokens, cached_input_tokens, reasoning_tokens,
                latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation_id,
                run_id,
                prompt.prompt_id,
                prompt.benchmark,
                prompt.task,
                prompt.target_key,
                prompt.method,
                prompt.candidate_index,
                split,
                example.key,
                api_call_id,
                system_prompt,
                user_input,
                result.text if result else None,
                example.target,
                score.normalized_prediction if score else None,
                score.normalized_reference if score else None,
                score.scorer_name if score else None,
                None if score is None else (1 if score.correct else 0),
                score.certainty if score else None,
                1 if excluded else 0,
                exclusion_reason,
                usage.input_tokens,
                usage.output_tokens,
                usage.total_tokens,
                usage.cached_input_tokens,
                usage.reasoning_tokens,
                latency_ms,
                utc_now(),
            ),
        )
        self.conn.commit()

    def prompt_split_stats(self, run_id: str, prompt_id: str, split: str) -> dict[str, Any]:
        row = self.conn.execute(
            """
            SELECT
                SUM(CASE WHEN correct=1 THEN 1 ELSE 0 END) AS correct,
                SUM(CASE WHEN excluded=0 THEN 1 ELSE 0 END) AS total,
                SUM(CASE WHEN excluded=1 THEN 1 ELSE 0 END) AS excluded,
                COUNT(*) AS rows_count
            FROM evaluations
            WHERE run_id=? AND prompt_id=? AND split=?
            """,
            (run_id, prompt_id, split),
        ).fetchone()
        correct = int(row["correct"] or 0)
        total = int(row["total"] or 0)
        excluded = int(row["excluded"] or 0)
        return {
            "correct": correct,
            "total": total,
            "excluded": excluded,
            "rows_count": int(row["rows_count"] or 0),
            "accuracy": (correct / total) if total else None,
        }

    def count_api_calls(self, run_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM api_calls WHERE run_id=?", (run_id,)
        ).fetchone()
        return int(row["n"])

    def count_evaluations(self, run_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM evaluations WHERE run_id=?", (run_id,)
        ).fetchone()
        return int(row["n"])

    def count_prompts(self, run_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM prompts WHERE run_id=?", (run_id,)
        ).fetchone()
        return int(row["n"])


class BaseModelClient:
    def __init__(self, key: str, settings: dict[str, Any]):
        self.key = key
        self.settings = settings
        self.provider = str(settings["provider"])
        self.model = str(settings["model"])
        self.temperature = settings.get("temperature")
        self.max_output_tokens = int(settings.get("max_output_tokens", 2048))
        self.semaphore = asyncio.Semaphore(int(settings.get("max_concurrency", 5)))

    def request_snapshot(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None,
        max_output_tokens: int,
    ) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "system": system,
            "user": user,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "settings": {
                key: value
                for key, value in self.settings.items()
                if key not in {"api_key", "api_key_env"}
            },
        }

    async def generate_once(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None,
        max_output_tokens: int,
    ) -> ApiResult:
        raise NotImplementedError

    async def close(self) -> None:
        return None


class OpenAIResponsesClient(BaseModelClient):
    def __init__(self, key: str, settings: dict[str, Any]):
        super().__init__(key, settings)
        if AsyncOpenAI is None:
            raise ValidationError("Install the openai package from requirements.txt")
        env_name = str(settings.get("api_key_env", "OPENAI_API_KEY"))
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ValidationError(f"Missing environment variable {env_name} for {key}")
        base_url = settings.get("base_url")
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = str(base_url)
        self.client = AsyncOpenAI(**kwargs)

    async def generate_once(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None,
        max_output_tokens: int,
    ) -> ApiResult:
        request: dict[str, Any] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system or ""},
                {"role": "user", "content": user},
            ],
            "max_output_tokens": max_output_tokens,
            "store": False,
        }
        if bool(self.settings.get("send_temperature", True)) and temperature is not None:
            request["temperature"] = float(temperature)
        reasoning_effort = self.settings.get("reasoning_effort")
        if reasoning_effort:
            request["reasoning"] = {"effort": str(reasoning_effort)}
        verbosity = self.settings.get("verbosity")
        if verbosity:
            request["text"] = {"verbosity": str(verbosity)}

        response = await self.client.responses.create(**request)
        usage_obj = getattr(response, "usage", None)
        usage = ApiUsage(
            input_tokens=int(getattr(usage_obj, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage_obj, "output_tokens", 0) or 0),
            total_tokens=int(getattr(usage_obj, "total_tokens", 0) or 0),
            cached_input_tokens=int(
                get_nested(usage_obj, "input_tokens_details", "cached_tokens", default=0) or 0
            ),
            reasoning_tokens=int(
                get_nested(usage_obj, "output_tokens_details", "reasoning_tokens", default=0) or 0
            ),
        )
        text = str(getattr(response, "output_text", "") or "")
        if not text:
            pieces: list[str] = []
            for item in getattr(response, "output", []) or []:
                for content in getattr(item, "content", []) or []:
                    candidate = getattr(content, "text", None)
                    if candidate:
                        pieces.append(str(candidate))
            text = "".join(pieces)
        return ApiResult(
            text=text,
            provider=self.provider,
            requested_model=self.model,
            actual_model=str(getattr(response, "model", "") or "") or None,
            response_id=str(getattr(response, "id", "") or "") or None,
            finish_reason=_extract_openai_finish_reason(response),
            usage=usage,
            raw_response=to_jsonable(response),
        )

    async def close(self) -> None:
        await self.client.close()


def _extract_openai_finish_reason(response: Any) -> str | None:
    statuses: list[str] = []
    for item in getattr(response, "output", []) or []:
        status = getattr(item, "status", None)
        if status:
            statuses.append(str(status))
    if statuses:
        return ",".join(statuses)
    status = getattr(response, "status", None)
    return str(status) if status else None


class AnthropicMessagesClient(BaseModelClient):
    def __init__(self, key: str, settings: dict[str, Any]):
        super().__init__(key, settings)
        if AsyncAnthropic is None:
            raise ValidationError("Install the anthropic package from requirements.txt")
        env_name = str(settings.get("api_key_env", "ANTHROPIC_API_KEY"))
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ValidationError(f"Missing environment variable {env_name} for {key}")
        self.client = AsyncAnthropic(api_key=api_key)

    async def generate_once(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None,
        max_output_tokens: int,
    ) -> ApiResult:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_output_tokens,
            "system": system or "",
            "messages": [{"role": "user", "content": user}],
        }
        if bool(self.settings.get("send_temperature", True)) and temperature is not None:
            request["temperature"] = float(temperature)
        response = await self.client.messages.create(**request)
        text = "".join(
            str(getattr(block, "text", "") or "")
            for block in getattr(response, "content", []) or []
            if getattr(block, "type", None) == "text"
        )
        usage_obj = getattr(response, "usage", None)
        input_tokens = int(getattr(usage_obj, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage_obj, "output_tokens", 0) or 0)
        cached = int(getattr(usage_obj, "cache_read_input_tokens", 0) or 0)
        cache_creation = int(getattr(usage_obj, "cache_creation_input_tokens", 0) or 0)
        usage = ApiUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            cached_input_tokens=cached,
            reasoning_tokens=0,
        )
        raw = to_jsonable(response)
        if isinstance(raw, dict):
            raw.setdefault("_cache_creation_input_tokens", cache_creation)
        return ApiResult(
            text=text,
            provider=self.provider,
            requested_model=self.model,
            actual_model=str(getattr(response, "model", "") or "") or None,
            response_id=str(getattr(response, "id", "") or "") or None,
            finish_reason=str(getattr(response, "stop_reason", "") or "") or None,
            usage=usage,
            raw_response=raw,
        )

    async def close(self) -> None:
        await self.client.close()


def create_model_client(key: str, settings: dict[str, Any]) -> BaseModelClient:
    provider = str(settings.get("provider", "")).lower()
    if provider in {"openai", "xai"}:
        return OpenAIResponsesClient(key, settings)
    if provider == "anthropic":
        return AnthropicMessagesClient(key, settings)
    raise ValidationError(f"Unsupported model provider for {key}: {provider}")


async def generate_with_retries(
    *,
    client: BaseModelClient,
    db: StudyDB,
    run_id: str,
    budget: InvocationBudget,
    role: str,
    context: dict[str, Any],
    purpose: str,
    system: str,
    user: str,
    temperature: float | None,
    max_output_tokens: int,
    retry_settings: dict[str, Any],
) -> tuple[ApiResult, str, float]:
    max_attempts = int(retry_settings.get("max_attempts", 3))
    base_delay = float(retry_settings.get("base_delay_seconds", 2.0))
    maximum_delay = float(retry_settings.get("max_delay_seconds", 30.0))
    last_error: BaseException | None = None
    last_call_id: str | None = None

    request_data = client.request_snapshot(
        system=system,
        user=user,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    # Target responses are reusable if a prior process saved the provider call but
    # stopped before inserting the evaluation row. Optimizer calls are normally
    # resumed from the prompt table and are not reused here so a semantically invalid
    # generated prompt can be retried deliberately.
    if role == "target":
        cached = db.get_cached_successful_api_call(
            run_id=run_id,
            role=role,
            provider=client.provider,
            requested_model=client.model,
            context=context,
            purpose=purpose,
            request_data=request_data,
        )
        if cached is not None:
            return cached

    for attempt in range(1, max_attempts + 1):
        budget.consume()
        call_id = uuid.uuid4().hex
        last_call_id = call_id
        requested_at = utc_now()
        started = time.perf_counter()
        try:
            async with client.semaphore:
                result = await client.generate_once(
                    system=system,
                    user=user,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
            latency_ms = (time.perf_counter() - started) * 1000
            db.insert_api_call(
                call_id=call_id,
                run_id=run_id,
                role=role,
                provider=client.provider,
                requested_model=client.model,
                actual_model=result.actual_model,
                response_id=result.response_id,
                context=context,
                attempt=attempt,
                purpose=purpose,
                requested_at=requested_at,
                latency_ms=latency_ms,
                success=True,
                request_data=request_data,
                result=result,
                error=None,
            )
            return result, call_id, latency_ms
        except StudyBudgetReached:
            raise
        except Exception as exc:  # SDKs use several provider-specific exception trees
            latency_ms = (time.perf_counter() - started) * 1000
            last_error = exc
            db.insert_api_call(
                call_id=call_id,
                run_id=run_id,
                role=role,
                provider=client.provider,
                requested_model=client.model,
                actual_model=None,
                response_id=None,
                context=context,
                attempt=attempt,
                purpose=purpose,
                requested_at=requested_at,
                latency_ms=latency_ms,
                success=False,
                request_data=request_data,
                result=None,
                error=exc,
            )
            if attempt >= max_attempts:
                break
            delay = min(maximum_delay, base_delay * (2 ** (attempt - 1)))
            delay *= 0.8 + random.random() * 0.4
            await asyncio.sleep(delay)

    raise ModelCallFailed(
        f"{client.key} failed after {max_attempts} attempts: {last_error}",
        last_call_id=last_call_id,
    )


def download_and_extract_repository(name: str, destination: Path, force: bool = False) -> None:
    if name not in REPOSITORIES:
        raise ValidationError(f"Unknown repository name: {name}")
    if destination.exists() and any(destination.iterdir()) and not force:
        print(f"[setup] {name}: already present at {destination}")
        return
    if destination.exists() and force:
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    repo = REPOSITORIES[name]
    archive_path = destination.parent / f".{name}.download.zip"
    print(f"[setup] downloading {name}...")
    request = urllib.request.Request(
        repo["url"],
        headers={"User-Agent": f"prompt-study-runner/{SCRIPT_VERSION}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response, archive_path.open("wb") as output:
            shutil.copyfileobj(response, output)
    except Exception as exc:
        raise StudyError(f"Failed to download {name} from {repo['url']}: {exc}") from exc

    print(f"[setup] extracting {name}...")
    temporary = destination.parent / f".{name}.extract"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(temporary)
        roots = [path for path in temporary.iterdir() if path.is_dir()]
        if len(roots) != 1:
            raise StudyError(f"Unexpected archive layout for {name}: {roots}")
        source_root = roots[0]
        for child in source_root.iterdir():
            shutil.move(str(child), str(destination / child.name))
    finally:
        archive_path.unlink(missing_ok=True)
        shutil.rmtree(temporary, ignore_errors=True)
    print(f"[setup] {name}: ready at {destination}")


def setup_benchmarks(config: dict[str, Any], force: bool = False) -> None:
    root = Path(config["paths"]["benchmark_root"])
    root.mkdir(parents=True, exist_ok=True)
    for name in ("lmentry", "bbh", "bbeh"):
        download_and_extract_repository(name, root / name, force=force)


def stringify_target(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def load_lmentry_task(root: Path, task_name: str) -> list[Example]:
    path = root / "lmentry" / "data" / f"{task_name}.json"
    if not path.exists():
        raise ValidationError(f"LMentry task file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    examples_data = data.get("examples")
    if not isinstance(examples_data, dict):
        raise ValidationError(f"Unexpected LMentry schema in {path}")
    output: list[Example] = []
    for example_id, raw in examples_data.items():
        metadata = raw.get("metadata", {})
        if "answer" not in metadata:
            raise ValidationError(
                f"LMentry task {task_name} example {example_id} has no metadata.answer. "
                "Use a supported closed-answer task or extend the loader/scorer."
            )
        output.append(
            Example(
                benchmark="lmentry",
                task=task_name,
                example_id=str(example_id),
                input_text=str(raw["input"]),
                target=stringify_target(metadata["answer"]),
                raw=raw,
                stratum=str(metadata.get("template_id")) if "template_id" in metadata else None,
            )
        )
    return output


def load_bbh_task(root: Path, task_name: str) -> list[Example]:
    path = root / "bbh" / "bbh" / f"{task_name}.json"
    if not path.exists():
        raise ValidationError(f"BBH task file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    examples_data = data.get("examples")
    if not isinstance(examples_data, list):
        raise ValidationError(f"Unexpected BBH schema in {path}")
    return [
        Example(
            benchmark="bbh",
            task=task_name,
            example_id=str(index),
            input_text=str(raw["input"]),
            target=stringify_target(raw["target"]),
            raw=raw,
        )
        for index, raw in enumerate(examples_data)
    ]


def load_bbeh_task(root: Path, task_name: str) -> list[Example]:
    folder_name = task_name if task_name.startswith("bbeh_") else f"bbeh_{task_name}"
    path = root / "bbeh" / "bbeh" / "benchmark_tasks" / folder_name / "task.json"
    if not path.exists():
        raise ValidationError(f"BBEH task file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    examples_data = data.get("examples")
    if not isinstance(examples_data, list):
        raise ValidationError(f"Unexpected BBEH schema in {path}")
    return [
        Example(
            benchmark="bbeh",
            task=folder_name,
            example_id=str(index),
            input_text=str(raw["input"]),
            target=stringify_target(raw["target"]),
            raw=raw,
        )
        for index, raw in enumerate(examples_data)
    ]


def load_task_examples(benchmark_root: Path, benchmark: str, task_name: str) -> list[Example]:
    if benchmark == "lmentry":
        return load_lmentry_task(benchmark_root, task_name)
    if benchmark == "bbh":
        return load_bbh_task(benchmark_root, task_name)
    if benchmark == "bbeh":
        return load_bbeh_task(benchmark_root, task_name)
    raise ValidationError(f"Unsupported benchmark: {benchmark}")


def target_user_input(example: Example, protocol: Mapping[str, Any]) -> str:
    """Return the exact user message sent to a target model.

    BBEH publishes task JSON without the evaluation suffix used for the paper's
    API runs. The official suffix is therefore appended here, identically for
    every prompt condition and target model.
    """

    if example.benchmark != "bbeh":
        return example.input_text
    raw = example.input_text.rstrip()
    if not bool(protocol.get("bbeh_official_suffix", True)):
        return example.input_text
    if BBEH_OFFICIAL_EVALUATION_SUFFIX in raw:
        return raw
    return f"{raw}\n\n{BBEH_OFFICIAL_EVALUATION_SUFFIX}"


def round_robin_stratified_order(examples: Sequence[Example], seed: int) -> list[Example]:
    groups: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        groups[example.stratum or "__none__"].append(example)
    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)
    group_names = sorted(groups)
    rng.shuffle(group_names)
    output: list[Example] = []
    while True:
        added = False
        for group_name in group_names:
            values = groups[group_name]
            if values:
                output.append(values.pop())
                added = True
        if not added:
            break
    return output


def create_or_load_splits(
    *,
    db: StudyDB,
    run_id: str,
    config: dict[str, Any],
    benchmark: str,
    task_name: str,
    examples: list[Example],
) -> tuple[list[Example], list[Example]]:
    protocol = config["protocol"]
    dev_count = int(protocol["development_examples"])
    test_count = int(protocol["test_examples"])
    needed = dev_count + test_count
    if len(examples) < needed:
        raise ValidationError(
            f"{benchmark}:{task_name} has {len(examples)} examples, but {needed} are required "
            f"({dev_count} dev + {test_count} test)."
        )

    by_key = {example.key: example for example in examples}
    saved = db.get_saved_splits(run_id, benchmark, examples[0].task)
    if saved:
        dev_keys = saved.get("dev", [])
        test_keys = saved.get("test", [])
        if len(dev_keys) != dev_count or len(test_keys) != test_count:
            raise ValidationError(
                f"Saved split sizes for {benchmark}:{task_name} do not match the current protocol. "
                "Use a new study_id/config rather than mutating an existing run."
            )
        missing = [key for key in dev_keys + test_keys if key not in by_key]
        if missing:
            raise ValidationError(f"Saved split references missing examples: {missing[:3]}")
        return [by_key[key] for key in dev_keys], [by_key[key] for key in test_keys]

    seed = stable_int_seed(config["seed"], benchmark, task_name, "split")
    should_stratify = bool(protocol.get("stratify_lmentry_templates", True)) and benchmark == "lmentry"
    if should_stratify:
        ordered = round_robin_stratified_order(examples, seed)
    else:
        ordered = list(examples)
        random.Random(seed).shuffle(ordered)

    dev_examples = ordered[:dev_count]
    test_examples = ordered[dev_count:needed]
    for example in dev_examples:
        db.upsert_example(run_id, example, "dev")
    for example in test_examples:
        db.upsert_example(run_id, example, "test")
    return dev_examples, test_examples


class LMentryOfficialScorer:
    """Bridge to the benchmark's original task-specific scorer classes."""

    def __init__(self, benchmark_root: Path):
        repo_root = (benchmark_root / "lmentry").resolve()
        if not (repo_root / "lmentry").exists():
            raise ValidationError(f"LMentry package not found under {repo_root}")
        (repo_root / "predictions").mkdir(exist_ok=True)
        repo_text = str(repo_root)
        if repo_text not in sys.path:
            sys.path.insert(0, repo_text)
        self.repo_root = repo_root
        self.scorers: dict[str, Any] = {}

    @staticmethod
    def _task_class_name(task_name: str) -> str:
        """Convert LMentry's snake_case module names to their task class names."""

        return "".join(part[:1].upper() + part[1:] for part in task_name.split("_") if part)

    def score(self, task_name: str, prediction: str, example: Example) -> ScoreResult:
        if task_name not in self.scorers:
            module_name = f"lmentry.tasks.{task_name}"
            class_name = self._task_class_name(task_name)
            try:
                module = importlib.import_module(module_name)
                task_cls = getattr(module, class_name)
                task = task_cls()
                self.scorers[task_name] = task.scorer_cls()
            except (ImportError, AttributeError, TypeError) as exc:
                raise ValidationError(
                    f"Could not load LMentry's official scorer for task {task_name!r} "
                    f"from {module_name}.{class_name}. Ensure the LMentry benchmark was "
                    "downloaded by the setup command and install all packages from "
                    "requirements.txt."
                ) from exc
        scorer = self.scorers[task_name]
        score, certainty = scorer.score_prediction(prediction, example.raw, False)
        normalized_prediction = scorer.normalize_prediction(prediction, False)
        normalized_reference = scorer.normalize_string(example.target)
        return ScoreResult(
            correct=(score == 1),
            normalized_prediction=normalized_prediction,
            normalized_reference=normalized_reference,
            scorer_name=f"lmentry_official:{scorer.__class__.__name__}",
            certainty=None if certainty is None else int(certainty),
        )


def strip_latex_answer(response: str) -> str:
    if response.startswith("$") and response.endswith("$"):
        response = response[1:-1]
    if "boxed{" in response and response.endswith("}"):
        response = response[:-1].split("boxed{")[-1]
    if "text{" in response and response.endswith("}"):
        response = response[:-1].split("text{")[-1]
    if "texttt{" in response and response.endswith("}"):
        response = response[:-1].split("texttt{")[-1]
    return response


def extract_final_answer(sample: str) -> str:
    answer_prefixes = [
        "The answer is:",
        "The final answer is ",
        "The final answer is: ",
        "The answer is ",
    ]
    answer = sample
    for prefix in answer_prefixes:
        if prefix in answer:
            answer = answer.split(prefix)[-1].strip()
    if answer.endswith("."):
        answer = answer[:-1]
    return strip_latex_answer(answer)


def preprocess_prediction(sample: str) -> str:
    prediction = extract_final_answer(sample.strip()).lower()
    prediction = prediction.replace(", ", ",").replace("**", "")
    prediction = prediction.split("\n")[0]
    if prediction.endswith("."):
        prediction = prediction[:-1]
    return prediction


def preprocess_reference(reference: str) -> str:
    return reference.strip().lower().replace(", ", ",")


def _bbh_choice_reference(reference: str) -> str | None:
    """Return a canonical parenthesized BBH choice label, or None.

    BBH multiple-choice targets are commonly stored as strings such as "(B)"
    (sometimes with surrounding whitespace). This helper recognizes only the
    answer *shape*; it does not use the correct label when extracting a model
    response.
    """

    match = re.fullmatch(r"\s*\(?\s*([A-Za-z])\s*\)?\s*", reference)
    if not match:
        return None
    return f"({match.group(1).lower()})"


def _extract_bbh_choice(sample: str) -> str | None:
    """Extract the model's final A-Z choice from a verbose BBH response.

    Preference order is: explicit answer/conclusion cues, a response consisting
    only of a choice, then the last parenthesized choice mentioned. Taking the
    last parenthesized choice handles common responses that reason first and end
    with "Therefore, (D)" while avoiding any dependence on the gold label.
    """

    cleaned = sample.strip().replace("**", "")
    explicit_patterns = [
        r"(?:final\s+answer|answer|correct\s+(?:answer|option|choice))\s*(?:is|:)?\s*\(?([A-Za-z])\)?",
        r"(?:therefore|thus|hence)\s*[,;:]?\s*(?:the\s+(?:answer|correct\s+(?:answer|option|choice))\s*(?:is|:)?\s*)?\(?([A-Za-z])\)?",
    ]
    explicit: list[str] = []
    for pattern in explicit_patterns:
        explicit.extend(
            match.group(1).lower()
            for match in re.finditer(pattern, cleaned, flags=re.IGNORECASE)
        )
    if explicit:
        return f"({explicit[-1]})"

    entire = re.fullmatch(r"\s*\(?\s*([A-Za-z])\s*\)?[.!]?\s*", cleaned)
    if entire:
        return f"({entire.group(1).lower()})"

    parenthesized = re.findall(r"\(([A-Za-z])\)", cleaned)
    if parenthesized:
        return f"({parenthesized[-1].lower()})"
    return None


def _extract_bbh_binary(sample: str, allowed: tuple[str, str]) -> str | None:
    """Extract a final Yes/No or True/False answer without gold-label leakage."""

    cleaned = sample.strip().replace("**", "")
    alt = "|".join(re.escape(value) for value in allowed)
    explicit_pattern = (
        rf"(?:final\s+answer|answer|correct\s+answer)\s*(?:is|:)?\s*({alt})\b"
    )
    explicit = [
        match.group(1).lower()
        for match in re.finditer(explicit_pattern, cleaned, flags=re.IGNORECASE)
    ]
    if explicit:
        return explicit[-1]

    conclusion_pattern = rf"(?:therefore|thus|hence|so)\b[^\n]*?\b({alt})\b"
    conclusions = [
        match.group(1).lower()
        for match in re.finditer(conclusion_pattern, cleaned, flags=re.IGNORECASE)
    ]
    if conclusions:
        return conclusions[-1]

    entire = re.fullmatch(rf"\s*({alt})[.!]?\s*", cleaned, flags=re.IGNORECASE)
    if entire:
        return entire.group(1).lower()

    occurrences = [
        match.group(1).lower()
        for match in re.finditer(rf"\b({alt})\b", cleaned, flags=re.IGNORECASE)
    ]
    return occurrences[-1] if occurrences else None


def preprocess_bbh_prediction(sample: str, reference: str) -> str:
    """Normalize a BBH response while tolerating explanatory reasoning.

    BBH data frequently stores only the final choice/label as the target, while
    modern chat models often include reasoning around that answer. The generic
    BBEH extractor intentionally does not handle all of those BBH phrasings, so
    BBH receives a separate, deterministic final-answer extractor.
    """

    reference_norm = preprocess_reference(reference)
    choice_reference = _bbh_choice_reference(reference_norm)
    if choice_reference is not None:
        choice = _extract_bbh_choice(sample)
        if choice is not None:
            return choice

    if reference_norm in {"yes", "no"}:
        binary = _extract_bbh_binary(sample, ("yes", "no"))
        if binary is not None:
            return binary
    if reference_norm in {"true", "false"}:
        binary = _extract_bbh_binary(sample, ("true", "false"))
        if binary is not None:
            return binary

    # Fall back to the same final-answer preprocessing used by BBEH.
    return preprocess_prediction(sample)


def fuzzy_final_answer_match(prediction: str, reference: str) -> bool:
    if prediction == reference:
        return True
    if len(prediction) == 3 and prediction[0] == "(" and prediction[-1] == ")":
        if prediction[1] == reference:
            return True
    if len(reference) == 3 and reference[0] == "(" and reference[-1] == ")":
        if reference[1] == prediction:
            return True
    try:
        if float(prediction) == float(reference):
            return True
    except (ValueError, TypeError):
        pass
    if prediction.replace("'", "") == reference.replace("'", ""):
        return True
    if f"[{reference}]" == prediction or f"[{prediction}]" == reference:
        return True
    if prediction.endswith("?") and prediction[:-1] == reference:
        return True
    return False


class ScoreEngine:
    def __init__(self, benchmark_root: Path, config: dict[str, Any]):
        self.config = config
        self.lmentry: LMentryOfficialScorer | None = None
        if any(task["benchmark"] == "lmentry" for task in config["tasks"]):
            mode = str(config["protocol"].get("lmentry_scoring", "official"))
            if mode != "official":
                raise ValidationError("This runner currently requires protocol.lmentry_scoring: official")
            self.lmentry = LMentryOfficialScorer(benchmark_root)

    def score(self, example: Example, prediction: str) -> ScoreResult:
        if example.benchmark == "lmentry":
            assert self.lmentry is not None
            return self.lmentry.score(example.task, prediction, example)
        normalized_reference = preprocess_reference(example.target)
        if example.benchmark == "bbeh":
            # Keep BBEH aligned with google-deepmind/bbeh's evaluate.py.
            normalized_prediction = preprocess_prediction(prediction)
            scorer_name = "bbeh_official_evaluate_correctness"
        else:
            normalized_prediction = preprocess_bbh_prediction(prediction, example.target)
            scorer_name = "bbh_final_answer_extractor_v2"
        return ScoreResult(
            correct=fuzzy_final_answer_match(normalized_prediction, normalized_reference),
            normalized_prediction=normalized_prediction,
            normalized_reference=normalized_reference,
            scorer_name=scorer_name,
            certainty=None,
        )


def load_human_prompts(path: Path) -> dict[str, str]:
    data = load_yaml(path)
    prompts: dict[str, str] = {}
    for key, value in data.items():
        if isinstance(value, str):
            prompts[str(key)] = value.strip()
        elif isinstance(value, dict):
            # Also accept nested form: benchmark: {task: prompt}
            for child_key, child_value in value.items():
                if isinstance(child_value, str):
                    prompts[f"{key}:{child_key}"] = child_value.strip()
    return prompts


def human_prompt_missing(value: str | None) -> bool:
    if not value or not value.strip():
        return True
    return value.strip().lower().startswith("todo")


def make_prompt_id(
    *,
    run_id: str,
    benchmark: str,
    task: str,
    target_key: str,
    method: str,
    candidate_index: int,
    prompt_text: str,
) -> str:
    payload = "\x1f".join(
        [run_id, benchmark, task, target_key, method, str(candidate_index), prompt_text]
    )
    return sha256_text(payload)[:32]


def prompt_record_from_text(
    *,
    run_id: str,
    benchmark: str,
    task: str,
    target_key: str,
    target_provider: str,
    target_model: str,
    method: str,
    candidate_index: int,
    prompt_text: str,
    optimizer_call_id: str | None = None,
    duplicate_of_prompt_id: str | None = None,
    selected: bool = False,
) -> PromptRecord:
    return PromptRecord(
        prompt_id=make_prompt_id(
            run_id=run_id,
            benchmark=benchmark,
            task=task,
            target_key=target_key,
            method=method,
            candidate_index=candidate_index,
            prompt_text=prompt_text,
        ),
        run_id=run_id,
        benchmark=benchmark,
        task=task,
        target_key=target_key,
        target_provider=target_provider,
        target_model=target_model,
        method=method,
        candidate_index=candidate_index,
        prompt_text=prompt_text,
        optimizer_call_id=optimizer_call_id,
        duplicate_of_prompt_id=duplicate_of_prompt_id,
        selected=selected,
    )


def format_optimizer_examples(
    examples: Sequence[Example],
    *,
    maximum_examples: int,
    maximum_chars_per_input: int,
) -> str:
    selected = list(examples[:maximum_examples])
    blocks: list[str] = []
    for index, example in enumerate(selected, start=1):
        blocks.append(
            f"DEVELOPMENT EXAMPLE {index}\n"
            f"Input:\n{truncate_middle(example.input_text, maximum_chars_per_input)}\n"
            f"Correct answer:\n{example.target}"
        )
    return "\n\n".join(blocks)


def format_opro_history(prompts: Sequence[PromptRecord], maximum_chars: int) -> str:
    blocks: list[str] = []
    used = 0
    for prompt in prompts:
        score_text = (
            f"{prompt.dev_accuracy:.6f} ({prompt.dev_correct}/{prompt.dev_total})"
            if prompt.dev_accuracy is not None and prompt.dev_total is not None
            else "not scored"
        )
        block = (
            f"ITERATION {prompt.candidate_index + 1}\n"
            f"Development score: {score_text}\n"
            f"Prompt:\n{prompt.prompt_text}"
        )
        if used + len(block) > maximum_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def optimizer_messages(
    *,
    method: str,
    candidate_index: int,
    target_key: str,
    target_provider: str,
    target_model: str,
    benchmark: str,
    task: str,
    dev_examples: Sequence[Example],
    history: Sequence[PromptRecord],
    protocol: dict[str, Any],
) -> tuple[str, str]:
    maximum_examples = int(protocol.get("optimizer_context_examples", 5))
    maximum_chars = int(protocol.get("optimizer_max_chars_per_example", 6000))
    examples_text = format_optimizer_examples(
        dev_examples,
        maximum_examples=maximum_examples,
        maximum_chars_per_input=maximum_chars,
    )

    system = textwrap.dedent(
        """
        You are a prompt-optimization algorithm. Your sole output must be one reusable system
        prompt for another language model. Do not solve the development examples. Do not include
        development-example inputs or their answers in the resulting prompt. Do not discuss your
        reasoning, scores, or optimization process. Return only the candidate prompt, with no
        label, quotation marks, XML tags, or Markdown fence.
        """
    ).strip()

    bbeh_contract = ""
    if benchmark == "bbeh" and bool(protocol.get("bbeh_official_suffix", True)):
        bbeh_contract = textwrap.dedent(
            f"""

            Exact BBEH output contract: every target user message will end with this official
            benchmark suffix:

            {BBEH_OFFICIAL_EVALUATION_SUFFIX}

            Do not contradict that contract. In particular, do not request a bare answer, a
            different answer prefix, Markdown formatting, or a different final-answer structure.
            """
        ).rstrip()

    shared = textwrap.dedent(
        f"""
        Create a reusable system prompt for this target model:
        - Target key: {target_key}
        - Provider: {target_provider}
        - Model: {target_model}
        - Benchmark: {benchmark}
        - Task: {task}

        The target model will receive the candidate as its system prompt and one unseen benchmark
        input as its user message. Maximize held-out exact-answer accuracy. The prompt should teach
        a general strategy and require an unambiguous final answer. It must remain valid for unseen
        examples and must not contain any specific development answer.{bbeh_contract}

        Here are representative development examples for inferring the task:

        {examples_text}
        """
    ).strip()

    if method == "one_shot":
        user = shared + "\n\nGenerate exactly one strong prompt now. You receive no score or revision round."
    elif method == "ape":
        user = (
            shared
            + f"\n\nThis is independent APE-style candidate {candidate_index + 1}. "
            "Generate a strong candidate without using performance feedback from any other candidate. "
            "Prefer a clear, compact, task-general instruction."
        )
    elif method == "opro":
        if history:
            history_text = format_opro_history(
                history,
                maximum_chars=int(protocol.get("opro_history_max_chars", 50000)),
            )
            user = (
                shared
                + "\n\nPrevious prompts and their development scores are below. Use the trajectory "
                "to propose a new prompt likely to score higher. Do not copy a previous prompt verbatim.\n\n"
                + history_text
            )
        else:
            user = (
                shared
                + "\n\nThis is OPRO iteration 1. No scored history exists yet. Generate the first candidate."
            )
    else:
        raise ValidationError(f"No optimizer template for method {method}")
    return system, user


class StudyRunner:
    def __init__(self, config: dict[str, Any], filters: RunFilters):
        self.config = config
        self.filters = filters
        assert_frozen_provenance(config)
        self.run_id = make_run_id(config)
        output_root = Path(config["paths"]["output_root"])
        self.run_dir = output_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db = StudyDB(self.run_dir / "study.sqlite3")
        self.db.register_run(self.run_id, config)
        self.benchmark_root = Path(config["paths"]["benchmark_root"])
        self.human_prompts = load_human_prompts(Path(config["paths"]["human_prompts"]))
        self.score_engine = ScoreEngine(self.benchmark_root, config)
        self.retry_settings = dict(config.get("retry", {}))
        self.budget = InvocationBudget(filters.max_new_api_calls)

        model_config = config["models"]
        self.target_settings: dict[str, dict[str, Any]] = {
            str(key): dict(value) for key, value in model_config["targets"].items()
        }
        optimizer_settings = dict(model_config["optimizer"])
        self.optimizer_key = str(optimizer_settings.get("key", "openai_optimizer"))
        self.optimizer = create_model_client(self.optimizer_key, optimizer_settings)
        self.targets: dict[str, BaseModelClient] = {}
        for key, settings in self.target_settings.items():
            if filters.targets is not None and key not in filters.targets:
                continue
            self.targets[key] = create_model_client(key, settings)
        if not self.targets:
            raise ValidationError("No target models selected")

    async def close(self) -> None:
        clients = list(self.targets.values()) + [self.optimizer]
        for client in clients:
            try:
                await client.close()
            except Exception as exc:
                print(f"[warning] failed to close {client.key}: {exc}", file=sys.stderr)
        self.db.close()

    def selected_tasks(self) -> list[dict[str, str]]:
        tasks: list[dict[str, str]] = []
        for entry in self.config["tasks"]:
            benchmark = entry["benchmark"]
            task = entry["name"]
            task_key = f"{benchmark}:{task}"
            if self.filters.task_keys is not None and task_key not in self.filters.task_keys:
                continue
            tasks.append(entry)
        if not tasks:
            raise ValidationError("No tasks selected")
        return tasks

    def _task_human_prompt(self, benchmark: str, task: str) -> str | None:
        return self.human_prompts.get(f"{benchmark}:{task}")

    async def run(self) -> None:
        print(f"Run ID: {self.run_id}")
        print(f"Database: {self.db.path}")
        for task_entry in self.selected_tasks():
            benchmark = task_entry["benchmark"]
            configured_task_name = task_entry["name"]
            examples = load_task_examples(self.benchmark_root, benchmark, configured_task_name)
            canonical_task = examples[0].task
            dev_examples, test_examples = create_or_load_splits(
                db=self.db,
                run_id=self.run_id,
                config=self.config,
                benchmark=benchmark,
                task_name=configured_task_name,
                examples=examples,
            )
            for target_key, target_client in self.targets.items():
                print(
                    f"\n[{benchmark}:{canonical_task}] target={target_key} "
                    f"({target_client.model})"
                )
                await self.run_task_target(
                    benchmark=benchmark,
                    task=canonical_task,
                    target_key=target_key,
                    target_client=target_client,
                    dev_examples=dev_examples,
                    test_examples=test_examples,
                )

    async def run_task_target(
        self,
        *,
        benchmark: str,
        task: str,
        target_key: str,
        target_client: BaseModelClient,
        dev_examples: Sequence[Example],
        test_examples: Sequence[Example],
    ) -> None:
        # Original benchmark input: no added system prompt.
        original = await self.get_or_create_fixed_prompt(
            benchmark=benchmark,
            task=task,
            target_key=target_key,
            target_client=target_client,
            method="original",
            prompt_text="",
        )
        await self.evaluate_prompt(original, target_client, dev_examples, "dev")

        human_text = self._task_human_prompt(benchmark, task)
        human: PromptRecord | None = None
        if human_prompt_missing(human_text):
            if not self.filters.allow_missing_human:
                raise ValidationError(
                    f"Missing human prompt for {benchmark}:{task}. Fill "
                    f"{self.config['paths']['human_prompts']} before the full run, or use "
                    "--allow-missing-human for a pilot."
                )
            print("  [human] skipped: prompt is still TODO")
        else:
            human = await self.get_or_create_fixed_prompt(
                benchmark=benchmark,
                task=task,
                target_key=target_key,
                target_client=target_client,
                method="human",
                prompt_text=str(human_text),
            )
            await self.evaluate_prompt(human, target_client, dev_examples, "dev")

        one_shot = await self.get_or_generate_prompt(
            benchmark=benchmark,
            task=task,
            target_key=target_key,
            target_client=target_client,
            method="one_shot",
            candidate_index=0,
            dev_examples=dev_examples,
            history=[],
        )
        await self.evaluate_prompt(one_shot, target_client, dev_examples, "dev")
        self.db.select_prompt(self.run_id, benchmark, task, target_key, "one_shot", one_shot.prompt_id)
        one_shot.selected = True

        ape_winner = await self.run_ape(
            benchmark=benchmark,
            task=task,
            target_key=target_key,
            target_client=target_client,
            dev_examples=dev_examples,
        )
        opro_winner = await self.run_opro(
            benchmark=benchmark,
            task=task,
            target_key=target_key,
            target_client=target_client,
            dev_examples=dev_examples,
        )

        test_prompts = [original, one_shot, ape_winner, opro_winner]
        if human is not None:
            test_prompts.insert(1, human)
        for prompt in test_prompts:
            await self.evaluate_prompt(prompt, target_client, test_examples, "test")
            stats = self.db.prompt_split_stats(self.run_id, prompt.prompt_id, "test")
            accuracy = stats["accuracy"]
            accuracy_text = "n/a" if accuracy is None else f"{accuracy * 100:.2f}%"
            print(
                f"  [{prompt.method}] test={accuracy_text} "
                f"({stats['correct']}/{stats['total']}, excluded={stats['excluded']})"
            )

    async def get_or_create_fixed_prompt(
        self,
        *,
        benchmark: str,
        task: str,
        target_key: str,
        target_client: BaseModelClient,
        method: str,
        prompt_text: str,
    ) -> PromptRecord:
        existing = self.db.get_prompt(
            self.run_id, benchmark, task, target_key, method, 0
        )
        if existing:
            return existing
        record = prompt_record_from_text(
            run_id=self.run_id,
            benchmark=benchmark,
            task=task,
            target_key=target_key,
            target_provider=target_client.provider,
            target_model=target_client.model,
            method=method,
            candidate_index=0,
            prompt_text=prompt_text.strip(),
            selected=True,
        )
        self.db.upsert_prompt(record)
        self.db.select_prompt(self.run_id, benchmark, task, target_key, method, record.prompt_id)
        return record

    async def get_or_generate_prompt(
        self,
        *,
        benchmark: str,
        task: str,
        target_key: str,
        target_client: BaseModelClient,
        method: str,
        candidate_index: int,
        dev_examples: Sequence[Example],
        history: Sequence[PromptRecord],
    ) -> PromptRecord:
        existing = self.db.get_prompt(
            self.run_id, benchmark, task, target_key, method, candidate_index
        )
        if existing:
            return existing

        system, user = optimizer_messages(
            method=method,
            candidate_index=candidate_index,
            target_key=target_key,
            target_provider=target_client.provider,
            target_model=target_client.model,
            benchmark=benchmark,
            task=task,
            dev_examples=dev_examples,
            history=history,
            protocol=self.config["protocol"],
        )
        context = {
            "benchmark": benchmark,
            "task": task,
            "target_key": target_key,
            "method": method,
            "candidate_index": candidate_index,
            "split": "optimizer",
            "example_key": None,
        }
        result, call_id, _ = await generate_with_retries(
            client=self.optimizer,
            db=self.db,
            run_id=self.run_id,
            budget=self.budget,
            role="optimizer",
            context=context,
            purpose=f"generate_{method}_candidate",
            system=system,
            user=user,
            temperature=self.optimizer.temperature,
            max_output_tokens=self.optimizer.max_output_tokens,
            retry_settings=self.retry_settings,
        )
        prompt_text = clean_generated_prompt(result.text)
        maximum_prompt_chars = int(self.config["protocol"].get("maximum_prompt_chars", 12000))
        if not prompt_text:
            raise ModelCallFailed(
                f"Optimizer returned an empty prompt for {benchmark}:{task}/{target_key}/{method}/{candidate_index}",
                last_call_id=call_id,
            )
        if len(prompt_text) > maximum_prompt_chars:
            raise ModelCallFailed(
                f"Optimizer prompt exceeded maximum_prompt_chars={maximum_prompt_chars}",
                last_call_id=call_id,
            )

        duplicate_of = None
        normalized = re.sub(r"\s+", " ", prompt_text.strip()).casefold()
        for prior in self.db.list_prompts(self.run_id, benchmark, task, target_key, method):
            prior_normalized = re.sub(r"\s+", " ", prior.prompt_text.strip()).casefold()
            if normalized == prior_normalized:
                duplicate_of = prior.prompt_id
                break

        record = prompt_record_from_text(
            run_id=self.run_id,
            benchmark=benchmark,
            task=task,
            target_key=target_key,
            target_provider=target_client.provider,
            target_model=target_client.model,
            method=method,
            candidate_index=candidate_index,
            prompt_text=prompt_text,
            optimizer_call_id=call_id,
            duplicate_of_prompt_id=duplicate_of,
            selected=False,
        )
        self.db.upsert_prompt(record)
        return record

    async def run_ape(
        self,
        *,
        benchmark: str,
        task: str,
        target_key: str,
        target_client: BaseModelClient,
        dev_examples: Sequence[Example],
    ) -> PromptRecord:
        budget = int(self.config["protocol"]["ape_candidates"])
        prompts: list[PromptRecord] = []
        for index in range(budget):
            prompt = await self.get_or_generate_prompt(
                benchmark=benchmark,
                task=task,
                target_key=target_key,
                target_client=target_client,
                method="ape",
                candidate_index=index,
                dev_examples=dev_examples,
                history=[],
            )
            await self.evaluate_prompt(prompt, target_client, dev_examples, "dev")
            prompts.append(self.refresh_prompt(prompt))
            print(self.candidate_status_line(prompts[-1]))
        winner = self.choose_winner(prompts)
        self.db.select_prompt(self.run_id, benchmark, task, target_key, "ape", winner.prompt_id)
        winner.selected = True
        print(f"  [ape] selected candidate {winner.candidate_index + 1}")
        return winner

    async def run_opro(
        self,
        *,
        benchmark: str,
        task: str,
        target_key: str,
        target_client: BaseModelClient,
        dev_examples: Sequence[Example],
    ) -> PromptRecord:
        budget = int(self.config["protocol"]["opro_candidates"])
        history: list[PromptRecord] = []
        for index in range(budget):
            prompt = await self.get_or_generate_prompt(
                benchmark=benchmark,
                task=task,
                target_key=target_key,
                target_client=target_client,
                method="opro",
                candidate_index=index,
                dev_examples=dev_examples,
                history=history,
            )
            await self.evaluate_prompt(prompt, target_client, dev_examples, "dev")
            prompt = self.refresh_prompt(prompt)
            history.append(prompt)
            print(self.candidate_status_line(prompt))
        winner = self.choose_winner(history)
        self.db.select_prompt(self.run_id, benchmark, task, target_key, "opro", winner.prompt_id)
        winner.selected = True
        print(f"  [opro] selected candidate {winner.candidate_index + 1}")
        return winner

    def refresh_prompt(self, prompt: PromptRecord) -> PromptRecord:
        refreshed = self.db.get_prompt(
            prompt.run_id,
            prompt.benchmark,
            prompt.task,
            prompt.target_key,
            prompt.method,
            prompt.candidate_index,
        )
        if refreshed is None:
            raise StudyError(f"Prompt disappeared from database: {prompt.prompt_id}")
        return refreshed

    @staticmethod
    def candidate_status_line(prompt: PromptRecord) -> str:
        accuracy = "n/a" if prompt.dev_accuracy is None else f"{prompt.dev_accuracy * 100:.1f}%"
        duplicate = " duplicate" if prompt.duplicate_of_prompt_id else ""
        return (
            f"  [{prompt.method} {prompt.candidate_index + 1:02d}] dev={accuracy} "
            f"({prompt.dev_correct}/{prompt.dev_total}, excluded={prompt.dev_excluded}) "
            f"chars={len(prompt.prompt_text)}{duplicate}"
        )

    @staticmethod
    def choose_winner(prompts: Sequence[PromptRecord]) -> PromptRecord:
        eligible = [
            prompt
            for prompt in prompts
            if prompt.eligible and prompt.dev_accuracy is not None
        ]
        if not eligible:
            raise StudyError(
                "No candidate completed the full development set. Inspect api_calls in the SQLite "
                "database before rerunning."
            )
        # Highest dev accuracy, then shortest character length, then earliest candidate.
        return sorted(
            eligible,
            key=lambda prompt: (
                -float(prompt.dev_accuracy or 0.0),
                len(prompt.prompt_text.strip()),
                prompt.candidate_index,
            ),
        )[0]

    async def evaluate_prompt(
        self,
        prompt: PromptRecord,
        target_client: BaseModelClient,
        examples: Sequence[Example],
        split: str,
    ) -> None:
        missing = [
            example
            for example in examples
            if not self.db.evaluation_exists(self.run_id, prompt.prompt_id, split, example.key)
        ]
        concurrency = max(1, int(target_client.settings.get("max_concurrency", 5)))
        for start in range(0, len(missing), concurrency):
            batch = missing[start:start + concurrency]
            tasks = [
                asyncio.create_task(
                    self.evaluate_one(prompt, target_client, example, split)
                )
                for example in batch
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            budget_error = next(
                (result for result in results if isinstance(result, StudyBudgetReached)),
                None,
            )
            if budget_error:
                raise budget_error
            unexpected = [
                result
                for result in results
                if isinstance(result, BaseException) and not isinstance(result, ModelCallFailed)
            ]
            if unexpected:
                raise unexpected[0]

        stats = self.db.prompt_split_stats(self.run_id, prompt.prompt_id, split)
        if split == "dev":
            expected = len(examples)
            eligible = stats["rows_count"] == expected and stats["excluded"] == 0
            self.db.update_prompt_dev_stats(
                prompt.prompt_id,
                correct=stats["correct"],
                total=stats["total"],
                excluded=stats["excluded"],
                accuracy=stats["accuracy"],
                eligible=eligible,
            )

    async def evaluate_one(
        self,
        prompt: PromptRecord,
        target_client: BaseModelClient,
        example: Example,
        split: str,
    ) -> None:
        context = {
            "benchmark": prompt.benchmark,
            "task": prompt.task,
            "target_key": prompt.target_key,
            "method": prompt.method,
            "candidate_index": prompt.candidate_index,
            "split": split,
            "example_key": example.key,
        }
        system_prompt = prompt.prompt_text
        user_input = target_user_input(example, self.config["protocol"])
        try:
            result, call_id, latency_ms = await generate_with_retries(
                client=target_client,
                db=self.db,
                run_id=self.run_id,
                budget=self.budget,
                role="target",
                context=context,
                purpose=f"target_{split}_evaluation",
                system=system_prompt,
                user=user_input,
                temperature=target_client.temperature,
                max_output_tokens=target_client.max_output_tokens,
                retry_settings=self.retry_settings,
            )
            score = self.score_engine.score(example, result.text)
            self.db.insert_evaluation(
                run_id=self.run_id,
                prompt=prompt,
                split=split,
                example=example,
                api_call_id=call_id,
                system_prompt=system_prompt,
                user_input=user_input,
                result=result,
                score=score,
                excluded=False,
                exclusion_reason=None,
                latency_ms=latency_ms,
            )
        except StudyBudgetReached:
            raise
        except ModelCallFailed as exc:
            self.db.insert_evaluation(
                run_id=self.run_id,
                prompt=prompt,
                split=split,
                example=example,
                api_call_id=exc.last_call_id,
                system_prompt=system_prompt,
                user_input=user_input,
                result=None,
                score=None,
                excluded=True,
                exclusion_reason=str(exc),
                latency_ms=None,
            )


def planned_call_counts(config: dict[str, Any], target_count: int | None = None, task_count: int | None = None) -> dict[str, int]:
    protocol = config["protocol"]
    targets = target_count if target_count is not None else len(config["models"]["targets"])
    tasks = task_count if task_count is not None else len(config["tasks"])
    dev = int(protocol["development_examples"])
    test = int(protocol["test_examples"])
    ape = int(protocol["ape_candidates"])
    opro = int(protocol["opro_candidates"])
    baseline_count = 3  # original, human, one-shot
    target_dev = tasks * targets * dev * (baseline_count + ape + opro)
    target_test = tasks * targets * test * 5
    optimizer = tasks * targets * (1 + ape + opro)
    return {
        "target_dev_calls": target_dev,
        "target_test_calls": target_test,
        "optimizer_calls": optimizer,
        "total_calls": target_dev + target_test + optimizer,
    }


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def export_results(config: dict[str, Any], run_id: str, db: StudyDB | None = None) -> Path:
    output_root = Path(config["paths"]["output_root"])
    run_dir = output_root / run_id
    export_dir = run_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    owns_db = db is None
    if db is None:
        db = StudyDB(run_dir / "study.sqlite3")

    try:
        prompt_rows = [dict(row) for row in db.conn.execute(
            """
            SELECT * FROM prompts WHERE run_id=?
            ORDER BY benchmark, task, target_key, method, candidate_index
            """,
            (run_id,),
        ).fetchall()]
        prompt_fields = [
            "prompt_id", "benchmark", "task", "target_key", "target_provider", "target_model",
            "method", "candidate_index", "prompt_text", "prompt_sha256", "prompt_chars",
            "optimizer_call_id", "duplicate_of_prompt_id", "dev_correct", "dev_total",
            "dev_excluded", "dev_accuracy", "eligible", "selected", "created_at", "updated_at",
        ]
        write_csv(export_dir / "prompts.csv", prompt_fields, prompt_rows)

        split_rows = [dict(row) for row in db.conn.execute(
            """
            SELECT benchmark, task, example_id, example_key, split, input_text, target, stratum, raw_json
            FROM examples WHERE run_id=? ORDER BY benchmark, task, split, example_id
            """,
            (run_id,),
        ).fetchall()]
        write_csv(
            export_dir / "splits.csv",
            ["benchmark", "task", "example_id", "example_key", "split", "input_text", "target", "stratum", "raw_json"],
            split_rows,
        )

        api_metadata_rows = [dict(row) for row in db.conn.execute(
            """
            SELECT call_id, role, provider, requested_model, actual_model, response_id,
                   benchmark, task, target_key, method, candidate_index, split, example_key,
                   attempt, purpose, requested_at, latency_ms, success, finish_reason,
                   input_tokens, output_tokens, total_tokens, cached_input_tokens, reasoning_tokens,
                   error_type, error_message
            FROM api_calls WHERE run_id=? ORDER BY requested_at, call_id
            """,
            (run_id,),
        ).fetchall()]
        api_fields = [
            "call_id", "role", "provider", "requested_model", "actual_model", "response_id",
            "benchmark", "task", "target_key", "method", "candidate_index", "split", "example_key",
            "attempt", "purpose", "requested_at", "latency_ms", "success", "finish_reason",
            "input_tokens", "output_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens",
            "error_type", "error_message",
        ]
        write_csv(export_dir / "api_calls.csv", api_fields, api_metadata_rows)

        with (export_dir / "api_calls.jsonl").open("w", encoding="utf-8") as handle:
            cursor = db.conn.execute(
                "SELECT * FROM api_calls WHERE run_id=? ORDER BY requested_at, call_id",
                (run_id,),
            )
            for row in cursor:
                handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

        with (export_dir / "responses.jsonl").open("w", encoding="utf-8") as handle:
            cursor = db.conn.execute(
                """
                SELECT e.*, p.prompt_text, p.prompt_chars, p.selected,
                       x.input_text AS benchmark_input, x.target AS benchmark_target, x.raw_json,
                       a.provider, a.requested_model, a.actual_model, a.response_id, a.finish_reason
                FROM evaluations e
                JOIN prompts p ON p.prompt_id=e.prompt_id
                JOIN examples x ON x.run_id=e.run_id AND x.example_key=e.example_key
                LEFT JOIN api_calls a ON a.call_id=e.api_call_id
                WHERE e.run_id=?
                ORDER BY e.benchmark, e.task, e.target_key, e.method, e.candidate_index, e.split, e.example_key
                """,
                (run_id,),
            )
            for row in cursor:
                handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

        by_task_rows = [dict(row) for row in db.conn.execute(
            """
            SELECT
                p.benchmark, p.task, p.target_key, p.target_provider, p.target_model,
                p.method, e.split, p.prompt_id, p.prompt_chars,
                SUM(CASE WHEN e.correct=1 THEN 1 ELSE 0 END) AS correct,
                SUM(CASE WHEN e.excluded=0 THEN 1 ELSE 0 END) AS completed,
                SUM(CASE WHEN e.excluded=1 THEN 1 ELSE 0 END) AS excluded,
                COUNT(*) AS planned,
                CASE WHEN SUM(CASE WHEN e.excluded=0 THEN 1 ELSE 0 END) > 0
                     THEN 1.0 * SUM(CASE WHEN e.correct=1 THEN 1 ELSE 0 END)
                          / SUM(CASE WHEN e.excluded=0 THEN 1 ELSE 0 END)
                     ELSE NULL END AS accuracy,
                SUM(e.input_tokens) AS input_tokens,
                SUM(e.output_tokens) AS output_tokens,
                SUM(e.total_tokens) AS total_tokens,
                SUM(e.cached_input_tokens) AS cached_input_tokens,
                SUM(e.reasoning_tokens) AS reasoning_tokens,
                AVG(e.latency_ms) AS mean_latency_ms
            FROM prompts p
            JOIN evaluations e ON e.prompt_id=p.prompt_id AND e.run_id=p.run_id
            WHERE p.run_id=? AND p.selected=1
            GROUP BY p.benchmark, p.task, p.target_key, p.target_provider, p.target_model,
                     p.method, e.split, p.prompt_id, p.prompt_chars
            ORDER BY p.benchmark, p.task, p.target_key, p.method, e.split
            """,
            (run_id,),
        ).fetchall()]
        task_fields = [
            "benchmark", "task", "target_key", "target_provider", "target_model", "method", "split",
            "prompt_id", "prompt_chars", "correct", "completed", "excluded", "planned", "accuracy",
            "input_tokens", "output_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens",
            "mean_latency_ms",
        ]
        write_csv(export_dir / "results_by_task.csv", task_fields, by_task_rows)

        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in by_task_rows:
            grouped[(row["target_key"], row["method"], row["split"])].append(row)
        overall_rows: list[dict[str, Any]] = []
        for (target_key, method, split), rows in sorted(grouped.items()):
            correct = sum(int(row["correct"] or 0) for row in rows)
            completed = sum(int(row["completed"] or 0) for row in rows)
            excluded = sum(int(row["excluded"] or 0) for row in rows)
            task_accuracies = [float(row["accuracy"]) for row in rows if row["accuracy"] is not None]
            overall_rows.append(
                {
                    "target_key": target_key,
                    "method": method,
                    "split": split,
                    "tasks": len(rows),
                    "correct": correct,
                    "completed": completed,
                    "excluded": excluded,
                    "micro_accuracy": (correct / completed) if completed else None,
                    "macro_task_accuracy": (
                        sum(task_accuracies) / len(task_accuracies) if task_accuracies else None
                    ),
                    "input_tokens": sum(int(row["input_tokens"] or 0) for row in rows),
                    "output_tokens": sum(int(row["output_tokens"] or 0) for row in rows),
                    "total_tokens": sum(int(row["total_tokens"] or 0) for row in rows),
                }
            )
        write_csv(
            export_dir / "results_overall.csv",
            [
                "target_key", "method", "split", "tasks", "correct", "completed", "excluded",
                "micro_accuracy", "macro_task_accuracy", "input_tokens", "output_tokens", "total_tokens",
            ],
            overall_rows,
        )

        gap_rows: list[dict[str, Any]] = []
        lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for row in by_task_rows:
            lookup[(row["benchmark"], row["task"], row["target_key"], row["method"] + ":" + row["split"])] = row
        identities = sorted({
            (row["benchmark"], row["task"], row["target_key"], row["method"])
            for row in by_task_rows
        })
        for benchmark, task, target_key, method in identities:
            dev_row = lookup.get((benchmark, task, target_key, method + ":dev"))
            test_row = lookup.get((benchmark, task, target_key, method + ":test"))
            if not dev_row or not test_row:
                continue
            dev_accuracy = dev_row["accuracy"]
            test_accuracy = test_row["accuracy"]
            gap_rows.append(
                {
                    "benchmark": benchmark,
                    "task": task,
                    "target_key": target_key,
                    "method": method,
                    "dev_accuracy": dev_accuracy,
                    "test_accuracy": test_accuracy,
                    "dev_minus_test_gap": (
                        float(dev_accuracy) - float(test_accuracy)
                        if dev_accuracy is not None and test_accuracy is not None
                        else None
                    ),
                }
            )
        write_csv(
            export_dir / "dev_test_gap.csv",
            ["benchmark", "task", "target_key", "method", "dev_accuracy", "test_accuracy", "dev_minus_test_gap"],
            gap_rows,
        )

        usage_rows = [dict(row) for row in db.conn.execute(
            """
            SELECT role, provider, requested_model,
                   COUNT(*) AS calls,
                   SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) AS successful_calls,
                   SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) AS failed_attempts,
                   SUM(input_tokens) AS input_tokens,
                   SUM(output_tokens) AS output_tokens,
                   SUM(total_tokens) AS total_tokens,
                   SUM(cached_input_tokens) AS cached_input_tokens,
                   SUM(reasoning_tokens) AS reasoning_tokens,
                   AVG(latency_ms) AS mean_latency_ms
            FROM api_calls WHERE run_id=?
            GROUP BY role, provider, requested_model
            ORDER BY role, provider, requested_model
            """,
            (run_id,),
        ).fetchall()]
        write_csv(
            export_dir / "usage_by_model.csv",
            [
                "role", "provider", "requested_model", "calls", "successful_calls", "failed_attempts",
                "input_tokens", "output_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens",
                "mean_latency_ms",
            ],
            usage_rows,
        )

        manifest = build_manifest(config, run_id, db)
        (export_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (export_dir / "study_config.resolved.json").write_text(
            json.dumps(config_for_hash(config), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return export_dir
    finally:
        if owns_db:
            db.close()


def build_manifest(config: dict[str, Any], run_id: str, db: StudyDB) -> dict[str, Any]:
    benchmark_root = Path(config["paths"]["benchmark_root"])
    dataset_files: list[dict[str, str]] = []
    for entry in config["tasks"]:
        benchmark = entry["benchmark"]
        task = entry["name"]
        if benchmark == "lmentry":
            path = benchmark_root / "lmentry" / "data" / f"{task}.json"
        elif benchmark == "bbh":
            path = benchmark_root / "bbh" / "bbh" / f"{task}.json"
        else:
            folder = task if task.startswith("bbeh_") else f"bbeh_{task}"
            path = benchmark_root / "bbeh" / "bbeh" / "benchmark_tasks" / folder / "task.json"
        if path.exists():
            dataset_files.append(
                {
                    "path": path.relative_to(benchmark_root).as_posix(),
                    "sha256": sha256_file(path),
                }
            )

    packages = {}
    for package_name in (
        "openai", "anthropic", "python-dotenv",
        "PyYAML", "num2words",
    ):
        try:
            packages[package_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            packages[package_name] = None

    actual_models = [dict(row) for row in db.conn.execute(
        """
        SELECT provider, requested_model, actual_model, COUNT(*) AS calls
        FROM api_calls WHERE run_id=? AND success=1
        GROUP BY provider, requested_model, actual_model
        ORDER BY provider, requested_model, actual_model
        """,
        (run_id,),
    ).fetchall()]

    return {
        "run_id": run_id,
        "study_id": config["study_id"],
        "created_at": utc_now(),
        "script_version": SCRIPT_VERSION,
        "runner_source_sha256": sha256_file(Path(__file__).resolve()),
        "human_prompts_sha256": config_for_hash(config)["provenance"]["human_prompts_sha256"],
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "resolved_config_sha256": sha256_text(canonical_json(config_for_hash(config))),
        "dataset_files": dataset_files,
        "actual_models_observed": actual_models,
        "database": portable_relative_path(
            db.path,
            Path(config.get("_config_dir", Path.cwd())).parent,
        ),
        "counts": {
            "api_calls": db.count_api_calls(run_id),
            "prompts": db.count_prompts(run_id),
            "evaluations": db.count_evaluations(run_id),
        },
    }


def validate_study(config: dict[str, Any], allow_missing_human: bool = False, check_api_keys: bool = False) -> None:
    benchmark_root = Path(config["paths"]["benchmark_root"])
    human_path = Path(config["paths"]["human_prompts"])
    human_prompts = load_human_prompts(human_path)
    protocol = config["protocol"]

    task_keys: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    for entry in config["tasks"]:
        benchmark = entry["benchmark"]
        task = entry["name"]
        key = f"{benchmark}:{task}"
        if key in task_keys:
            raise ValidationError(f"Duplicate task in config: {key}")
        task_keys.add(key)
        counts[benchmark] += 1
        examples = load_task_examples(benchmark_root, benchmark, task)
        needed = int(protocol["development_examples"]) + int(protocol["test_examples"])
        if len(examples) < needed:
            raise ValidationError(f"{key} has {len(examples)} examples; {needed} required")
        canonical_key = f"{benchmark}:{examples[0].task}"
        human_value = human_prompts.get(canonical_key)
        if human_prompt_missing(human_value) and not allow_missing_human:
            raise ValidationError(f"Human prompt is missing/TODO for {canonical_key}")

    if len(config["tasks"]) != 20:
        print(f"[warning] protocol currently has {len(config['tasks'])} tasks, not 20")
    expected_distribution = {"lmentry": 7, "bbh": 6, "bbeh": 7}
    if dict(counts) != expected_distribution:
        print(
            f"[warning] task distribution is {dict(counts)}, expected {expected_distribution}",
            file=sys.stderr,
        )

    # Instantiate the scorer to catch missing LMentry dependencies before spending money.
    ScoreEngine(benchmark_root, config)

    targets = config["models"].get("targets", {})
    if len(targets) != 2:
        print(f"[warning] configured target count is {len(targets)}, not 2")
    for key, settings in targets.items():
        if "provider" not in settings or "model" not in settings:
            raise ValidationError(f"Model target {key} needs provider and model")
        if settings.get("temperature") is None:
            raise ValidationError(f"Model target {key} must record an explicit temperature")
    optimizer = config["models"].get("optimizer", {})
    if "provider" not in optimizer or "model" not in optimizer:
        raise ValidationError("models.optimizer needs provider and model")

    if check_api_keys:
        required_env = sorted({
            str(settings.get("api_key_env"))
            for settings in list(targets.values()) + [optimizer]
            if settings.get("api_key_env")
        })
        missing = [name for name in required_env if not os.environ.get(name)]
        if missing:
            raise ValidationError(f"Missing API key environment variables: {missing}")

    print("Validation passed.")
    print(f"Tasks: {len(config['tasks'])} ({dict(counts)})")
    print(
        f"Split per task: {protocol['development_examples']} dev + "
        f"{protocol['test_examples']} test"
    )
    print(
        f"Search budget: {protocol['ape_candidates']} APE + "
        f"{protocol['opro_candidates']} OPRO candidates"
    )


def print_plan(config: dict[str, Any], target_count: int | None = None, task_count: int | None = None) -> None:
    counts = planned_call_counts(config, target_count=target_count, task_count=task_count)
    print("Planned logical calls before retries or resume caching:")
    for key, value in counts.items():
        print(f"  {key}: {value:,}")
    print("\nThe SQLite cache makes reruns resume from completed calls.")


def print_status(config: dict[str, Any]) -> None:
    run_id = make_run_id(config)
    run_dir = Path(config["paths"]["output_root"]) / run_id
    db_path = run_dir / "study.sqlite3"
    if not db_path.exists():
        print(f"No database yet for run {run_id}")
        return
    db = StudyDB(db_path)
    try:
        print(f"Run ID: {run_id}")
        print(f"API call attempts: {db.count_api_calls(run_id):,}")
        print(f"Prompts: {db.count_prompts(run_id):,}")
        print(f"Evaluations: {db.count_evaluations(run_id):,}")
        rows = db.conn.execute(
            """
            SELECT benchmark, task, target_key,
                   SUM(CASE WHEN split='test' THEN 1 ELSE 0 END) AS test_evaluations
            FROM evaluations WHERE run_id=?
            GROUP BY benchmark, task, target_key
            ORDER BY benchmark, task, target_key
            """,
            (run_id,),
        ).fetchall()
        if rows:
            print("\nCompleted task/target records:")
            for row in rows:
                print(
                    f"  {row['benchmark']}:{row['task']} / {row['target_key']}: "
                    f"{int(row['test_evaluations'] or 0)} test evaluations"
                )
    finally:
        db.close()


def parse_csv_set(value: str | None) -> set[str] | None:
    if not value:
        return None
    items = {item.strip() for item in value.split(",") if item.strip()}
    return items or None


def make_pilot_config(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    pilot = json.loads(json.dumps(config_for_hash(config)))
    pilot["paths"] = dict(config["paths"])
    pilot["_config_path"] = config["_config_path"]
    pilot["_config_dir"] = config["_config_dir"]
    pilot["study_id"] = f"{pilot['study_id']}-pilot"
    pilot["protocol"]["development_examples"] = int(args.dev_examples)
    pilot["protocol"]["test_examples"] = int(args.test_examples)
    pilot["protocol"]["ape_candidates"] = int(args.candidates)
    pilot["protocol"]["opro_candidates"] = int(args.candidates)

    selected_tasks = parse_csv_set(args.tasks)
    if selected_tasks:
        pilot["tasks"] = [
            entry
            for entry in pilot["tasks"]
            if f"{entry['benchmark']}:{entry['name']}" in selected_tasks
        ]
    else:
        pilot["tasks"] = pilot["tasks"][:1]
    if not pilot["tasks"]:
        raise ValidationError("Pilot task filter matched no configured tasks")
    return pilot


async def execute_run(config: dict[str, Any], filters: RunFilters) -> None:
    runner: StudyRunner | None = None
    raised: BaseException | None = None
    try:
        runner = StudyRunner(config, filters)
        await runner.run()
    except StudyBudgetReached as exc:
        raised = exc
        print(f"\nStopped safely: {exc}")
    except BaseException as exc:
        raised = exc
    finally:
        if runner is not None:
            try:
                export_dir = export_results(config, runner.run_id, runner.db)
                print(f"\nExports updated: {export_dir}")
            finally:
                await runner.close()
    if raised is not None and not isinstance(raised, StudyBudgetReached):
        raise raised


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a resumable APE/OPRO prompt-engineering benchmark study."
    )
    parser.add_argument(
        "--config",
        default=Path(__file__).resolve().parents[1] / "config" / "study_config.yaml",
        help="Path to the study YAML file (default: config/study_config.yaml)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    setup_parser = subparsers.add_parser("setup", help="Download benchmark repositories")
    setup_parser.add_argument("--force", action="store_true", help="Replace existing downloads")

    validate_parser = subparsers.add_parser("validate", help="Validate protocol, tasks, and scorers")
    validate_parser.add_argument("--allow-missing-human", action="store_true")
    validate_parser.add_argument("--check-api-keys", action="store_true")

    subparsers.add_parser("plan", help="Print the planned logical call count")
    subparsers.add_parser("status", help="Show checkpoint progress")
    subparsers.add_parser("export", help="Regenerate CSV/JSONL exports from SQLite")

    run_parser = subparsers.add_parser("run", help="Run or resume the full study")
    run_parser.add_argument(
        "--targets",
        help="Comma-separated target keys, e.g. openai,anthropic,xai",
    )
    run_parser.add_argument(
        "--tasks",
        help="Comma-separated benchmark:task keys from the config",
    )
    run_parser.add_argument("--allow-missing-human", action="store_true")
    run_parser.add_argument(
        "--max-new-api-calls",
        type=int,
        help="Safety cap for this invocation; rerun the same command to resume",
    )

    pilot_parser = subparsers.add_parser("pilot", help="Run a small, separate pilot study")
    pilot_parser.add_argument("--targets", help="Comma-separated target keys; defaults to first target")
    pilot_parser.add_argument("--tasks", help="Comma-separated benchmark:task keys; defaults to first task")
    pilot_parser.add_argument("--dev-examples", type=int, default=3)
    pilot_parser.add_argument("--test-examples", type=int, default=5)
    pilot_parser.add_argument("--candidates", type=int, default=3)
    pilot_parser.add_argument("--max-new-api-calls", type=int, default=500)
    pilot_parser.add_argument(
        "--require-human",
        action="store_true",
        help="Fail if the pilot task's human prompt is still TODO",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        config = load_config(Path(args.config))
        if args.command == "setup":
            setup_benchmarks(config, force=args.force)
            return 0
        if args.command == "validate":
            validate_study(
                config,
                allow_missing_human=args.allow_missing_human,
                check_api_keys=args.check_api_keys,
            )
            return 0
        if args.command == "plan":
            print_plan(config)
            return 0
        if args.command == "status":
            print_status(config)
            return 0
        if args.command == "export":
            run_id = make_run_id(config)
            db_path = Path(config["paths"]["output_root"]) / run_id / "study.sqlite3"
            if not db_path.exists():
                raise ValidationError(f"No database found for run {run_id}: {db_path}")
            export_dir = export_results(config, run_id)
            print(f"Exports written to {export_dir}")
            return 0
        if args.command == "run":
            filters = RunFilters(
                targets=parse_csv_set(args.targets),
                task_keys=parse_csv_set(args.tasks),
                allow_missing_human=bool(args.allow_missing_human),
                max_new_api_calls=args.max_new_api_calls,
            )
            asyncio.run(execute_run(config, filters))
            return 0
        if args.command == "pilot":
            pilot = make_pilot_config(config, args)
            targets = parse_csv_set(args.targets)
            if targets is None:
                targets = {next(iter(pilot["models"]["targets"]))}
            filters = RunFilters(
                targets=targets,
                task_keys=None,
                allow_missing_human=not bool(args.require_human),
                max_new_api_calls=args.max_new_api_calls,
            )
            print_plan(pilot, target_count=len(targets), task_count=len(pilot["tasks"]))
            asyncio.run(execute_run(pilot, filters))
            return 0
        parser.error(f"Unhandled command: {args.command}")
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Completed calls remain checkpointed in SQLite.", file=sys.stderr)
        return 130
    except StudyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())