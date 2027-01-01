
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from faster_whisper import WhisperModel

from pipeline import (
    MODEL_LOCK,
    build_default_registry,
    collect_input_files,
    process_record,
)
from src.db.storage import (
    initialize_database,
    queue_batch_files,
    get_batch_files,
    save_processed_record,
    update_batch_file,
    retry_failed_batch_files,
)
from src.extractors.audio import AudioExtractor
from src.nlp.extract import load_glossary


def main():
    parser = argparse.ArgumentParser(
        description="NEBULA resumable batch processor."
    )
    parser.add_argument("input", type=Path, help="Input file or folder.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/batch"),
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/nebula.db"),
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--no-preprocess", action="store_true")
    parser.add_argument("--no-nlp", action="store_true")
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--no-vad", action="store_true")

    args = parser.parse_args()

    started = time.perf_counter()
    workers = max(1, min(args.workers, 4))
    use_preprocess = not args.no_preprocess
    use_nlp = not args.no_nlp

    initialize_database(args.db)
    registry = build_default_registry()

    input_files = collect_input_files(args.input, registry)

    if not input_files:
        print(f"No supported input files found: {args.input}")
        return

    # Register files without resetting existing DONE or FAILED states.
    queue_batch_files(input_files, args.db)

    # Retry FAILED files only when explicitly requested.
    if args.retry_failed:
        retried = retry_failed_batch_files(
            file_paths=input_files,
            db_path=args.db,
        )
        print(f"Failed files queued for retry: {retried}")

    # Process only QUEUED files belonging to this invocation.
    queued_paths = {
        row["file_path"]
        for row in get_batch_files(args.db, status="QUEUED")
    }

    pending = [
        path
        for path in input_files
        if str(Path(path)) in queued_paths
    ]

    done_paths = {
        row["file_path"]
        for row in get_batch_files(args.db, status="DONE")
    }

    already_done = sum(
        str(Path(path)) in done_paths
        for path in input_files
    )

    if not pending:
        print("No queued files to process.")
        print(f"Already DONE and skipped: {already_done}")
        return

    # Load Whisper only if the pending files include audio.
    needs_whisper = any(
        AudioExtractor.supports(path)
        for path in pending
    )

    model = None

    if needs_whisper:
        print(
            f"Loading Whisper '{args.model}' "
            f"({args.device}, {args.compute_type})..."
        )

        try:
            model = WhisperModel(
                args.model,
                device=args.device,
                compute_type=args.compute_type,
            )
        except Exception as exc:
            for path in pending:
                update_batch_file(
                    path,
                    "FAILED",
                    failure_reason=f"Model initialization failed: {exc}",
                    db_path=args.db,
                )

            print(f"Model initialization failed: {exc}")
            return

    glossary = load_glossary() if use_nlp else None

    def process_one(path):
        relative = (
            path.relative_to(args.input)
            if args.input.is_dir()
            else Path(path.name)
        )

        output_path = args.output_dir / relative.with_suffix(".json")

        return process_record(
            input_path=path,
            output_path=output_path,
            lecture_id=path.stem,
            model=model,
            use_preprocess=use_preprocess,
            model_name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            vad_filter=not args.no_vad,
            use_nlp=use_nlp,
            glossary=glossary,
            registry=registry,
            model_lock=MODEL_LOCK,
        )

    accepted = 0
    review = 0
    failed = 0
    duplicates = 0

    print(
        f"Processing {len(pending)} queued files "
        f"with {workers} worker(s)..."
    )

    # Workers process records. Only the main thread writes to SQLite.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(process_one, path): path
            for path in pending
        }

        for future in as_completed(future_map):
            path = future_map[future]

            try:
                record = future.result()

                if record.get("status") != "success":
                    reason = (
                        record.get("error")
                        or "Processing returned an error."
                    )

                    update_batch_file(
                        path,
                        "FAILED",
                        failure_reason=str(reason),
                        db_path=args.db,
                    )

                    failed += 1
                    print(f"[FAILED] {path}: {reason}")
                    continue

                saved = save_processed_record(
                    path,
                    record,
                    args.db,
                )

                update_batch_file(
                    path,
                    "DONE",
                    input_hash=saved["input_hash"],
                    processed_record_id=saved["record_id"],
                    db_path=args.db,
                )

                if not saved["inserted"]:
                    duplicates += 1
                    print(f"[DUPLICATE] {path}")

                elif record.get("route") == "HUMAN_REVIEW":
                    review += 1
                    print(f"[REVIEW] {path}")

                else:
                    accepted += 1
                    print(f"[ACCEPTED] {path}")

            except Exception as exc:
                failed += 1

                try:
                    update_batch_file(
                        path,
                        "FAILED",
                        failure_reason=(
                            f"{type(exc).__name__}: {exc}"
                        ),
                        db_path=args.db,
                    )
                except Exception as db_exc:
                    print(
                        f"[DATABASE ERROR] Could not update "
                        f"{path}: {db_exc}"
                    )

                print(
                    f"[FAILED] {path}: "
                    f"{type(exc).__name__}: {exc}"
                )

    elapsed = time.perf_counter() - started

    print("\n========== BATCH SUMMARY ==========")
    print(f"Accepted:          {accepted}")
    print(f"Sent to review:    {review}")
    print(f"Failed:            {failed}")
    print(f"Duplicates skipped:{duplicates:>5}")
    print(f"Already DONE:      {already_done}")
    print(f"Elapsed time:      {elapsed:.2f} seconds")
    print("===================================")


if __name__ == "__main__":
    main()
