import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import csv
import random


def format_currency(amount: float) -> str:
    return f"${amount:,.0f}"


def format_percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def extract_offer(review_notes: str) -> str:
    if not isinstance(review_notes, str):
        return ""
    # Split on em dash if present to isolate the final offer language
    if "—" in review_notes:
        offer_text = review_notes.split("—")[-1]
    elif "-" in review_notes:
        offer_text = review_notes.split("-")[-1]
    else:
        offer_text = review_notes
    return offer_text.strip().rstrip(".") + "."


def build_player_section(row: Dict[str, str]) -> str:
    ordered_columns = [
        "Player",
        "NoTrips",
        "Last_3_ADT",
        "YTDLoss",
        "YTDRI",
        "n_bets",
        "day_of_trip",
        "p_value",
        "unusual",
        "daily_actual",
        "median_daily_loss",
        "lodger",
        "reactivated",
        "freq_trend",
        "NSU",
        "LargestLoss",
        "TripRI",
        "TripLoss",
        "TripTheo",
        "loss_threshold",
    ]
    parts = ["<PLAYER DATA>"]
    header = "\t".join(ordered_columns)
    values = "\t".join(str(row.get(col, "")) for col in ordered_columns)
    parts.append(header)
    parts.append(values)
    return "\n".join(parts)


def build_thoughts(row: Dict[str, str]) -> List[str]:
    thoughts = []
    loss_value = row.get("TripLoss")
    if loss_value not in (None, ""):
        thoughts.append(f"Trip loss recorded at {format_currency(float(loss_value))}.")

    trip_ri = row.get("TripRI")
    if trip_ri not in (None, ""):
        thoughts.append(f"Trip RI observed at {format_percentage(float(trip_ri))}.")

    nsu_flag = row.get("NSU")
    if nsu_flag not in (None, ""):
        nsu_text = "is" if int(float(nsu_flag)) == 1 else "is not"
        thoughts.append(f"Player {nsu_text} a new sign-up.")

    lodger_flag = row.get("lodger")
    if lodger_flag not in (None, ""):
        lodger_text = "is" if int(float(lodger_flag)) == 1 else "is not"
        thoughts.append(f"Player {lodger_text} a lodger.")

    freq_trend = row.get("freq_trend")
    if freq_trend not in (None, ""):
        thoughts.append(f"Frequency trend tagged as {str(freq_trend).strip()}.")

    return thoughts


def build_prompt(base_instruction: str, player_section: str, thoughts: List[str]) -> str:
    lines = [base_instruction.strip(), "", player_section.strip(), ""]
    for thought in thoughts:
        lines.append("<THOUGHT>")
        lines.append(thought)
        lines.append("")
    lines.append("<OFFER>:")
    return "\n".join(lines)


def build_thoughts_only_prompt(base_instruction: str, thoughts: List[str]) -> str:
    lines = [base_instruction.strip(), ""]
    for thought in thoughts:
        lines.append("<THOUGHT>")
        lines.append(thought)
        lines.append("")
    lines.append("<OFFER>:")
    return "\n".join(lines)


def serialize_tmp(records: List[Dict[str, str]], output_path: Path) -> None:
    lines: List[str] = []
    for record in records:
        prompt_full = record["prompt_full"].replace("\"", "\\\"")
        lines.append(f"input: \"{prompt_full}\"")
        lines.append("")
        lines.append(f"Target: {record['target']}")
        lines.append("")
        lines.append("")
    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def prepare_dataset(args: argparse.Namespace) -> None:
    with open(args.source, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    base_instruction = (
        "You are a seasoned veteran in the casino marketing space, and you're job "
        "is to create an offer for the following player, using some hints about "
        "their play characteristics."
    )

    records: List[Dict[str, str]] = []
    for row in rows:
        player_section = build_player_section(row)
        thoughts = build_thoughts(row)
        full_prompt = build_prompt(base_instruction, player_section, thoughts)
        thoughts_only_prompt = build_thoughts_only_prompt(base_instruction, thoughts)
        target = extract_offer(row.get("Review_Notes", ""))
        records.append(
            {
                "player_id": int(float(row.get("Player", 0))),
                "prompt_full": full_prompt,
                "prompt_thoughts": thoughts_only_prompt,
                "target": target,
            }
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Serialize tmp.txt for backward compatibility
    serialize_tmp(records, Path(args.tmp_path))

    # Create train/val/test splits
    rng = random.Random(args.seed)
    shuffled_records = records[:]
    rng.shuffle(shuffled_records)

    total = len(shuffled_records)
    test_count = max(1, int(total * args.test_size)) if total > 0 else 0
    train_pool = shuffled_records[:-test_count] if test_count > 0 else shuffled_records[:]
    test_split = shuffled_records[-test_count:] if test_count > 0 else []

    val_count = max(1, int(len(train_pool) * args.val_size)) if len(train_pool) > 1 else 0
    val_split = train_pool[:val_count]
    train_split = train_pool[val_count:]

    splits = {
        "train": train_split,
        "val": val_split,
        "test": test_split,
    }

    for split_name, split_records in splits.items():
        split_path = output_dir / f"{split_name}.jsonl"
        with split_path.open("w", encoding="utf-8") as f:
            for record in split_records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest_path = output_dir / "manifest.json"
    manifest = {
        "source_csv": os.path.abspath(args.source),
        "tmp_path": os.path.abspath(args.tmp_path),
        "splits": {name: len(items) for name, items in splits.items()},
        "seed": args.seed,
        "test_size": args.test_size,
        "val_size": args.val_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare fine-tuning data for simulated player offers.")
    parser.add_argument("--source", type=str, default="simulated_player_offers.csv")
    parser.add_argument("--tmp-path", type=str, default="tmp.txt")
    parser.add_argument("--output-dir", type=str, default="prepared_data")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    prepare_dataset(parse_args())
