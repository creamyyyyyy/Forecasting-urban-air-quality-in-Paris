"""Verify persisted stage-one artifacts against the original CSV with stdlib only."""

import csv
import json
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class StageOneOutputs(unittest.TestCase):
    def test_hourly_alignment_values_and_splits(self):
        with (ROOT / "data/raw/Raw_DATA.csv").open(encoding="utf-8", newline="") as stream:
            source = list(csv.reader(stream))
        by_hour = {r[1]: (i, r) for i, r in enumerate(source, 1)}
        self.assertEqual(len(by_hour), len(source))
        hourly = read_rows("data/processed/hourly_cleaned.csv")
        masks = read_rows("data/processed/observed_mask.csv")
        manifest = json.loads((ROOT / "outputs/data_audit/split_indices.json").read_text())
        splits = manifest["splits"]
        total = len(hourly)
        cuts = [0, total * 64 // 100, total * 80 // 100, total]
        start = datetime.fromisoformat(min(by_hour))
        self.assertEqual(hourly[-1]["timestamp"], max(by_hour))
        valid = Counter()
        for i, (row, mask) in enumerate(zip(hourly, masks, strict=True)):
            stamp = (start + timedelta(hours=i)).isoformat()
            self.assertEqual((row["timestamp"], mask["timestamp"]), (stamp, stamp))
            split = "train" if i < cuts[1] else "validation" if i < cuts[2] else "test"
            self.assertEqual(row["split"], split)
            if stamp in by_hour:
                number, original = by_hour[stamp]
                self.assertEqual((row["csv_row"], row["target_raw"], row["column_6_raw"]),
                                 (str(number), original[9], original[5]))
                for j, field in enumerate(("CO", "PM10", "PM2_5", "NO", "NO2"), 7):
                    if original[j] == "-999":
                        self.assertEqual(row[field], "")
                    else:
                        self.assertEqual(float(row[field]), float(original[j]))
            else:
                self.assertFalse(any(row[k] for k in mask if k != "timestamp"))
                self.assertEqual(row["csv_row"], "")
            for field, flag in mask.items():
                if field != "timestamp":
                    self.assertEqual(flag, str(bool(row[field])))
            self.assertEqual(row["y_true"], row["PM2_5"])
            self.assertEqual(row["target_observed"], mask["PM2_5"])
            valid[split] += bool(row["y_true"])
        for name, left, right in zip(("train", "validation", "test"), cuts, cuts[1:]):
            self.assertEqual(splits[name], {
                "start_index": left, "stop_index_exclusive": right,
                "first_timestamp": hourly[left]["timestamp"], "last_timestamp": hourly[right-1]["timestamp"],
                "hours": right-left, "valid_targets": valid[name],
            })
