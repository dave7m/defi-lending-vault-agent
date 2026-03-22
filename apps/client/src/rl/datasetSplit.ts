// src/rl/datasetSplit.ts

import fs from "node:fs";
import path from "node:path";
import type { DatasetFile } from "./env";

export type DatasetSplit = {
  train: string;
  val: string;
  test: string;
};

export type SplitOptions = {
  trainRatio?: number;
  valRatio?: number;
};

export function loadDataset(datasetPath: string): DatasetFile {
  const raw = fs.readFileSync(path.resolve(datasetPath), "utf8");
  return JSON.parse(raw) as DatasetFile;
}

export function splitDatasetChronologically(
  dataset: DatasetFile,
  opts: SplitOptions = {},
): { train: DatasetFile; val: DatasetFile; test: DatasetFile } {
  const trainRatio = opts.trainRatio ?? 0.6;
  const valRatio = opts.valRatio ?? 0.2;

  const n = dataset.rows.length;
  if (n < 10) {
    throw new Error(`Dataset too small to split safely: ${n} rows`);
  }

  const trainEnd = Math.max(1, Math.floor(n * trainRatio));
  const valEnd = Math.max(trainEnd + 1, Math.floor(n * (trainRatio + valRatio)));

  const trainRows = dataset.rows.slice(0, trainEnd);
  const valRows = dataset.rows.slice(trainEnd, valEnd);
  const testRows = dataset.rows.slice(valEnd);

  if (trainRows.length === 0 || valRows.length === 0 || testRows.length === 0) {
    throw new Error(
      `Invalid split sizes train=${trainRows.length} val=${valRows.length} test=${testRows.length}`,
    );
  }

  const mk = (rows: DatasetFile["rows"]): DatasetFile => ({
    chainId: dataset.chainId,
    window: {
      startTimestamp: rows[0]!.timestamp,
      endTimestamp: rows[rows.length - 1]!.timestamp,
      interval: dataset.window.interval,
    },
    rows,
  });

  return {
    train: mk(trainRows),
    val: mk(valRows),
    test: mk(testRows),
  };
}

export function writeDataset(datasetPath: string, dataset: DatasetFile): void {
  fs.writeFileSync(path.resolve(datasetPath), JSON.stringify(dataset, null, 2), "utf8");
}

export function writeDatasetSplits(
  sourceDatasetPath: string,
  outDir: string,
  opts: SplitOptions = {},
): DatasetSplit {
  const dataset = loadDataset(sourceDatasetPath);
  const splits = splitDatasetChronologically(dataset, opts);

  fs.mkdirSync(path.resolve(outDir), { recursive: true });

  const train = path.resolve(outDir, "train.json");
  const val = path.resolve(outDir, "val.json");
  const test = path.resolve(outDir, "test.json");

  writeDataset(train, splits.train);
  writeDataset(val, splits.val);
  writeDataset(test, splits.test);

  return { train, val, test };
}