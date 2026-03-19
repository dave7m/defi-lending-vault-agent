export const HISTORICAL_FIELDS = [
  "supplyApy",
  "borrowApy",
  "utilization",
  "supplyAssets",
  "borrowAssets",
] as const;

export type HistoricalField = (typeof HISTORICAL_FIELDS)[number];

export interface HistoricalPoint {
  x: number;
  y: string | null;
}

export type HistoricalSeries = HistoricalPoint[];

export type HistoricalSeriesByField = Record<HistoricalField, HistoricalSeries>;

interface RawHistoricalPoint {
  x: number | string;
  y: number | string | null;
}

export type RawHistoricalSeriesByField = Partial<
  Record<HistoricalField, RawHistoricalPoint[] | null | undefined>
>;

export function normalizeHistoricalData(
  seriesByField: RawHistoricalSeriesByField,
): HistoricalSeriesByField {
  const timestamps = new Set<number>();

  for (const field of HISTORICAL_FIELDS) {
    for (const point of seriesByField[field] ?? []) {
      timestamps.add(toTimestamp(point.x));
    }
  }

  const orderedTimestamps = [...timestamps].sort((left, right) => left - right);

  return Object.fromEntries(
    HISTORICAL_FIELDS.map((field) => {
      const pointsByTimestamp = new Map<number, string | null>();

      for (const point of seriesByField[field] ?? []) {
        pointsByTimestamp.set(toTimestamp(point.x), toNumericValue(point.y));
      }

      const alignedSeries = orderedTimestamps.map((timestamp) => ({
        x: timestamp,
        y: pointsByTimestamp.get(timestamp) ?? null,
      }));

      return [field, alignedSeries];
    }),
  ) as HistoricalSeriesByField;
}

function toTimestamp(value: number | string): number {
  const numericValue = Number(value);

  if (!Number.isFinite(numericValue)) {
    throw new Error(`Invalid historical timestamp: ${String(value)}`);
  }

  return numericValue;
}

function toNumericValue(value: number | string | null): string | null {
  if (value == null) {
    return null;
  }

  const numericValue = Number(value);

  if (!Number.isFinite(numericValue)) {
    throw new Error(`Invalid historical value: ${String(value)}`);
  }

  return String(value);
}
