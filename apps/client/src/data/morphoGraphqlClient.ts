import { MORPHO_CHAIN_ID, MORPHO_GRAPHQL_URL } from "./marketIds.js";

export type MarketHistoryInterval = "YEAR" | "QUARTER" | "MONTH" | "WEEK" | "DAY" | "HOUR";

export interface MarketHistoryPoint {
  x: number;
  y: string | null;
}

export interface MarketHistoryResult {
  marketId: string;
  supplyApy: MarketHistoryPoint[];
  borrowApy: MarketHistoryPoint[];
  utilization: MarketHistoryPoint[];
  supplyAssets: MarketHistoryPoint[];
  borrowAssets: MarketHistoryPoint[];
}

interface GraphQLErrorItem {
  message?: string;
}

interface GraphQLResponse<T> {
  data?: T;
  errors?: GraphQLErrorItem[];
}

interface RawMarketHistoryPoint {
  x: number | string;
  y: number | string | null;
}

interface MarketHistoryQueryData {
  marketByUniqueKey: {
    uniqueKey: string;
    loanAsset: {
      symbol: string;
      address: string;
      decimals: number;
    } | null;
    collateralAsset: {
      symbol: string;
      address: string;
      decimals: number;
    } | null;
    historicalState: {
      supplyApy: RawMarketHistoryPoint[] | null;
      borrowApy: RawMarketHistoryPoint[] | null;
      supplyAssets: RawMarketHistoryPoint[] | null;
      borrowAssets: RawMarketHistoryPoint[] | null;
      utilization: RawMarketHistoryPoint[] | null;
    } | null;
  } | null;
}

const MARKET_HISTORY_QUERY = `
  query MarketHistory(
    $uniqueKey: String!
    $chainId: Int!
    $options: TimeseriesOptions
  ) {
    marketByUniqueKey(uniqueKey: $uniqueKey, chainId: $chainId) {
      uniqueKey
      loanAsset {
        symbol
        address
        decimals
      }
      collateralAsset {
        symbol
        address
        decimals
      }
      historicalState {
        supplyApy(options: $options) {
          x
          y
        }
        borrowApy(options: $options) {
          x
          y
        }
        supplyAssets(options: $options) {
          x
          y
        }
        borrowAssets(options: $options) {
          x
          y
        }
        utilization(options: $options) {
          x
          y
        }
      }
    }
  }
`;

const MAX_RETRIES = 3;
const RETRY_BASE_DELAY_MS = 500;

export async function fetchMarketHistory(
  uniqueKey: string,
  startTimestamp: number,
  endTimestamp: number,
  interval: MarketHistoryInterval,
): Promise<MarketHistoryResult> {
  validateWindow(startTimestamp, endTimestamp);

  const response = await graphqlRequestWithRetry<MarketHistoryQueryData>({
    query: MARKET_HISTORY_QUERY,
    variables: {
      uniqueKey,
      chainId: MORPHO_CHAIN_ID,
      options: {
        startTimestamp,
        endTimestamp,
        interval,
      },
    },
  });

  const market = response.marketByUniqueKey;

  if (!market) {
    throw new Error(`Morpho market not found for uniqueKey ${uniqueKey}`);
  }

  if (!market.historicalState) {
    throw new Error(`Morpho market ${uniqueKey} did not return historicalState`);
  }

  return {
    marketId: market.uniqueKey,
    supplyApy: parseSeries(market.historicalState.supplyApy),
    borrowApy: parseSeries(market.historicalState.borrowApy),
    utilization: parseSeries(market.historicalState.utilization),
    supplyAssets: parseSeries(market.historicalState.supplyAssets),
    borrowAssets: parseSeries(market.historicalState.borrowAssets),
  };
}

async function graphqlRequestWithRetry<TData>({
  query,
  variables,
}: {
  query: string;
  variables: Record<string, unknown>;
}): Promise<TData> {
  let lastError: unknown;

  for (let attempt = 1; attempt <= MAX_RETRIES; attempt += 1) {
    try {
      return await graphqlRequest<TData>({ query, variables });
    } catch (error) {
      lastError = error;

      if (attempt === MAX_RETRIES || !shouldRetry(error)) {
        break;
      }

      await sleep(RETRY_BASE_DELAY_MS * 2 ** (attempt - 1));
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error("Morpho GraphQL request failed after retries");
}

async function graphqlRequest<TData>({
  query,
  variables,
}: {
  query: string;
  variables: Record<string, unknown>;
}): Promise<TData> {
  let response: Response;

  try {
    response = await fetch(MORPHO_GRAPHQL_URL, {
      method: "POST",
      headers: {
        "content-type": "application/json",
      },
      body: JSON.stringify({ query, variables }),
    });
  } catch (error) {
    throw new Error(`Morpho GraphQL network error: ${toErrorMessage(error)}`);
  }

  if (!response.ok) {
    throw new Error(`Morpho GraphQL request failed with status ${response.status}`);
  }

  let payload: GraphQLResponse<TData>;

  try {
    payload = (await response.json()) as GraphQLResponse<TData>;
  } catch (error) {
    throw new Error(`Morpho GraphQL returned invalid JSON: ${toErrorMessage(error)}`);
  }

  if (payload.errors?.length) {
    const message = payload.errors
      .map((error) => error.message ?? "Unknown GraphQL error")
      .join("; ");
    throw new Error(`Morpho GraphQL error: ${message}`);
  }

  if (!payload.data) {
    throw new Error("Morpho GraphQL response did not include data");
  }

  return payload.data;
}

function parseSeries(points: RawMarketHistoryPoint[] | null): MarketHistoryPoint[] {
  return (points ?? []).map((point) => ({
    x: parseNumber(point.x, "historical timestamp"),
    y: point.y == null ? null : parseScalar(point.y),
  }));
}

function parseNumber(value: number | string, label: string): number {
  const numericValue = Number(value);

  if (!Number.isFinite(numericValue)) {
    throw new Error(`Invalid ${label}: ${String(value)}`);
  }

  return numericValue;
}

function parseScalar(value: number | string): string {
  const scalarValue = String(value);

  if (scalarValue.length === 0) {
    throw new Error("Invalid historical value: empty string");
  }

  return scalarValue;
}

function validateWindow(startTimestamp: number, endTimestamp: number) {
  if (!Number.isInteger(startTimestamp) || !Number.isInteger(endTimestamp)) {
    throw new Error("startTimestamp and endTimestamp must be integer unix timestamps");
  }

  if (startTimestamp >= endTimestamp) {
    throw new Error("startTimestamp must be earlier than endTimestamp");
  }
}

function shouldRetry(error: unknown): boolean {
  const message = toErrorMessage(error).toLowerCase();

  return (
    message.includes("network error") ||
    message.includes("status 429") ||
    message.includes("status 500") ||
    message.includes("status 502") ||
    message.includes("status 503") ||
    message.includes("status 504")
  );
}

function toErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function sleep(milliseconds: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, milliseconds);
  });
}
