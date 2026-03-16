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

export interface VaultV2StateResult {
  vaultAddress: string;
  totalAssets: string;
  assetDecimals?: number;
  marketAllocations: Record<string, string>;
}

export interface VaultReallocateResult {
  timestamp: number;
  marketId: string;
  assets: string;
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

interface VaultV2StateQueryData {
  vaultV2ByAddress: {
    address: string;
    totalAssets: number | string | null;
    asset: {
      decimals: number | null;
    } | null;
    adapters: {
      items:
        | {
            address: string;
            type: string;
          }[]
        | null;
    } | null;
  } | null;
}

interface MarketPositionsQueryData {
  marketPositions: {
    items:
      | {
          state: {
            supplyAssets: number | string | null;
          } | null;
          market: {
            uniqueKey: string;
          };
        }[]
      | null;
  };
}

interface VaultReallocatesQueryData {
  vaultReallocates: {
    items: VaultReallocateQueryItem[] | null;
    pageInfo: {
      countTotal: number;
      count: number;
      skip: number;
      limit: number;
    } | null;
  };
}

interface VaultReallocateQueryItem {
  timestamp: number | string;
  assets: number | string;
  market: {
    uniqueKey: string;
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

const VAULT_V2_STATE_QUERY = `
  query VaultV2State($address: String!, $chainId: Int!) {
    vaultV2ByAddress(address: $address, chainId: $chainId) {
      address
      totalAssets
      asset {
        decimals
      }
      adapters {
        items {
          address
          type
        }
      }
    }
  }
`;

const MARKET_V1_ADAPTER_POSITIONS_QUERY = `
  query MarketV1AdapterPositions($address: String!, $chainId: Int!) {
    marketPositions(where: { userAddress_in: [$address], chainId_in: [$chainId] }) {
      items {
        state {
          supplyAssets
        }
        market {
          uniqueKey
        }
      }
    }
  }
`;

const VAULT_REALLOCATES_QUERY = `
  query VaultReallocates($vaultAddress: String!, $first: Int!, $skip: Int!) {
    vaultReallocates(
      first: $first
      skip: $skip
      orderBy: Timestamp
      orderDirection: Asc
      where: { vaultAddress_in: [$vaultAddress] }
    ) {
      items {
        timestamp
        assets
        market {
          uniqueKey
        }
      }
      pageInfo {
        countTotal
        count
        skip
        limit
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

export async function fetchVaultV2State(address: string): Promise<VaultV2StateResult> {
  const response = await graphqlRequestWithRetry<VaultV2StateQueryData>({
    query: VAULT_V2_STATE_QUERY,
    variables: {
      address,
      chainId: MORPHO_CHAIN_ID,
    },
  });

  const vault = response.vaultV2ByAddress;

  if (!vault) {
    throw new Error(`Morpho vault not found for address ${address}`);
  }

  const marketV1Adapter = (vault.adapters?.items ?? []).find(
    (adapter) => adapter.type === "MorphoMarketV1",
  );

  const marketAllocations = marketV1Adapter
    ? await fetchMarketV1AdapterAllocations(marketV1Adapter.address)
    : {};

  return {
    vaultAddress: vault.address,
    totalAssets: parseScalar(vault.totalAssets ?? "0"),
    ...(vault.asset?.decimals == null ? {} : { assetDecimals: vault.asset.decimals }),
    marketAllocations,
  };
}

export async function fetchVaultReallocates(
  vaultAddress: string,
): Promise<VaultReallocateResult[]> {
  const items = await paginatedItems<VaultReallocateQueryItem>({
    query: VAULT_REALLOCATES_QUERY,
    variables: { vaultAddress },
    connectionKey: "vaultReallocates",
  });

  return items.flatMap((item) => {
    const marketId = item.market?.uniqueKey;

    if (!marketId) {
      return [];
    }

    return [
      {
        timestamp: parseNumber(item.timestamp, "vault reallocate timestamp"),
        marketId,
        assets: parseScalar(item.assets),
      },
    ];
  });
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

async function fetchMarketV1AdapterAllocations(
  adapterAddress: string,
): Promise<Record<string, string>> {
  const response = await graphqlRequestWithRetry<MarketPositionsQueryData>({
    query: MARKET_V1_ADAPTER_POSITIONS_QUERY,
    variables: {
      address: adapterAddress,
      chainId: MORPHO_CHAIN_ID,
    },
  });

  return Object.fromEntries(
    (response.marketPositions.items ?? []).map((position) => [
      position.market.uniqueKey,
      parseScalar(position.state?.supplyAssets ?? "0"),
    ]),
  );
}

async function paginatedItems<TItem>({
  query,
  variables,
  connectionKey,
}: {
  query: string;
  variables: Record<string, unknown>;
  connectionKey: string;
}): Promise<TItem[]> {
  const pageSize = 200;
  const items: TItem[] = [];
  let skip = 0;
  let countTotal = 0;

  do {
    const response = await graphqlRequestWithRetry<
      Record<string, { items: TItem[] | null; pageInfo: { countTotal: number } | null }>
    >({
      query,
      variables: {
        ...variables,
        first: pageSize,
        skip,
      },
    });

    const connection = response[connectionKey];

    if (!connection) {
      throw new Error(`Morpho GraphQL response missing connection ${connectionKey}`);
    }

    items.push(...(connection.items ?? []));
    countTotal = connection.pageInfo?.countTotal ?? items.length;
    skip += pageSize;
  } while (items.length < countTotal);

  return items;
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
