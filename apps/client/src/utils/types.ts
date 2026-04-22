import type { Address, Chain, Hex } from "viem";

export interface ChainConfig {
  chain: Chain;
  rpcUrl: string;
  vaultWhitelist: Address[];
  reallocatorPrivateKey: Hex;
}

export interface MarketParamsV1 {
  loanToken: Address;
  collateralToken: Address;
  irm: Address;
  oracle: Address;
  lltv: bigint;
}

export interface MarketStateV1 {
  totalSupplyAssets: bigint;
  totalSupplyShares: bigint;
  totalBorrowAssets: bigint;
  totalBorrowShares: bigint;
  lastUpdate: bigint;
  fee: bigint;
}

export interface MarketV1Data {
  chainId: number;
  id: Hex;
  params: MarketParamsV1;
  state: MarketStateV1;
  caps: Caps;
  vaultAssets: bigint;
  rateAtTarget: bigint;
  supplyApyBips?: number;
  borrowApyBips?: number;
  utilizationBips?: number;
}

export interface VaultV2Data {
  vaultAddress: Address;
  totalAssets: bigint;
  idleAssets: bigint;
  assetDecimals?: number;
  marketsV1Data: VaultV2MarketV1Data;
}

export interface VaultV2MarketV1Data {
  adapterAddress: Address;
  markets: MarketV1Data[];
}

export interface Reallocation {
  allocations: ReallocationAction[];
  deallocations: ReallocationAction[];
}

export interface ReallocationAction {
  adapterAddress: Address;
  data: Hex;
  assets: bigint;
}

export interface Caps {
  absolute: bigint;
  relative: bigint;
}

export interface MarketAllocation {
  marketParams: MarketParamsV1;
  assets: bigint;
}

export interface MarketV1CapAPIData {
  id: Hex;
  idData: Hex;
  absoluteCap: bigint;
  relativeCap: bigint;
}
